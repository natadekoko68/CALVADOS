import numpy as np
import os
import urllib.request
from datetime import datetime as dt
import pandas as pd
import MDAnalysis as mda
import mdtraj as md
from fastprogress import progress_bar
import json

try:
    from openmm import app
    from simtk import openmm, unit
except ImportError:
    import openmm.app as app
    import openmm as openmm
    import openmm.unit as unit


name = "NFAT_phospho_Calcineurin"
sequence = "MNAPERQPQPDGGDAPGHEPGGSPQDELDFSILFDYEYLNPNEEEPNAHKVASPPSGPAYPDDVLDYGLKPYSPLASLSGEPPGRFGEPDRVGPQKFLSAAKPAGASGLSPRIEITPSHELIQAVGPLRMRDAGLLVEQPPLAGVAASPRFTLPVPGFEGYREPLALSPASSGSSASFISDTFSPYTSPAVSPNNGGPDDLAPQFQNIPAHYSPRTSPIMSPRTSLAEDSALGRHSPVPRPASRSSSPGAKRRHSAAEALVALPPGASPQRSRSPSPQPSSHVAPQDHGSPAGYPPVAGSAVIMDALNSLATDSPAGIPPKMWKTSPDPSPVSAAPSKAGLPRHIYPAVEFLGPAEQGERRNSAPESILLVPPTWPKPLVPAIPIASIPVTA"
clean_sequence = sequence.replace("p", "")

# phospho_indices = [168, 171, 174, 177, 180, 213, 217, 221, 225, 268, 274, 276]
temperature = 288
ionic_strength = 0.15
pH = 6.8

Simulation_time = 10  # ns
wfreq = 10000


restraints_raw = [
    (352, 369, 5.50), (352, 370, 6.37), (352, 371, 6.56), (352, 372, 6.85),
    (344, 369, 12.72), (344, 370, 10.79), (344, 371, 7.59), (344, 372, 5.69),
    (343, 369, 11.23), (343, 370, 10.34), (343, 371, 7.39), (343, 372, 7.18),
    (328, 110, 7.60), (328, 111, 4.17), (328, 112, 5.86), (328, 113, 5.96),
    (328, 114, 10.40), (328, 115, 12.46), (329, 110, 7.72), (329, 111, 7.95),
    (329, 112, 4.93), (329, 113, 7.65), (329, 114, 8.94), (329, 115, 12.46),
    (330, 110, 12.22), (330, 111, 9.48), (330, 112, 6.97), (330, 113, 4.46),
    (330, 114, 5.56), (330, 115, 6.71), (331, 110, 13.57), (331, 111, 12.48),
    (331, 112, 8.06), (331, 113, 7.68), (331, 114, 4.80), (331, 115, 7.70),
    (332, 110, 17.74), (332, 111, 14.83), (332, 112, 12.30), (332, 113, 8.92),
    (332, 114, 7.70), (332, 115, 4.93),
]

try:
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    current_script_dir = os.getcwd()

now_str = dt.now().strftime("%Y%m%d_%H%M%S")
output_dir = os.path.join(current_script_dir, f"{name}_{now_str}")
tmp_dir = os.path.join(output_dir, "tmp")
os.makedirs(tmp_dir, exist_ok=True)


def load_parameters_with_phospho(CALVADOS_version):
    target_csv = os.path.join(output_dir, f"residues_CALVADOS{CALVADOS_version}.csv")
    if not os.path.exists(target_csv):
        url = f"https://github.com/KULL-Centre/ColabCALVADOS/raw/main/data/residues_CALVADOS{CALVADOS_version:d}.csv"
        urllib.request.urlretrieve(url, target_csv)
    residues = pd.read_csv(target_csv).set_index('one', drop=False)
    if 'p' not in residues.index:
        sep_row = pd.DataFrame({
            'one': ['p'], 'three': ['SEP'], 'q': [-2.0], 'lambdas': [0.05], 'sigmas': [0.45], 'MW': [167.0]
        }, index=['p'])
        residues = pd.concat([residues, sep_row])
    return residues


def build_complex_topology(nfat_seq, calc_seq, calc_chain_ids, p_indices, residues_df):
    top = md.Topology()
    # Chain 0: NFAT
    chain_nfat = top.add_chain()
    for i, res_one in enumerate(nfat_seq):
        resname = "SEP" if i in p_indices else residues_df.loc[res_one, 'three']
        residue = top.add_residue(resname, chain_nfat)
        top.add_atom('CA', element=md.element.carbon, residue=residue)
    for i in range(chain_nfat.n_atoms - 1):
        top.add_bond(chain_nfat.atom(i), chain_nfat.atom(i + 1))

    current_chain_id = -1
    current_chain = None
    for i, (res_one, cid) in enumerate(zip(calc_seq, calc_chain_ids)):
        if cid != current_chain_id:
            current_chain = top.add_chain()
            current_chain_id = cid
        resname = residues_df.loc[res_one, 'three']
        residue = top.add_residue(resname, current_chain)
        top.add_atom('CA', element=md.element.carbon, residue=residue)

    for chain in top.chains:
        if chain.index > 0:
            for i in range(chain.n_atoms - 1):
                top.add_bond(chain.atom(i), chain.atom(i + 1))
    return top


def xy_spiral_array(n, arc=.38, separation=.7):
    b = separation / (2 * np.pi)
    phi = float(arc) / b
    coords = []
    r = arc
    for i in range(n):
        coords.append([r * np.cos(phi), r * np.sin(phi), 0])
        phi += float(arc) / r
        r = b * phi
    return np.array(coords)


def get_calcineurin_data():
    pdb_file = os.path.join(tmp_dir, "5sve.pdb")
    if not os.path.exists(pdb_file):
        print("Downloading PDB 5SVE...")
        urllib.request.urlretrieve("https://files.rcsb.org/download/5SVE.pdb", pdb_file)

    calc_traj = md.load(pdb_file)
    ca_indices = calc_traj.topology.select("(chainid 0 or chainid 1) and name CA")
    calc_ca_traj = calc_traj.atom_slice(ca_indices)

    d3to1 = {'CYS': 'C', 'ASP': 'D', 'SER': 'S', 'GLN': 'Q', 'LYS': 'K', 'ILE': 'I', 'PRO': 'P', 'THR': 'T',
             'PHE': 'F', 'ASN': 'N', 'GLY': 'G', 'HIS': 'H', 'LEU': 'L', 'ARG': 'R', 'TRP': 'W', 'ALA': 'A',
             'VAL': 'V', 'GLU': 'E', 'TYR': 'Y', 'MET': 'M'}

    calc_seq = []
    calc_resSeqs = []
    calc_chain_ids = []
    for res in calc_ca_traj.topology.residues:
        calc_seq.append(d3to1.get(res.name, 'A'))
        calc_resSeqs.append(res.resSeq)
        calc_chain_ids.append(res.chain.index)  # 0 for A, 1 for B

    calc_coords = calc_ca_traj.xyz[0]  # nm
    return calc_seq, calc_resSeqs, calc_chain_ids, calc_coords

def simulate_complex(config):
    residues = load_parameters_with_phospho(config['CALVADOS_version'])

    calc_seq, calc_resSeqs, calc_chain_ids, calc_coords = get_calcineurin_data()
    nfat_seq = config['seq']
    total_seq = nfat_seq + calc_seq

    N_nfat = len(nfat_seq)
    N_calc = len(calc_seq)
    N_total = N_nfat + N_calc

    r_dh = residues.copy()
    r_dh['q'] = r_dh['q'].astype(float)
    r_dh.loc['H', 'q'] = 1.0 / (1 + 10 ** (config['pH'] - 6))

    fepsw = lambda T: 5321 / T + 233.76 - 0.9297 * T + 0.1417 * 1e-2 * T * T - 0.8292 * 1e-6 * T ** 3
    epsw = fepsw(config['temp'])
    lB = 1.6021766 ** 2 / (4 * np.pi * 8.854188 * epsw) * 6.022 * 1000 / (8.3145 * config['temp'] * 1e-3)

    q_array = []
    for i, a in enumerate(total_seq):
        q = -2.0 if (i < N_nfat and i in config['phospho_indices']) else r_dh.loc[a].q
        q_array.append(q)

    q_array[0] += 1.0
    q_array[N_nfat - 1] -= 1.0

    chain_breaks = [N_nfat]
    for i in range(N_nfat + 1, N_total):
        if calc_chain_ids[i - N_nfat] != calc_chain_ids[i - 1 - N_nfat]:
            chain_breaks.append(i)
    chain_breaks.append(N_total)

    for j in range(len(chain_breaks) - 1):
        start_idx = chain_breaks[j]
        end_idx = chain_breaks[j + 1] - 1
        q_array[start_idx] += 1.0
        q_array[end_idx] -= 1.0

    yukawa_eps = [q * np.sqrt(lB * 8.3145 * config['temp'] * 1e-3) for q in q_array]
    yukawa_kappa = np.sqrt(8 * np.pi * lB * config['ionic'] * 6.022 / 10)
    lj_eps = config['eps_factor'] * 4.184

    system = openmm.System()
    system.setDefaultPeriodicBoxVectors([config['L'], 0, 0], [0, config['L'], 0], [0, 0, config['L']])

    for i, a in enumerate(total_seq):
        if i < N_nfat:
            mw = 167.0 if i in config['phospho_indices'] else residues.loc[a].MW
            if i == 0: mw += 2.0
            if i == N_nfat - 1: mw += 16.0
            system.addParticle(mw * unit.amu)
        else:
            system.addParticle(residues.loc[a].MW * unit.amu)

    hb = openmm.HarmonicBondForce()
    energy_exp = 'select(step(r-2^(1/6)*s),4*eps*l*((s/r)^12-(s/r)^6-shift),4*eps*((s/r)^12-(s/r)^6-l*shift)+eps*(1-l))'
    ah = openmm.CustomNonbondedForce(
        energy_exp + '; s=0.5*(s1+s2); l=0.5*(l1+l2); shift=(0.5*(s1+s2)/rc)^12-(0.5*(s1+s2)/rc)^6')
    ah.addGlobalParameter('eps', lj_eps * unit.kilojoules_per_mole)
    ah.addGlobalParameter('rc', float(config['cutoff']) * unit.nanometer)
    ah.addPerParticleParameter('s')
    ah.addPerParticleParameter('l')

    yu = openmm.CustomNonbondedForce('q*(exp(-kappa*r)/r-shift); q=q1*q2')
    yu.addGlobalParameter('kappa', yukawa_kappa / unit.nanometer)
    yu.addGlobalParameter('shift', np.exp(-yukawa_kappa * 4.0) / 4.0 / unit.nanometer)
    yu.addPerParticleParameter('q')

    for i, a in enumerate(total_seq):
        if i < N_nfat and i in config['phospho_indices']:
            s_val, l_val = 0.45, 0.05
        else:
            s_val, l_val = residues.loc[a].sigmas, residues.loc[a].lambdas
        ah.addParticle([s_val * unit.nanometer, l_val * unit.dimensionless])
        yu.addParticle([yukawa_eps[i] * unit.nanometer * unit.kilojoules_per_mole])

    for i in range(N_total - 1):
        same_chain = False
        if i < N_nfat - 1:
            same_chain = True
        elif i >= N_nfat and (calc_chain_ids[i - N_nfat] == calc_chain_ids[i + 1 - N_nfat]):
            same_chain = True

        if same_chain:
            hb.addBond(i, i + 1, 0.38 * unit.nanometer, 8033.0 * unit.kilojoules_per_mole / (unit.nanometer ** 2))
            yu.addExclusion(i, i + 1)
            ah.addExclusion(i, i + 1)

    yu.setForceGroup(0)
    ah.setForceGroup(1)
    yu.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffPeriodic)
    ah.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffPeriodic)
    yu.setCutoffDistance(4 * unit.nanometer)
    ah.setCutoffDistance(config['cutoff'] * unit.nanometer)

    system.addForce(hb)
    system.addForce(yu)
    system.addForce(ah)

    restraint_force = openmm.CustomBondForce('step(r - r_max) * 0.5 * k_restraint * (r - r_max)^2')

    restraint_force.addGlobalParameter('k_restraint', 500.0 * unit.kilojoules_per_mole / unit.nanometer ** 2)
    restraint_force.addPerBondParameter('r_max')

    added_restraints = 0
    for calA_res, nfat_res, dist in restraints_raw:
        nfat_idx = nfat_res - 1
        calA_idx = -1
        for i, (rseq, cid) in enumerate(zip(calc_resSeqs, calc_chain_ids)):
            if rseq == calA_res and cid == 0:
                calA_idx = i
                break

        if calA_idx != -1:
            system_calA_idx = N_nfat + calA_idx

            r_max_val = dist * 0.1 * unit.nanometer
            restraint_force.addBond(nfat_idx, system_calA_idx, [r_max_val])
            added_restraints += 1

    system.addForce(restraint_force)
    print(f"Added {added_restraints} restraints.")

    top = build_complex_topology(nfat_seq, calc_seq, calc_chain_ids, config['phospho_indices'], residues)

    center_of_calc = np.mean(calc_coords, axis=0)
    box_center = np.array([config['L'] / 2, config['L'] / 2, config['L'] / 2])
    pos_calc_centered = calc_coords - center_of_calc + box_center

    pos_nfat = xy_spiral_array(N_nfat)
    pos_nfat_shifted = pos_nfat + box_center + np.array([10, 10, 10])

    initial_positions = np.vstack([pos_nfat_shifted, pos_calc_centered])

    positional_force = openmm.CustomExternalForce(
        "0.5*k_pos*((x-x0)^2+(y-y0)^2+(z-z0)^2)"  # Changed k to k_pos
    )
    positional_force.addGlobalParameter(
        "k_pos", 1000.0 * unit.kilojoules_per_mole / unit.nanometer ** 2
    )

    positional_force.addPerParticleParameter("x0")
    positional_force.addPerParticleParameter("y0")
    positional_force.addPerParticleParameter("z0")

    for i in range(N_nfat, N_total):
        x0, y0, z0 = initial_positions[i]
        positional_force.addParticle(i, [x0, y0, z0])

    system.addForce(positional_force)

    top_prod_pdb = os.path.join(tmp_dir, 'top_production.pdb')
    md.Trajectory(initial_positions, top, 0, [config['L']] * 3, [90] * 3).save_pdb(top_prod_pdb)

    integrator = openmm.LangevinMiddleIntegrator(config['temp'] * unit.kelvin, 0.01 / unit.picosecond,
                                                 0.01 * unit.picosecond)
    try:
        sim = app.Simulation(top.to_openmm(), system, integrator, openmm.Platform.getPlatformByName('CUDA'))
        print("CUDA")
    except Exception:
        sim = app.Simulation(top.to_openmm(), system, integrator, openmm.Platform.getPlatformByName('OpenCL'))
        print("OpenCL")
    sim.context.setPositions(initial_positions)
    print("Minimizing energy... (NFAT will be pulled to Calcineurin)")
    sim.minimizeEnergy()

    k_values = [1, 10, 100, 500]
    for k in k_values:
        sim.context.setParameter('eps', 0.6 * 4.184)
        sim.context.setParameter('k_restraint', k)
        sim.minimizeEnergy()
    sim.context.setParameter('eps', config['eps_factor'] * 4.184)

    sim.reporters.append(app.DCDReporter(os.path.join(tmp_dir, 'production.dcd'), config['wfreq']))

    print(f"Starting simulation for {config['steps']} steps...")
    for _ in progress_bar(range(config['steps'] // config['wfreq'])):
        sim.step(config['wfreq'])

    return top


def centerDCD(config, top):
    p_name = config["protein_name"]
    dcd_path = os.path.join(tmp_dir, "production.dcd")

    traj = md.load_dcd(dcd_path, top=top)

    traj.unitcell_lengths = np.ones((traj.n_frames, 3)) * float(config['L'])
    traj.unitcell_angles = np.ones((traj.n_frames, 3)) * 90.0
    if len(traj) > config["discard_first_nframes"]:
        traj = traj[config["discard_first_nframes"]:]
    traj.center_coordinates()
    traj.xyz += (float(config['L']) / 2.0)

    traj.save_dcd(os.path.join(output_dir, f'{p_name}_complex_cg.dcd'))

    new_top = md.Topology()
    for chain in traj.topology.chains:
        new_chain = new_top.add_chain()
        for res in chain.residues:
            resname = 'SER' if res.name == 'SEP' else res.name
            new_res = new_top.add_residue(resname, new_chain, resSeq=res.resSeq)
            new_top.add_atom('CA', md.element.carbon, new_res)

    fixed_traj = md.Trajectory(traj.xyz, new_top)

    fixed_traj[-1].save_pdb(os.path.join(output_dir, f'{p_name}_complex_fixed_cg.pdb'))

    print("Post-processing completed. PDB saved without bond errors.")


# config = dict(
#     protein_name=name,
#     temp=float(temperature),
#     ionic=float(ionic_strength),
#     pH=float(pH),
#     cutoff=3.0,
#     L=150,
#     wfreq=wfreq,
#     steps=int(float(Simulation_time) * 1000 / 0.01),
#     discard_first_nframes=10,
#     CALVADOS_version=3,
#     seq=list(clean_sequence),
#     phospho_indices=phospho_indices,
#     eps_factor=0.20
# )
#
# with open(os.path.join(output_dir, "config.json"), "w") as f:
#     json.dump({k: (v if not isinstance(v, list) or len(v) < 100 else "List omitted") for k, v in config.items()}, f,
#               indent=4)
#
# print(f"Output directory: {output_dir}")
# top = simulate_complex(config)
# centerDCD(config, top)

# ... (冒頭の import や build_complex_topology, xy_spiral_array, get_calcineurin_data 関数はそのまま)

def run_single_simulation(condition_name, p_indices, base_config):
    now_str = dt.now().strftime("%Y%m%d_%H%M%S")
    run_output_dir = os.path.join(current_script_dir, f"{condition_name}_{now_str}")
    run_tmp_dir = os.path.join(run_output_dir, "tmp")
    os.makedirs(run_tmp_dir, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f" Starting Simulation: {condition_name}")
    print(f" Output: {run_output_dir}")
    print(f"{'=' * 60}")

    config = base_config.copy()
    config['protein_name'] = condition_name
    config['phospho_indices'] = p_indices
    config['output_dir'] = run_output_dir
    config['tmp_dir'] = run_tmp_dir

    with open(os.path.join(run_output_dir, "config.json"), "w") as f:
        json.dump({k: (v if not isinstance(v, list) or len(v) < 100 else "List omitted")
                   for k, v in config.items()}, f, indent=4)

    top = simulate_complex(config)

    centerDCD(config, top)
    print(f"Finished: {condition_name}\n")


base_config = dict(
    temp=float(temperature),
    ionic=float(ionic_strength),
    pH=float(pH),
    cutoff=3.0,
    L=150,
    wfreq=wfreq,
    steps=int(float(Simulation_time) * 1000 / 0.01),
    discard_first_nframes=10,
    CALVADOS_version=3,
    seq=list(clean_sequence),
    eps_factor=0.20
)

conditions = [
    # ("NFAT_pSRR1-pSP2-pSP3", [168, 171, 174, 177, 180, 213, 217, 221, 225, 268, 274, 276]),
    # ("NFAT_SRR1-pSP2-pSP3", [213, 217, 221, 225, 268, 274, 276]),
    ("NFAT_SRR1-SP2-SP3", []),
]

for label, p_idx in conditions:
    run_single_simulation(label, p_idx, base_config)

print("\nAll simulations completed successfully.")
