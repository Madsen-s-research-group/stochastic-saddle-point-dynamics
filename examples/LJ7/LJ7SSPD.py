"""SSPD for the 7-atom Lennard-Jones cluster (LJ7).

Stage 1: overdamped Langevin equilibration of 200 replicas.
Stage 2: SSPD with weight-vector propagation and resampling; weights,
potential energies and weight vectors are written to traj/*.h5md.
"""

import os
os.environ['TORCH_USE_CUDA_DSA'] = '1'
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
import time

import torch
from ase.build import bulk

import torch_sim as ts
from torch_SSPD.calculators.modified_lennard_jones import LennardJonesModel
from torch_sim.telemetry import configure_logging, get_logger
from torch_sim.units import MetalUnits as Units
from torch_sim.io import atoms_to_state
from torch_sim.trajectory import TorchSimTrajectory, TrajectoryReporter

import torch_SSPD as tSSPD
import torch_SSPD.integration.SSPD_integrator as tSSPInt

import ase

import numpy as np

configure_logging(log_file="3_dynamics.log")
log = get_logger(name="3_dynamics")

# Set up the device and data type
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float32

# Number of steps per stage (override via environment for quick tests)
N_EQUIL = int(os.environ.get("LJ7_N_EQUIL", 5000))
N_SSPD = int(os.environ.get("LJ7_N_SSPD", 7500))

# Set random seed for reproducibility
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Set up the random number generator
generator = torch.Generator(device=device)
generator.manual_seed(42)


# ============================================================================
# SECTION 1: Lennard-Jones SSPD (Microcanonical Ensemble)
# ============================================================================
log.info("=" * 70)
log.info("Lennard-Jones SSPD Simulation")
log.info("=" * 70)

# Create LJ7 molecule
LJ7 = []
with open("LJ7.txt", "r") as file_in:
    for line in file_in:
        for number in line.split(","):
            LJ7.append(float(number) / 2 ** (1.0 / 6.0))

atoms = ase.Atoms("H7", positions=np.array(LJ7).reshape((-1,3)))
atoms_list = [atoms.copy() for i in range(200)]


state = atoms_to_state(atoms_list, device, dtype)

os.makedirs("traj", exist_ok=True)
trajectory_file = ["traj/lj_trajectory_" + str(i) + ".h5md" for i in range(200)]

prop_calculators = {
    10: {
        "weights": lambda state: state.weights,
        "potential_energy": lambda state: state.energy,
        "weight_vector": lambda state: state.weight_vector,
    },
}

reporters = TrajectoryReporter(
    trajectory_file,
    state_frequency=10,  # Report state every 10 steps
    prop_calculators=prop_calculators,
)

# Initialize the Lennard-Jones model


lj_model = LennardJonesModel(
    sigma=2**(-1/6),
    epsilon=1,
    cutoff=10.0,
    device=device,
    dtype=dtype,
    compute_forces=True,
    compute_hvp=False,  # enabled per call by the weight update
)


final_state = ts.integrate(
    system=state,
    model=lj_model,
    integrator=(tSSPInt.nvt_sspd_init, tSSPInt.nvt_sspd_step),
    n_steps=N_EQUIL,
    temperature=1500,
    timestep=0.00001,
    trajectory_reporter=None,
    autobatcher=False,
    overdamped_only=True,
    threshold=0.0,
)

final_state = ts.integrate(
    system=final_state,
    model=lj_model,
    integrator=(tSSPInt.nvt_sspd_init, tSSPInt.nvt_sspd_step),
    n_steps=N_SSPD,
    temperature=1500,
    timestep=0.00001,
    trajectory_reporter=reporters,
    autobatcher=False,
    threshold=0.99,
)

