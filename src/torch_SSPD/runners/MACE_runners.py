import itertools
import os

os.environ["TORCH_USE_CUDA_DSA"] = "1"
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import time

import torch
from ase.build import bulk

import torch_sim as ts
from torch_SSPD.calculators.modified_mace import MaceModel
from torch_sim.telemetry import configure_logging, get_logger
from torch_sim.units import MetalUnits as Units
from torch_sim.io import atoms_to_state
from torch_sim.trajectory import TorchSimTrajectory, TrajectoryReporter

import torch_SSPD as tSSPD
import torch_SSPD.integration.SSPD_integrator as tSSPInt

import ase
from ase.atoms import Atoms
import ase.io

import numpy as np
from pathlib import Path

from collections.abc import Sequence


def run_SSPD_MACE(
    struct: Atoms | str| Path,
    model_file: str,
    temp_sspd: float = 2000,
    temp_anneal: float = 400,
    n_equil: int = 1000,
    n_sspd: int = 5000,
    n_anneal: int = 5000,
    n_relax: int = 5000,
    tilt_strength: float = 1.0,
    dt: float = 0.01,
    N: int = 100,
    resampling_threshold: float = 0.975,
    log_file: str = "SSPD_dynamics.log",
    n_traj_out: int = 1,
    seed: int = 42,
    out_path_dir : str|Path = "traj",
):
    """Run a four-stage NVT SSPD workflow with a MACE model via torch-sim.

    ``N`` copies of ``struct`` are propagated through up to four stages; a stage
    with a step count of 0 is skipped and the state is handed from stage to stage:

    1. Equilibration at ``temp_sspd`` (overdamped Langevin only, no output).
    2. SSPD at ``temp_sspd`` with weight updates and resampling (no output).
    3. Annealed SSPD at ``temp_anneal``; written to ``SSPD_annealed_<i>.h5md``.
    4. Relaxation at ``temp_anneal`` (overdamped Langevin only); written to
       ``SSPD_relaxed_<i>.h5md``.

    Each trajectory file ``i`` (one per replica) stores the state plus the
    ``weights``, ``potential_energy`` and ``weight_vector`` arrays every
    ``n_traj_out`` steps. The calculation uses ``float32`` and CUDA if available.

    Args:
        struct: Structure to simulate, as an ``ase.Atoms`` or a file path readable
            by ``ase.io.read``. Avoid collinear structures, for which the
            rotational modes are degenerate.
        model_file: Path to a saved MACE model (``torch.save`` of the model).
        temp_sspd: Temperature in K of the high-temperature stages (equilibration
            and SSPD), used to reach the transition-state region.
        temp_anneal: Temperature in K of the annealing and relaxation stages.
        n_equil: Number of equilibration steps.
        n_sspd: Number of high-temperature SSPD steps.
        n_anneal: Number of annealed SSPD steps.
        n_relax: Number of relaxation steps.
        tilt_strength: Exponent applied to the weight-vector norm; larger values
            steer the ensemble more strongly towards the transition-state region.
        dt: Timestep in fs.
        N: Number of replicas.
        resampling_threshold: Resample when ``ESS <= resampling_threshold * N``.
        log_file: Name of the log file.
        n_traj_out: Trajectory output interval in steps.
        seed: Random seed (torch and CUDA).
        out_path_dir: Directory for the ``.h5md`` trajectories; it must exist.

    Returns:
        The final state after the last stage that ran, an ``SSPDStateNVT`` (or the
        initial torch-sim state if all step counts are 0).
    """

    configure_logging(log_file=log_file)
    log = get_logger(name=log_file.split(".")[0])

    # Set up the device and data type
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32

    # Set random seed for reproducibility
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Set up the random number generator
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    log.info("=" * 70)
    log.info("SSPD Simulation")
    log.info("=" * 70)

    # Create input struct
    if type(struct) != Atoms:
        input_struct = ase.io.read(
            struct,
        )
    else:
        input_struct = struct

    atoms_list = [input_struct.copy() for i in range(N)]
    atomic_numbers = torch.tensor(
        [atom.get_atomic_numbers() for atom in atoms_list], dtype=torch.long
    ).ravel()

    state = atoms_to_state(atoms_list, device, dtype)

    dt /= 1e3  # torch_sim is in ps

    mace_model = MaceModel(
        model=model_file,
        device=device,
        dtype=dtype,
        system_idx=state.system_idx,
        atomic_numbers=atomic_numbers,
    )
    if n_equil > 0:
        final_state = ts.integrate(
            system=state,
            model=mace_model,
            overdamped_only=True,
            integrator=(tSSPInt.nvt_sspd_init, tSSPInt.nvt_sspd_step),
            n_steps=n_equil,
            temperature=temp_sspd,
            timestep=dt,
            trajectory_reporter=None,
            autobatcher=False,
            threshold=0.0,
            init_kwargs={"tilt_strength": tilt_strength},
        )
    else:
        final_state = state

    if n_sspd > 0:
        final_state = ts.integrate(
            system=final_state,
            model=mace_model,
            integrator=(tSSPInt.nvt_sspd_init, tSSPInt.nvt_sspd_step),
            n_steps=n_sspd,
            temperature=temp_sspd,
            timestep=dt,
            trajectory_reporter=None,
            autobatcher=False,
            threshold=resampling_threshold,
            init_kwargs={"tilt_strength": tilt_strength},
        )

    trajectory_file = [Path(out_path_dir) / ("SSPD_annealed_" + str(i) + ".h5md") for i in range(N)]

    prop_calculators = {
        n_traj_out: {"weights": lambda state: state.weights, "potential_energy": lambda state: state.energy, "weight_vector": lambda state: state.weight_vector},
    }

    reporters = TrajectoryReporter(
        trajectory_file,
        state_frequency=n_traj_out,
        prop_calculators=prop_calculators,
    )

    if n_anneal > 0:
        final_state = ts.integrate(
            system=final_state,
            model=mace_model,
            integrator=(tSSPInt.nvt_sspd_init, tSSPInt.nvt_sspd_step),
            n_steps=n_anneal,
            temperature=temp_anneal,
            timestep=dt,
            trajectory_reporter=reporters,
            autobatcher=False,
            threshold=resampling_threshold,
            init_kwargs={"tilt_strength": tilt_strength},

        )

    trajectory_file = [Path(out_path_dir) / ("SSPD_relaxed_" + str(i) + ".h5md" ) for i in range(N)]

    prop_calculators = {
        n_traj_out: {"weights": lambda state: state.weights, "potential_energy": lambda state: state.energy, "weight_vector": lambda state: state.weight_vector},
    }

    reporters = TrajectoryReporter(
        trajectory_file,
        state_frequency=n_traj_out,
        prop_calculators=prop_calculators,
    )

    if n_relax > 0:
        final_state = ts.integrate(
            system=final_state,
            model=mace_model,
            overdamped_only=True,
            integrator=(tSSPInt.nvt_sspd_init, tSSPInt.nvt_sspd_step),
            n_steps=n_relax,
            temperature=temp_anneal,
            timestep=dt,
            trajectory_reporter=reporters,
            autobatcher=False,
            threshold=0.0,
            init_kwargs={"tilt_strength": tilt_strength},
        )

    return final_state
