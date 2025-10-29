import sys
from SSPD.SSPD import SSPD
from SSPD.SSPD.calculator import MACEModel


import argparse
import pickle

import pathlib
import jax

jax.config.update("jax_platform_name", "cpu")
import ase
import ase.io
import jax.numpy as jnp

parser = argparse.ArgumentParser(
    description="Get path to the MACE model, the starting configuration, the time step, the number of iterations, the ensemble size, the resampling threshold, the initial random seed, the inverse of the inverse thermodynamic temperature and the path for the output file."
)
parser.add_argument(
    "--PATH",
    required=True,
    type=str,
    help="Path to the MACE models",
    dest="PATH",
)
parser.add_argument(
    "--STARTING_STRUCTURE",
    required=True,
    type=str,
    help="Path to the starting structure",
    dest="STARTING_STRUCTURE",
)
parser.add_argument(
    "--ITERATIONS",
    required=True,
    type=int,
    help="Iterationcount of the SSPD",
    dest="ITERATIONS",
)
parser.add_argument(
    "--dt",
    required=True,
    type=float,
    help="Timestep for the SSPD",
    dest="dt",
)

parser.add_argument(
    "--N",
    required=True,
    type=int,
    help="Number of configurations in the ensemble",
    dest="N",
)

parser.add_argument(
    "--THRESHOLD",
    required=True,
    type=float,
    help="Resampling threshold",
    dest="THRESHOLD",
)

parser.add_argument(
    "--SEED",
    required=True,
    type=int,
    help="Seed for the RNG",
    dest="SEED",
)

parser.add_argument(
    "--BETA",
    required=True,
    type=float,
    help="inverse of the inverse thermodynamic temperature value (= kB*T)",
    dest="BETA",
)
parser.add_argument(
    "--OUTPUT",
    required=True,
    type=str,
    help="Filename where the trajectory is saved",
    dest="OUTPUT",
)

args = parser.parse_args()

structure = ase.io.read(args.STARTING_STRUCTURE)

positions = jnp.array(structure.get_positions()).ravel()
masses = jnp.array(structure.get_masses()).ravel()
masses = jnp.repeat(masses, 3)
masses = jnp.reshape(masses, jnp.shape(positions))


path = args.PATH + ".model"
model = MACEModel(path, structure, args.N, dim=2)

positions_ = []
factors_ = []
weights_ = []
acceptance_ratio_ = []
timesteps_ = []

simulator = SSPD(
    positions,
    6,
    args.N,
    model.EvaluateEnergy,
    model.EvaluateEnergyGradient,
    model.EvaluateEnergyHessianOnSurface,
    args.SEED,
    args.THRESHOLD,
    args.BETA,
    masses,
    0.8,
    0.35,
)

for t in range(args.ITERATIONS):
    sys.stdout.flush()
    print("Current iteration: " + str(t))
    args.dt, ratio = simulator.PerformIteration(args.dt)
    positions_.append(simulator.X)
    weights_.append(simulator.weights)
    factors_.append(simulator.factor)
    acceptance_ratio_.append(ratio)
    timesteps_.append(args.dt)

print(
    str(simulator.resampling)
    + " resampling steps of "
    + str(args.ITERATIONS)
    + " resamples possible"
)

info = {
    "ITERATIONS": args.ITERATIONS,
    "starting dt": args.dt,
    "N": args.N,
    "THRESHOLD": args.THRESHOLD,
    "OUTPUT": args.OUTPUT,
    "SEED": args.SEED,
    "STARTING_STRUCTURE": args.STARTING_STRUCTURE,
}
data = {
    "positions": positions_,
    "performed resampling steps": simulator.resampling,
    "weights": weights_,
    "info": info,
    "acceptance ratio": acceptance_ratio_,
    "timesteps": timesteps_,
    "factors": factors_,
}

res_dir = pathlib.Path("./trajectories/")
res_dir.mkdir(exist_ok=True)


with open(str(args.OUTPUT) + ".pickle", "wb") as f:
    pickle.dump(data, f, pickle.HIGHEST_PROTOCOL)
