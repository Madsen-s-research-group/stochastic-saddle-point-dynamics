import sys
from SSPD.SSPD import SSPD
from SSPD.SSPD.calculator import MüllerBrownPotential

import argparse
import pickle
import pathlib
import jax

jax.config.update("jax_enable_x64", True)
import os

import ase
import jax.numpy as jnp

parser = argparse.ArgumentParser(
    description="Get path to the MACE model, the starting configuration, the time step, the number of iterations, the ensemble size, the resampling threshold, the initial random seed, the inverse of the inverse thermodynamic temperature and the path for the output file."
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
    help="Starting timestep for the SSPD",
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
    "--BETA",
    required=True,
    type=float,
    help="inverse of the inverse thermodynamic temperature value (= kB*T)",
    dest="BETA",
)
parser.add_argument(
    "--A",
    required=True,
    type=float,
    nargs=4,
    help="Constant A for potential",
    dest="A",
)
parser.add_argument(
    "--a",
    required=True,
    type=float,
    nargs=4,
    help="Constant a for the Müller-Brown potential",
    dest="a",
)
parser.add_argument(
    "--b",
    required=True,
    type=float,
    nargs=4,
    help="Constant b for the Müller-Brown potential",
    dest="b",
)
parser.add_argument(
    "--c",
    required=True,
    type=float,
    nargs=4,
    help="Constant c for the Müller-Brown potential",
    dest="c",
)
parser.add_argument(
    "--x0",
    required=True,
    type=float,
    nargs=4,
    help="Constant x0 for the Müller-Brown potential",
    dest="x0",
)

parser.add_argument(
    "--y0",
    required=True,
    type=float,
    nargs=4,
    help="Constant y0 for the Müller-Brown potential",
    dest="y0",
)


parser.add_argument(
    "--SEED",
    required=True,
    type=int,
    help="Seed for the RNG",
    dest="SEED",
)

parser.add_argument(
    "--OUTPUT",
    required=True,
    type=str,
    help="Filename where the trajectory is saved",
    dest="OUTPUT",
)

args = parser.parse_args()

initial_pos = [-0.558, 1.442]

Energy, Gradient, Hessian = MüllerBrownPotential(
    args.A, args.a, args.b, args.c, args.x0, args.y0
)

JitEnergy = jax.jit(Energy)
JitGradient = jax.jit(Gradient)
JitHessian = jax.jit(Hessian)

positions_ = []
factors_ = []
weights_ = []
acceptance_ratio_ = []
timesteps_ = []

positions = jnp.array(initial_pos)
energy = JitEnergy(positions)


simulator = SSPD(
    positions,
    2,
    args.N,
    jax.vmap(JitEnergy),
    jax.vmap(JitGradient),
    jax.vmap(JitHessian),
    args.SEED,
    args.THRESHOLD,
    args.BETA,
    jnp.array([1, 1]),
    1.0,
    0.5,
)

for t in range(args.ITERATIONS):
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
