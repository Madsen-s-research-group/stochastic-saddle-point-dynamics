from timeit import default_timer as timer

import jax
import jax.numpy as jnp
import torch
from mace.calculators import MACECalculator

torch.set_float32_matmul_precision("high")

import logging

import torch._dynamo
import torch._logging

torch._dynamo.config.cache_size_limit = 20000  # Ensures code runs through even though the MLIP has to be recompiled a lot of times
torch._dynamo.config.suppress_errors = True
from typing import Any, Callable, Dict, List, Optional, Type, Union

import numpy as np
from ase.geometry import get_distances


def SelfMadePotential():
    """2D toy potential, used for showcasing the advantage of the configuration space restiction in the paper."""

    def EvaluateEnergy(Vector2D):
        res = (
            (Vector2D[0] ** 2 - 3.0) ** 4
            + Vector2D[1] ** 4
            + 200
            * jnp.exp(
                -((((Vector2D[0] + 2.0) ** 2 + (Vector2D[1]) ** 2) / 0.1) ** 4)
            )
        )
        return res

    def EvaluateEnergyGradient(Vector2D):
        return jax.grad(EvaluateEnergy)(Vector2D)

    def EvaluateEnergyHessian(Vector2D):
        return jax.hessian(EvaluateEnergy)(Vector2D)

    return EvaluateEnergy, EvaluateEnergyGradient, EvaluateEnergyHessian


def LJClusterCalculator():
    """3D Lennard-Jones potential with sigma = 1 and epsilon = 1. Used for the LJ7 part in the paper."""

    def EvaluateEnergy(positions):

        positions = positions.reshape((-1, 3))
        # Compute all distances between pairs without iterating.
        delta = positions[:, jnp.newaxis, :] - positions
        r2 = (delta * delta).sum(axis=2)

        # Take only the upper triangle (combinations of two atoms).
        indices = jnp.triu_indices(r2.shape[0], k=1)
        rm2 = 1.0 / r2[indices]

        # Compute the potental energy recycling some calculations.
        rm6 = rm2 * rm2 * rm2
        return (rm6 * (rm6 - 2.0)).sum()

    def EvaluateEnergyGradient(positions):
        return jax.grad(EvaluateEnergy)(positions)

    def EvaluateEnergyHessian(positions):
        return jax.hessian(EvaluateEnergy)(positions)

    return EvaluateEnergy, EvaluateEnergyGradient, EvaluateEnergyHessian


def MüllerBrownPotential(A, a, b, c, x0, y0):
    """2D Müller-Brown potential. Used for testing the implementation in systems with multiple minima and transition states."""

    def EvaluateEnergy(Vector2D):
        res = 0
        for i in range(4):
            res += A[i] * jnp.exp(
                a[i] * (Vector2D[0] - x0[i]) ** 2
                + b[i] * (Vector2D[0] - x0[i]) * (Vector2D[1] - y0[i])
                + c[i] * (Vector2D[1] - y0[i]) ** 2
            )
        return res

    def EvaluateEnergyGradient(Vector2D):
        return jax.grad(EvaluateEnergy)(Vector2D)

    def EvaluateEnergyHessian(Vector2D):
        return jax.hessian(EvaluateEnergy)(Vector2D)

    return EvaluateEnergy, EvaluateEnergyGradient, EvaluateEnergyHessian


class MACEModel:
    """Wrapper class around the MLIP MACE to calculate energies, forces and hessians for a whole ensemble of configurations with one function call."""

    def __init__(self, Path, InitAtoms, N, dim=0):
        self.model = MACECalculator(
            Path, device="cuda", compile_mode="default"
        )  # Using the ASE calculator of the MACE model
        self.N = N  # Number of configurations in the ensemble
        self.atoms = InitAtoms  # Initialization configuration. Number and ordering of the individual atoms has to be consistent when calling the function for a new configuration.
        self.atoms.calc = self.model
        self.dim = dim

    def EvaluateEnergy(self, JaxVector):
        positions = np.asarray(JaxVector)
        positions = positions.reshape((self.N, -1, 3))
        energy = np.array([])
        start = timer()
        for position in positions:
            self.atoms.positions = position
            energy = np.hstack((energy, self.atoms.get_potential_energy()))
        end = timer()
        print("Time for performing Energy calculation: " + str(end - start))
        return jnp.array(energy)

    def EvaluateEnergyGradient(self, JaxVector):
        positions = np.asarray(JaxVector)
        positions = positions.reshape((self.N, -1, 3))
        gradient = []
        start = timer()
        for position in positions:
            self.atoms.positions = position
            gradient.append(-np.array(self.atoms.get_forces()).flatten())
        gradient = np.array(gradient)
        end = timer()
        print("Time for performing Gradient calculation: " + str(end - start))
        return jnp.array(gradient)

    def EvaluateEnergyHessian(self, JaxVector):
        n = jnp.shape(JaxVector)[-1]
        positions = np.asarray(JaxVector).reshape((self.N, -1, 3))
        hessian = []
        start = timer()
        for position in positions:
            self.atoms.set_positions(position)
            hessian.append(
                np.array(self.model.get_hessian(atoms=self.atoms)).reshape(
                    (n, n)
                )
            )
        hessian = np.array(hessian)
        end = timer()
        print("Time for performing Hessian calculation: " + str(end - start))
        return jnp.array(hessian)

    def EvaluateEnergyHessianOnSurface(self, JaxVector):
        """Wrapper around the Hessian calculation to remove parts of the configuration before calculating the Hessian. Was used for the surface reaction example in the paper."""
        positions = np.asarray(JaxVector).reshape((self.N, -1, 3))
        hessian = []
        start = timer()
        for position in positions:
            self.atoms.set_positions(position)
            indizes = []
            for index, symbol in enumerate(self.atoms.get_chemical_symbols()):
                if symbol in ["C", "O"]:
                    indizes.append(index)
            cut_out_struct = self.atoms[indizes]
            hessian.append(
                np.array(self.model.get_hessian(atoms=cut_out_struct)).reshape(
                    (3 * self.dim, 3 * self.dim)
                )
            )
        hessian = np.array(hessian)
        end = timer()
        print("Time for performing Hessian calculation: " + str(end - start))
        return jnp.array(hessian)
