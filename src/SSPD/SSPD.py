import jax
import jax.numpy as jnp

jax.config.update(
    "jax_platform_name", "cpu"
)  # When using an MLIP, force and hessian calculations are performed on the GPU and the SSPD updates on the CPU. This ensures compatibility between the usage of pytorch MLIPs and jax

from functools import partial
from timeit import default_timer as timer

import numpy as np
import scipy.linalg as la
from jax import lax, random, vmap
from jax.scipy.linalg import svd
from numpy import linalg as LA
from scipy.integrate import DOP853


@jax.jit
def NumberOfNegativeEVs(Hessian):
    """Calculates the number of negative eigenvalues of a given (hessian) matrix.

    Args:
        Hessian: An n x n (hessian) matrix

    Returns:
        The number of negative eigenvalues with an absolute value > 0.1

    """
    eigvals, _ = jnp.linalg.eigh(-Hessian)
    return jnp.sum(eigvals > 0.1)


class SSPD:
    """Class storing all hyperparameters and handling the interaction between the overdamped langevin dynamics and the resampling scheme

    Args:
        X0: Initial configuration. The simulation ensemble is created by cloning this configuration accordingly.
        dim_Y: Dimensionality of the weight vector. In general the same dimension as X0, however in cases when not the whole hessian is used to update the weights the dimensionality differs.
        N: Number of configurations in the ensemble.
        EvaluateEnergy: Function to concurrently compute the energies of all configurations in the ensemble.
        EvaluateEnergyGradient: Function to concurrently compute the forces of all configurations in the ensemble.
        EvaluateEnergyHessian: Function to concurrently compute the (sub-)hessians of all configurations in the ensemble.
        seed: Initial random seed.
        threshold: Resampling threshold. Should be in the interval (0, 1).
        inv_beta: Inverse of the inverse thermodynamic temperature, therefore kB T.
        masses: Array of masses in the order so that it corresponds to the initial configuration. Is given in atomic mass units.
        max_acceptance: Maximal acceptance rate for acception/rejection step in configuration space restriction. If exceeded, time step in overdamped Langevin dynamics is increased.
        min_acceptance: Minimal acceptance rate for acception/rejection step in configuration space restriction. If not reached, time step in overdamped Langevin dynamics is decreased
    """

    def __init__(
        self,
        X0,
        dim_Y,
        N,
        EvaluateEnergy,
        EvaluateEnergyGradient,
        EvaluateEnergyHessian,
        seed,
        threshold,
        inv_beta,
        masses,
        max_acceptance,
        min_acceptance,
    ):
        self.N = N
        self.key = jax.random.key(seed)
        self.X = jnp.tile(
            X0, self.N
        )  # Cloning initial configuration to get the ensemble
        self.X = jnp.reshape(self.X, (self.N, -1))
        self.Y = jax.random.uniform(
            self.key, (self.N, dim_Y), minval=0.0, maxval=1.0
        )  # Initialize weight vector by sampling from uniform distribution [0, 1]
        _, self.key = jax.random.split(self.key)
        self.dim_X = jnp.size(X0)
        self.dim_Y = dim_Y
        self.weights = vmap(jnp.linalg.norm)(self.Y).reshape(self.N)
        self.Y = jnp.divide(
            self.Y,
            jnp.repeat(
                jnp.reshape(self.weights, (self.N, 1)),
                jnp.shape(self.Y)[-1],
                axis=-1,
            ),
        )  # Normalizing each weight vector so that each one sums up to 1
        self.weights = jnp.log(self.weights)
        self.weights = jnp.exp(self.weights - jnp.max(self.weights))
        self.weights = jnp.divide(
            self.weights, jnp.sum(self.weights)
        )  # Normalizing the weights using the log-exp trick. Normalization is important for stratified resampling
        self.EvaluateEnergyGradient = EvaluateEnergyGradient
        self.EvaluateEnergyHessian = EvaluateEnergyHessian
        self.EvaluateEnergy = EvaluateEnergy
        self.inv_beta = inv_beta
        self.threshold = threshold
        self.resampling = 0
        self.masses = masses
        self.masses = jnp.reshape(self.masses, jnp.shape(X0))
        self.masses = jnp.tile(self.masses, self.N)
        self.masses = jnp.reshape(self.masses, (self.N, -1))
        self.max_acceptance = max_acceptance
        self.min_acceptance = min_acceptance
        self.factor = 1

    def StratifiedSample(self):
        """Calculates the resampled indizes according to the currently saved weights. Stratified resampling chooses each of the ensemble members with chance proportional to the weights.

        Args:
            self: An instance of the SSPD-class. Since weights and ensemble size are stored in the class, no further information is needed.

        Returns:
            Indizes transforming the current ensemble into a resampled ensemble. Number of indizes matches the ensemble size.
        """
        su = (
            jax.random.uniform(self.key, (self.N,)) + jnp.arange(self.N)
        ) / self.N
        _, self.key = jax.random.split(self.key)
        su = jnp.broadcast_to(su, (self.N, self.N))
        weights = jnp.exp(
            jnp.log(self.weights) - jnp.max(jnp.log(self.weights))
        )
        weights = weights / jnp.sum(weights)
        cumsum = jnp.transpose(jnp.cumsum(weights))
        cumsum = jnp.broadcast_to(cumsum, jnp.array([self.N, self.N]))
        comparison = jnp.greater(su, jnp.transpose(cumsum))
        return jnp.sum(comparison, axis=0)

    def PerformTimeStep(self, timestep):
        """Performs one timestep of overdamped Langevin dynamics, updates the weight vector, enforces the configuration space restriction and adapts the timestep if predefined acceptance
        rate is violated.

        Args:
            self: An instance of the SSPD-class. Changes of the ensemble positions and weight vectors are performed in place.
            timestep: Timestep for the overdamped Langevin dynamics. Is given in Ang*sqrt(u/eV).

        Returns:
            timestep: (Updated) timestep.
            acceptance: Acceptance ration of the overdamped Langevin dynamics step in this iteration.
        """

        # 1) Performing overdamped Langevin step. Due to possible rejection the new positions are just temporarily saved for know.
        nablaX = self.EvaluateEnergyGradient(self.X)
        G = jax.random.normal(self.key, shape=jnp.shape(self.X))
        _, self.key = jax.random.split(self.key)
        X_temp = (
            self.X
            - timestep * 1 / self.masses * nablaX
            + jnp.sqrt(2 * 1 / self.masses * self.inv_beta * timestep) * G
        )

        # 2) Updating the weight vector using the Hessian of the new positions
        laplaceX = self.EvaluateEnergyHessian(X_temp)
        laplaceX = laplaceX.reshape(self.N, self.dim_Y, self.dim_Y)
        Y_temp = self.Y - timestep * self.factor * jnp.reshape(
            jnp.matmul(laplaceX, jnp.expand_dims(self.Y, axis=2)),
            jnp.shape(self.Y),
        )

        # 3) Checking if the new configurations obey the configuration space restriction
        pos_ev = jax.vmap(NumberOfNegativeEVs)(laplaceX)
        pos_ev_x = jnp.repeat(pos_ev, self.dim_X)
        pos_ev_y = jnp.repeat(pos_ev, self.dim_Y)

        acceptance = jnp.sum(pos_ev_y <= 1) / (self.N * self.dim_Y)

        # 4) Only updating the saved configurations and weights where the configuration space restriction is obeyed
        self.X = jnp.where(
            (pos_ev_x <= 1).reshape((self.N, self.dim_X)), X_temp, self.X
        )
        self.Y = jnp.where(
            (pos_ev_y <= 1).reshape((self.N, self.dim_Y)), Y_temp, self.Y
        )

        # 5) Adapt the timestep according to the measured acceptance ratio
        if acceptance > self.max_acceptance:
            self.factor /= 1.01  # Introducing the factor ensures that the timestep updating the resampling weight stays constant. In practice, this procedure lead to a more consistent behaviour of the algorithm
            return 1.01 * timestep, acceptance
        elif acceptance < self.min_acceptance:
            self.factor /= 0.99
            return 0.99 * timestep, acceptance
        else:
            return timestep, acceptance

    def PerformIteration(self, timestep):
        """Performs one iteration of the whole SSPD sequence: 1) Normalize weight vectors. Estimate and check ESS. 2) If ESS is below the threshold, perform resampling. 3) Do further exploration using overdamped Langevin dynamics.

        Args:
            self: An instance of the SSPD-class. Changes of the weights, ensemble positions and weight vectors are performed in place.
            timestep: Timestep for the overdamped Langevin dynamics. Is given in Ang*sqrt(u/eV).

        Returns:
            timestep: (Updated) timestep.
            acceptance_ratio: Acceptance ration of the overdamped Langevin dynamics step in this iteration.
        """
        # 1)
        self.weights = vmap(jnp.linalg.norm)(self.Y).reshape(self.N)
        self.weights = jnp.log(self.weights)
        self.weights = jnp.exp(self.weights - jnp.max(self.weights))
        self.weights = jnp.divide(self.weights, jnp.sum(self.weights))
        ess = 1.0 / jnp.inner(self.weights, self.weights)
        print("ESS is " + str(ess))
        print("Threshold is " + str(self.threshold * self.N))

        if ess <= self.threshold * self.N:
            # 2)
            print("Currently resampling")
            self.resampling += 1

            indizes = self.StratifiedSample()
            self.X = self.X[indizes]
            self.Y = self.Y[indizes]
            self.Y = jnp.divide(
                self.Y,
                jnp.repeat(
                    jnp.reshape(
                        vmap(jnp.linalg.norm)(self.Y.at[indizes].get()),
                        (self.N, 1),
                    ),
                    jnp.shape(self.Y)[-1],
                    axis=-1,
                ),
            )  # Ensuring normalization of the weight vector

        # 3)
        timestep, acceptance_ratio = self.PerformTimeStep(timestep)
        return timestep, acceptance_ratio
