"""torch-sim integrator pair for NVT Stochastic Saddle Point Dynamics.

Use :func:`nvt_sspd_init` and :func:`nvt_sspd_step` as
``integrator=(nvt_sspd_init, nvt_sspd_step)`` in ``torch_sim.integrate``.
"""

from typing import Any
import logging

import torch

from torch_sim.models.interface import ModelInterface
from torch_sim.state import SimState
from torch_sim.state import _split_state, concatenate_states

from torch_sim.integrators.md import MDState
from torch_SSPD.NVT_SSPD import SSPDStateNVT
from torch_SSPD.integration.weight_update import weight_updating_step
from torch_SSPD.resampling import stratified_resampling

logger = logging.getLogger(__name__)


def _overdamped_langevin_step(
    state: MDState,
    dt: float | torch.Tensor,
    kT: float | torch.Tensor,
) -> MDState:
    """Euler-Maruyama step of overdamped Langevin dynamics.

    Updates the positions as ``x += dt * F / m + sqrt(2 kT dt / m) * xi`` with
    ``xi ~ N(0, 1)`` drawn from ``state.rng``. Momenta are not touched.

    Args:
        state: State with positions, forces and masses.
        dt: Timestep, scalar or shape [n_systems].
        kT: Temperature in energy units, scalar, or per system with shape
            [n_systems], or per atom with shape [n_atoms, 3].

    Returns:
        The same state with updated positions.

    Notes:
        - The scheme is not corrected by a Metropolis-Hastings step, so it carries a
          time-step bias.
        - Positions are not wrapped here; the caller does that.
    """

    dt = torch.as_tensor(dt, device=state.device, dtype=state.dtype)
    kT = torch.as_tensor(kT, device=state.device, dtype=state.dtype)

    if kT.shape != torch.Size([]) and kT.shape != state.positions.shape:
        kT = (
            kT.repeat_interleave(state.n_atoms_per_system, dim=0)
            .unsqueeze(-1)
            .expand(-1, 3)
        )

    # Generate random noise from normal distribution
    noise = torch.randn(
        state.positions.shape,
        device=state.device,
        dtype=state.dtype,
        generator=state.rng,
    )

    state.positions = (
        state.positions
        + dt * state.forces / state.masses[:, None]
        + torch.sqrt(2 / state.masses[:, None] * kT * dt) * noise
    )
    return state


def initialize_weight_vector(
    positions: torch.Tensor,
    system_idx: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Draw a random initial weight vector for every replica.

    Args:
        positions: Positions of all atoms, shape [n_atoms_total, 3].
        system_idx: Replica index of each atom, shape [n_atoms_total]. All
            replicas must contain the same number of atoms.
        generator: Optional random generator, for reproducibility.

    Returns:
        Tensor of shape [n_systems, 3 * n_atoms_per_system] with entries uniform in
        [0, 1). It is not normalised.
    """
    device = positions.device
    dtype = positions.dtype
    n_systems = len(torch.bincount(system_idx))
    weight_vector = torch.rand(
        positions.shape, device=device, dtype=dtype, generator=generator
    ).reshape((n_systems, -1))
    return weight_vector


def nvt_sspd_init(
    state: SimState,
    model: ModelInterface,
    *,
    kT: float | torch.Tensor,
    tilt_strength: float = 1.0,
    **_kwargs: Any,
) -> MDState:
    """Initialize an SSPD state from a torch-sim state.

    Evaluates energy and forces, sets momenta to zero (they are unused by the
    overdamped dynamics) and sets up the weight vector. If ``state`` already has a
    ``weight_vector`` (for example after an earlier integration stage) it and its
    ``weights`` are kept; otherwise a random vector is drawn. The weight vector is
    then normalised.

    To seed the RNG set ``state.rng = seed`` before calling.

    Args:
        model: Neural network model that computes energies and forces.
            Must return a dict with 'energy' and 'forces' keys.
        state: SimState containing positions, masses, cell, pbc, and other
            required state vars
        kT: Temperature in energy units. Accepted for the torch-sim integrator
            interface; not used during initialisation.
        tilt_strength: Exponent applied to the weight-vector norm when forming
            the replica weights.

    Returns:
        An :class:`SSPDStateNVT` with energy, forces, normalised ``weight_vector``,
        ``weights`` and ``tilt_strength`` set.
    """

    weight_vector = getattr(state, "weight_vector", None)
    if weight_vector is None:
        weight_vector = initialize_weight_vector(
            state.positions,
            state.system_idx,
            state.rng)
        weights = torch.linalg.norm(weight_vector, dim=(1))
    else:
        weight_vector = state.weight_vector
        weights = state.weights

    momenta = torch.zeros(
        state.positions.shape,
        device=state.device,
        dtype=state.dtype
    )


    model_output = model(state)


    sspd_state = SSPDStateNVT.from_state(
        state,
        momenta=momenta,
        energy=model_output["energy"],
        forces=model_output["forces"],
        weight_vector=weight_vector,
        weights=weights,
        tilt_strength=tilt_strength,
    )
    sspd_state.normalize_weight_vector()
    return sspd_state




def nvt_sspd_step(
    state: SimState,
    model: ModelInterface,
    *,
    dt: float | torch.Tensor,
    kT: float | torch.Tensor,
    threshold: float,
    overdamped_only: bool = False,
) -> MDState:
    """Perform one SSPD step: weight update, overdamped Langevin move, resampling.

    The sequence is:
    1. Evaluate energy and forces.
    2. Unless ``overdamped_only``, update the weight vector with the
       Hessian-vector product and recompute the weights.
    3. Overdamped Langevin (Euler-Maruyama) position update
       ``x += dt F / m + sqrt(2 kT dt / m) xi``.
    4. Wrap positions into the cell.
    5. Unless ``overdamped_only``, resample if ``ESS <= threshold * n_systems``
       and increment ``iteration_counter``.

    Args:
        state: Current SSPD state.
        model: Model returning 'energy' and 'forces'; when the weight update runs
            it must also provide 'hvp' (see ``weight_updating_step``).
        dt: Integration timestep, either scalar or shape [n_systems]
        kT: Target temperature in energy units, either scalar or
            with shape [n_systems]
        threshold: Resampling threshold as a fraction of the number of systems.
            0 never resamples (ESS >= 1); a value above 1 always resamples
            (ESS <= n_systems).
        overdamped_only: If True, only perform overdamped Langevin dynamics,
            with no weight update and no resampling.

    Returns:
        The updated state.

    Notes:
        - The dynamics are first-order (overdamped); momenta are not used.
        - Positions are wrapped into the cell if periodic boundaries are enabled.
        - The first-order scheme is not corrected by Metropolis-Hastings, so it
          carries a time-step bias.
    """
    device, dtype = model.device, model.dtype

    dt_tensor = torch.as_tensor(dt, device=device, dtype=dtype)
    kT_tensor = torch.as_tensor(kT, device=device, dtype=dtype)

    model_output = model(state)
    state.energy = model_output["energy"]
    state.forces = model_output["forces"]

    if not overdamped_only:
        state = weight_updating_step(state, model, dt_tensor)
    state = _overdamped_langevin_step(state, dt_tensor, kT_tensor)
    state.positions = state.wrap_positions


    logger.info(f"Current ESS: {state.ESS()}")

    if not overdamped_only:
        if state.ESS() <= threshold * state.n_systems:
            indizes = stratified_resampling(state).tolist()
            state = _split_state(state)
            state = [state[index] for index in indizes]
            state = concatenate_states(state)
            state.resampling_number += 1
            state.normalize_weight_vector()
            logger.info(f"performing resampling the {state.resampling_number} time")

        state.iteration_counter += 1

    return state
