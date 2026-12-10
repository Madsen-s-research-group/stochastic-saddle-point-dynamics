"""Resampling strategies for an SSPD ensemble."""

from typing import Any

import torch

from torch_sim.state import SimState


def stratified_resampling(
    state: SimState,
) -> torch.Tensor:
    """Stratified resampling of the replicas according to their weights.

    The unit interval is divided into ``n_systems`` equal strata and one uniform
    point is drawn in each (using ``state.rng``). Each point selects the replica
    whose cumulative weight interval contains it. Compared with plain multinomial
    resampling this has lower variance: a replica with weight ``w`` is selected
    ``floor(n w)`` or ``ceil(n w)`` times.

    Args:
        state: State with ``n_systems`` replicas and normalised ``weights``
            (shape [n_systems]).

    Returns:
        ``LongTensor`` of shape [n_systems]; entry ``k`` is the index of the
        replica to copy into slot ``k`` of the new ensemble.
    """

    n_systems = state.n_systems
    device = state.device
    dtype = state.dtype
    generator = state.rng

    su = (
        torch.rand((n_systems,), generator=generator, dtype=dtype, device=device)
        + torch.arange(n_systems, device=device, dtype=dtype)
    ) / n_systems
    su = torch.broadcast_to(su, (n_systems, n_systems))
    cumsum = torch.cumsum(state.weights, dim=0)
    cumsum = torch.broadcast_to(cumsum, (n_systems, n_systems))
    comparison = torch.greater(su, torch.transpose(cumsum, 0, 1))
    return torch.sum(comparison, axis=0)
