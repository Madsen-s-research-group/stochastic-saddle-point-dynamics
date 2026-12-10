"""Update of the SSPD weight vector with the Hessian-vector product."""

from typing import Any

import torch

from torch_sim.models.interface import ModelInterface
from torch_sim.state import SimState

from torch_SSPD.NVT_SSPD import SSPDStateNVT


def weight_updating_step(
    state: SSPDStateNVT,
    model: ModelInterface,
    dt: float | torch.Tensor,
) -> SSPDStateNVT:
    """Advance the weight vector by one explicit Euler step and refresh the weights.

    Evaluates ``H(x) Y`` with the model and sets ``Y <- Y - dt * H(x) Y``, so the
    length of ``Y`` grows along directions of negative curvature. Afterwards
    :meth:`SSPDStateNVT.calc_weights` projects out rigid modes and recomputes
    ``state.weights``.

    Args:
        state: SSPD state; ``state.weight_vector`` is the vector the Hessian acts on.
        model: Model returning an ``"hvp"`` entry of the same shape as
            ``state.weight_vector`` when its ``_compute_hvp`` flag is set. The flag
            is switched on for this call and reset to ``False`` afterwards.
        dt: Timestep, scalar or tensor.

    Returns:
        The same ``state`` object with updated ``weight_vector`` and ``weights``.

    Notes:
        - The Hessian-vector product is evaluated by the model, not here.
        - Explicit Euler is only stable for ``dt`` small compared with the
          inverse of the largest Hessian eigenvalue.
    """
    device, dtype = model.device, model.dtype

    dt_tensor = torch.as_tensor(dt, device=device, dtype=dtype)

    model._compute_hvp = True
    model_output = model(state)
    hvp = model_output["hvp"]
    model._compute_hvp = False

    masses = state.masses[:, None].expand(-1, 3).reshape(hvp.shape)
    state.weight_vector = state.weight_vector - dt_tensor * hvp
    state.calc_weights()

    return state


