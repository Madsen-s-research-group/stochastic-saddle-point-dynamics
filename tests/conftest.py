from __future__ import annotations

from typing import Any

import pytest
import torch

from torch_sim.models.interface import ModelInterface
from torch_sim.state import SimState

from torch_SSPD.NVT_SSPD import SSPDStateNVT


class HarmonicModel(ModelInterface):
    """Quadratic energy model E = 0.5 * k * sum(x^2) per atom.

    Hessian is k*I, so HVP(v) = k*v.
    """

    def __init__(
        self,
        k: float = 1.0,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float64,
        *,
        compute_forces: bool = True,
        compute_hvp: bool = False,
    ) -> None:
        super().__init__()
        self._device = device or torch.device("cpu")
        self._dtype = dtype
        self._compute_forces = compute_forces
        self._compute_hvp = compute_hvp
        self._compute_stress = False
        self.k = k

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    @property
    def compute_forces(self) -> bool:
        return self._compute_forces

    @property
    def compute_stress(self) -> bool:
        return self._compute_stress

    @property
    def memory_scales_with(self) -> str:
        return "n_atoms"

    def forward(  # noqa: C901
        self, state: SimState, **kwargs: Any
    ) -> dict[str, torch.Tensor]:
        positions = state.positions
        system_idx = state.system_idx
        n_systems = state.n_systems
        device = self.device
        dtype = self.dtype

        energy_per_atom = 0.5 * self.k * torch.sum(positions**2, dim=1)
        energy = torch.zeros(n_systems, device=device, dtype=dtype)
        energy = energy.index_add(0, system_idx, energy_per_atom)
        results: dict[str, torch.Tensor] = {"energy": energy}

        if self._compute_forces:
            results["forces"] = -self.k * positions

        if self._compute_hvp:
            weight_vector = state.weight_vector

            def energy_fn(pos: torch.Tensor) -> torch.Tensor:
                pos = pos.view(-1, 3)
                ea = 0.5 * self.k * torch.sum(pos**2, dim=1)
                e = torch.zeros(n_systems, device=device, dtype=dtype)
                e = e.index_add(0, system_idx, ea)
                return torch.sum(e)

            hvp = torch.autograd.functional.vhp(
                energy_fn,
                positions.reshape(-1),
                weight_vector.reshape(-1),
            )[1]
            hvp = hvp.reshape(weight_vector.shape)
            results["hvp"] = hvp

        return results


@pytest.fixture
def device() -> torch.device:
    return torch.device("cpu")


@pytest.fixture
def dtype() -> torch.dtype:
    return torch.float64


@pytest.fixture
def harmonic_model(device: torch.device, dtype: torch.dtype) -> HarmonicModel:
    return HarmonicModel(k=1.0, device=device, dtype=dtype)


@pytest.fixture
def harmonic_model_with_hvp(
    device: torch.device, dtype: torch.dtype
) -> HarmonicModel:
    return HarmonicModel(k=1.0, device=device, dtype=dtype, compute_hvp=True)


@pytest.fixture
def nvt_state_1sys_3atom(
    device: torch.device, dtype: torch.dtype
) -> SSPDStateNVT:
    n_systems = 1
    n_atoms = 3
    state = SimState(
        positions=torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            device=device,
            dtype=dtype,
        ),
        masses=torch.ones(n_atoms, device=device, dtype=dtype),
        cell=torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(n_systems, -1, -1),
        pbc=torch.zeros(3, dtype=torch.bool, device=device),
        atomic_numbers=torch.full((n_atoms,), 6, device=device, dtype=torch.long),
        system_idx=torch.zeros(n_atoms, device=device, dtype=torch.long),
    )
    weight_vector = torch.randn(
        n_systems, n_atoms * 3, device=device, dtype=dtype
    )
    weight_vector = weight_vector / weight_vector.norm(dim=-1, keepdim=True)
    weights = torch.ones(n_systems, device=device, dtype=dtype) / n_systems

    sspd_state = SSPDStateNVT.from_state(
        state,
        momenta=torch.zeros_like(state.positions),
        energy=torch.zeros(n_systems, device=device, dtype=dtype),
        forces=torch.zeros_like(state.positions),
        weight_vector=weight_vector,
        weights=weights,
    )
    return sspd_state


@pytest.fixture
def nvt_state_2sys_3atom(
    device: torch.device, dtype: torch.dtype
) -> SSPDStateNVT:
    n_systems = 2
    n_atoms = 6
    state = SimState(
        positions=torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.5, 0.5, 0.0],
                [1.5, 0.5, 0.0],
                [0.5, 1.5, 0.0],
            ],
            device=device,
            dtype=dtype,
        ),
        masses=torch.ones(n_atoms, device=device, dtype=dtype),
        cell=torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(n_systems, -1, -1),
        pbc=torch.zeros(3, dtype=torch.bool, device=device),
        atomic_numbers=torch.full((n_atoms,), 6, device=device, dtype=torch.long),
        system_idx=torch.tensor(
            [0, 0, 0, 1, 1, 1], device=device, dtype=torch.long
        ),
    )
    weight_vector = torch.randn(
        n_systems, 3 * 3, device=device, dtype=dtype
    )
    weight_vector = weight_vector / weight_vector.norm(dim=-1, keepdim=True)
    weights = torch.ones(n_systems, device=device, dtype=dtype) / n_systems

    sspd_state = SSPDStateNVT.from_state(
        state,
        momenta=torch.zeros_like(state.positions),
        energy=torch.zeros(n_systems, device=device, dtype=dtype),
        forces=torch.zeros_like(state.positions),
        weight_vector=weight_vector,
        weights=weights,
    )
    return sspd_state


@pytest.fixture
def nvt_state_4sys_2atom(
    device: torch.device, dtype: torch.dtype
) -> SSPDStateNVT:
    n_systems = 4
    n_atoms = 8
    state = SimState(
        positions=torch.randn(n_atoms, 3, device=device, dtype=dtype),
        masses=torch.ones(n_atoms, device=device, dtype=dtype),
        cell=torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(n_systems, -1, -1),
        pbc=torch.zeros(3, dtype=torch.bool, device=device),
        atomic_numbers=torch.full((n_atoms,), 6, device=device, dtype=torch.long),
        system_idx=torch.repeat_interleave(
            torch.arange(n_systems, device=device, dtype=torch.long), 2
        ),
    )
    weight_vector = torch.randn(
        n_systems, 2 * 3, device=device, dtype=dtype
    )
    weight_vector = weight_vector / weight_vector.norm(dim=-1, keepdim=True)
    weights = torch.ones(n_systems, device=device, dtype=dtype) / n_systems

    sspd_state = SSPDStateNVT.from_state(
        state,
        momenta=torch.zeros_like(state.positions),
        energy=torch.zeros(n_systems, device=device, dtype=dtype),
        forces=torch.zeros_like(state.positions),
        weight_vector=weight_vector,
        weights=weights,
    )
    return sspd_state


def pytest_configure(config):
    config.addinivalue_line("markers", "mace: tests that require the mace package")
