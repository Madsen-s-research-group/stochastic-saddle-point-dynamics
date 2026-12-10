import functools
import pytest
import torch

from torch_SSPD.calculators.modified_pair_potential import (
    PairPotentialModel,
    full_to_half_list,
)
from torch_sim.state import SimState


def _harmonic_pair(dr: torch.Tensor, zi: torch.Tensor, zj: torch.Tensor) -> torch.Tensor:
    return 0.5 * dr**2


def _lennard_jones_pair(
    dr: torch.Tensor,
    zi: torch.Tensor,
    zj: torch.Tensor,
    sigma: float = 1.0,
    epsilon: float = 1.0,
) -> torch.Tensor:
    idr6 = (sigma / dr).pow(6)
    idr12 = idr6 * idr6
    energy = 4.0 * epsilon * (idr12 - idr6)
    return torch.where(dr > 0, energy, torch.zeros_like(energy))


class TestFullToHalfList:
    def test_removes_duplicates(self, device):
        mapping = torch.tensor([[0, 1, 2, 0, 1, 2], [1, 2, 0, 2, 0, 1]], device=device)
        system_mapping = torch.zeros(6, device=device, dtype=torch.long)
        shifts_idx = torch.zeros(6, 3, device=device, dtype=torch.float64)
        new_mapping, new_sys, new_shifts = full_to_half_list(
            mapping, system_mapping, shifts_idx
        )
        n_unique = new_mapping.shape[1]
        assert n_unique < mapping.shape[1]
        assert n_unique == 3

    def test_half_list_self_pairs(self, device):
        mapping = torch.tensor([[0, 0], [0, 0]], device=device)
        system_mapping = torch.zeros(2, device=device, dtype=torch.long)
        shifts_idx = torch.tensor(
            [[0, 0, 0], [1, 0, 0]], device=device, dtype=torch.float64
        )
        new_mapping, _, _ = full_to_half_list(mapping, system_mapping, shifts_idx)
        assert new_mapping.shape[1] == 1

    def test_keeps_i_lt_j(self, device):
        mapping = torch.tensor(
            [[0, 1, 2, 0, 1, 2], [1, 2, 0, 2, 0, 1]], device=device
        )
        system_mapping = torch.zeros(6, device=device, dtype=torch.long)
        shifts_idx = torch.zeros(6, 3, device=device, dtype=torch.float64)
        new_mapping, _, _ = full_to_half_list(mapping, system_mapping, shifts_idx)
        for i in range(new_mapping.shape[1]):
            assert new_mapping[0, i] < new_mapping[1, i]


class TestPairPotentialModel:
    def test_creation(self, device, dtype):
        pair_fn = functools.partial(_harmonic_pair)
        model = PairPotentialModel(
            pair_fn=pair_fn, cutoff=5.0,
            device=device, dtype=dtype,
        )
        assert model.cutoff is not None

    def test_forward_returns_energy(self, device, dtype):
        pair_fn = functools.partial(_harmonic_pair)
        model = PairPotentialModel(
            pair_fn=pair_fn, cutoff=5.0,
            device=device, dtype=dtype, compute_forces=False,
        )
        state = SimState(
            positions=torch.tensor(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                device=device, dtype=dtype,
            ),
            masses=torch.ones(2, device=device, dtype=dtype),
            cell=torch.eye(3, device=device, dtype=dtype).unsqueeze(0) * 10.0,
            pbc=torch.zeros(3, dtype=torch.bool, device=device),
            atomic_numbers=torch.full((2,), 6, device=device, dtype=torch.long),
            system_idx=torch.zeros(2, device=device, dtype=torch.long),
        )
        results = model(state)
        assert "energy" in results
        energy_val = results["energy"]
        assert energy_val.shape == (1,)
        assert energy_val[0] > 0

    def test_forward_with_forces(self, device, dtype):
        pair_fn = functools.partial(_harmonic_pair)
        model = PairPotentialModel(
            pair_fn=pair_fn, cutoff=5.0,
            device=device, dtype=dtype, compute_forces=True,
        )
        state = SimState(
            positions=torch.tensor(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                device=device, dtype=dtype,
            ),
            masses=torch.ones(2, device=device, dtype=dtype),
            cell=torch.eye(3, device=device, dtype=dtype).unsqueeze(0) * 10.0,
            pbc=torch.zeros(3, dtype=torch.bool, device=device),
            atomic_numbers=torch.full((2,), 6, device=device, dtype=torch.long),
            system_idx=torch.zeros(2, device=device, dtype=torch.long),
        )
        results = model(state)
        assert "forces" in results
        assert results["forces"].shape == (2, 3)

    def test_dtype_mismatch_error(self, device):
        pair_fn = functools.partial(_harmonic_pair)
        model = PairPotentialModel(
            pair_fn=pair_fn, cutoff=5.0,
            device=device, dtype=torch.float32,
        )
        state = SimState(
            positions=torch.tensor(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                device=device, dtype=torch.float64,
            ),
            masses=torch.ones(2, device=device, dtype=torch.float64),
            cell=torch.eye(3, device=device, dtype=torch.float64).unsqueeze(0) * 10.0,
            pbc=torch.zeros(3, dtype=torch.bool, device=device),
            atomic_numbers=torch.full((2,), 6, device=device, dtype=torch.long),
            system_idx=torch.zeros(2, device=device, dtype=torch.long),
        )
        with pytest.raises(TypeError, match="dtype"):
            model(state)

    def test_forward_with_hvp(self, device, dtype):
        pair_fn = functools.partial(_lennard_jones_pair)
        model = PairPotentialModel(
            pair_fn=pair_fn, cutoff=5.0,
            device=device, dtype=dtype,
            compute_forces=True, compute_hvp=True,
        )
        from torch_SSPD.NVT_SSPD import SSPDStateNVT
        state = SimState(
            positions=torch.tensor(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                device=device, dtype=dtype,
            ),
            masses=torch.ones(2, device=device, dtype=dtype),
            cell=torch.eye(3, device=device, dtype=dtype).unsqueeze(0) * 10.0,
            pbc=torch.zeros(3, dtype=torch.bool, device=device),
            atomic_numbers=torch.full((2,), 6, device=device, dtype=torch.long),
            system_idx=torch.zeros(2, device=device, dtype=torch.long),
        )
        weight_vector = torch.randn(1, 6, device=device, dtype=dtype)
        sspd_state = SSPDStateNVT.from_state(
            state,
            momenta=torch.zeros_like(state.positions),
            energy=torch.zeros(1, device=device, dtype=dtype),
            forces=torch.zeros_like(state.positions),
            weight_vector=weight_vector,
            weights=torch.ones(1, device=device, dtype=dtype),
        )
        results = model(sspd_state)
        assert "hvp" in results
        assert results["hvp"].shape == weight_vector.shape

    def test_batched_systems(self, device, dtype):
        pair_fn = functools.partial(_harmonic_pair)
        model = PairPotentialModel(
            pair_fn=pair_fn, cutoff=5.0,
            device=device, dtype=dtype, compute_forces=False,
        )
        state = SimState(
            positions=torch.tensor(
                [
                    [0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0], [2.0, 0.0, 0.0],
                ],
                device=device, dtype=dtype,
            ),
            masses=torch.ones(4, device=device, dtype=dtype),
            cell=torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(2, -1, -1) * 10.0,
            pbc=torch.zeros(3, dtype=torch.bool, device=device),
            atomic_numbers=torch.full((4,), 6, device=device, dtype=torch.long),
            system_idx=torch.tensor([0, 0, 1, 1], device=device, dtype=torch.long),
        )
        results = model(state)
        assert results["energy"].shape == (2,)

    def test_half_list_forward(self, device, dtype):
        pair_fn = functools.partial(_harmonic_pair)
        model = PairPotentialModel(
            pair_fn=pair_fn, cutoff=5.0,
            device=device, dtype=dtype,
            compute_forces=False, reduce_to_half_list=True,
        )
        state = SimState(
            positions=torch.tensor(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                device=device, dtype=dtype,
            ),
            masses=torch.ones(2, device=device, dtype=dtype),
            cell=torch.eye(3, device=device, dtype=dtype).unsqueeze(0) * 10.0,
            pbc=torch.zeros(3, dtype=torch.bool, device=device),
            atomic_numbers=torch.full((2,), 6, device=device, dtype=torch.long),
            system_idx=torch.zeros(2, device=device, dtype=torch.long),
        )
        results = model(state)
        assert "energy" in results

    def test_retain_graph(self, device, dtype):
        pair_fn = functools.partial(_harmonic_pair)
        model = PairPotentialModel(
            pair_fn=pair_fn, cutoff=5.0,
            device=device, dtype=dtype,
            compute_forces=True, retain_graph=True,
        )
        state = SimState(
            positions=torch.tensor(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                device=device, dtype=dtype,
            ),
            masses=torch.ones(2, device=device, dtype=dtype),
            cell=torch.eye(3, device=device, dtype=dtype).unsqueeze(0) * 10.0,
            pbc=torch.zeros(3, dtype=torch.bool, device=device),
            atomic_numbers=torch.full((2,), 6, device=device, dtype=torch.long),
            system_idx=torch.zeros(2, device=device, dtype=torch.long),
        )
        results = model(state)
        assert "forces" in results
        assert "energy" in results
