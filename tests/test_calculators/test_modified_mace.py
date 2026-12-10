import pytest
import torch
from ase.build import bulk
from torch_sim.io import atoms_to_state

from torch_SSPD.calculators.modified_mace import MaceModel
from torch_SSPD.NVT_SSPD import SSPDStateNVT


@pytest.fixture(scope="session")
def mace_small_model():
    pytest.importorskip("mace.calculators")
    from mace.calculators import mace_mp

    calc = mace_mp(model="small", device="cpu")
    return calc.models[0]


@pytest.mark.mace
class TestMaceModel:
    def test_creation(self, mace_small_model, device, dtype):
        mm = MaceModel(
            model=mace_small_model,
            device=device,
            dtype=dtype,
            compute_forces=False,
        )
        assert hasattr(mm, "model")
        assert mm.r_max is not None
        assert mm.z_table is not None

        si = bulk("Si", crystalstructure="diamond", a=5.43)
        state = atoms_to_state([si], device=device, dtype=dtype)
        mm2 = MaceModel(
            model=mace_small_model,
            device=device,
            dtype=dtype,
            compute_forces=False,
            atomic_numbers=state.atomic_numbers,
            system_idx=state.system_idx,
        )
        assert mm2.atomic_numbers_in_init
        assert mm2.system_idx_in_init

    def test_forward_energy(self, mace_small_model, device, dtype):
        mm = MaceModel(
            model=mace_small_model,
            device=device,
            dtype=dtype,
            compute_forces=False,
        )
        si = bulk("Si", crystalstructure="diamond", a=5.43)
        state = atoms_to_state([si], device=device, dtype=dtype)
        results = mm(state)
        assert "energy" in results
        assert results["energy"].shape == (1,)

    def test_forward_forces(self, mace_small_model, device, dtype):
        mm = MaceModel(
            model=mace_small_model,
            device=device,
            dtype=dtype,
            compute_forces=True,
        )
        si = bulk("Si", crystalstructure="diamond", a=5.43)
        state = atoms_to_state([si], device=device, dtype=dtype)
        results = mm(state)
        assert "forces" in results
        assert results["forces"].shape == (2, 3)

    def test_batched_systems(self, mace_small_model, device, dtype):
        mm = MaceModel(
            model=mace_small_model,
            device=device,
            dtype=dtype,
            compute_forces=False,
        )
        si = bulk("Si", crystalstructure="diamond", a=5.43)
        state = atoms_to_state([si, si], device=device, dtype=dtype)
        assert state.n_systems == 2
        results = mm(state)
        assert results["energy"].shape == (2,)

    def test_forward_hvp(self, mace_small_model, device, dtype):
        mm = MaceModel(
            model=mace_small_model,
            device=device,
            dtype=dtype,
            compute_forces=False,
            compute_hvp=True,
        )
        si = bulk("Si", crystalstructure="diamond", a=5.43)
        base_state = atoms_to_state([si], device=device, dtype=dtype)
        weight_vector = torch.randn(1, 6, device=device, dtype=dtype)
        weight_vector = weight_vector / weight_vector.norm(dim=-1, keepdim=True)
        state = SSPDStateNVT.from_state(
            base_state,
            momenta=torch.zeros_like(base_state.positions),
            energy=torch.zeros(1, device=device, dtype=dtype),
            forces=torch.zeros_like(base_state.positions),
            weight_vector=weight_vector,
            weights=torch.ones(1, device=device, dtype=dtype),
        )
        results = mm(state)
        assert "hvp" in results
        assert results["hvp"].shape == weight_vector.shape

    def test_weight_idx_filtering(self, mace_small_model, device, dtype):
        weight_idx = torch.tensor([0], device=device, dtype=torch.long)
        mm = MaceModel(
            model=mace_small_model,
            device=device,
            dtype=dtype,
            compute_forces=False,
            compute_hvp=True,
            weight_idx=weight_idx,
        )
        si = bulk("Si", crystalstructure="diamond", a=5.43)
        base_state = atoms_to_state([si], device=device, dtype=dtype)
        weight_vector = torch.randn(1, 6, device=device, dtype=dtype)
        weight_vector = weight_vector / weight_vector.norm(dim=-1, keepdim=True)
        state = SSPDStateNVT.from_state(
            base_state,
            momenta=torch.zeros_like(base_state.positions),
            energy=torch.zeros(1, device=device, dtype=dtype),
            forces=torch.zeros_like(base_state.positions),
            weight_vector=weight_vector,
            weights=torch.ones(1, device=device, dtype=dtype),
        )
        results = mm(state)
        assert "hvp" in results
        assert results["hvp"].shape == weight_vector.shape

    def test_dtype_mismatch(self, mace_small_model, device):
        mm = MaceModel(
            model=mace_small_model,
            device=device,
            dtype=torch.float32,
            compute_forces=False,
        )
        si = bulk("Si", crystalstructure="diamond", a=5.43)
        state = atoms_to_state([si], device=device, dtype=torch.float64)
        with pytest.raises((RuntimeError, TypeError)):
            mm(state)

    def test_forward_no_forces(self, mace_small_model, device, dtype):
        mm = MaceModel(
            model=mace_small_model,
            device=device,
            dtype=dtype,
            compute_forces=False,
        )
        si = bulk("Si", crystalstructure="diamond", a=5.43)
        state = atoms_to_state([si], device=device, dtype=dtype)
        results = mm(state)
        assert "forces" not in results

    def test_atomic_numbers_in_init(self, mace_small_model, device, dtype):
        si = bulk("Si", crystalstructure="diamond", a=5.43)
        state = atoms_to_state([si], device=device, dtype=dtype)
        mm = MaceModel(
            model=mace_small_model,
            device=device,
            dtype=dtype,
            compute_forces=False,
            atomic_numbers=state.atomic_numbers,
            system_idx=state.system_idx,
        )
        results = mm(state)
        assert "energy" in results

        wrong_an = torch.tensor([14, 14, 14], device=device, dtype=torch.long)
        mm2 = MaceModel(
            model=mace_small_model,
            device=device,
            dtype=dtype,
            compute_forces=False,
            atomic_numbers=wrong_an,
            system_idx=torch.zeros(3, device=device, dtype=torch.long),
        )
        with pytest.raises(ValueError, match="Expected 3 atoms, got 2"):
            mm2(state)

    def test_pbc_wrapping(self, mace_small_model, device, dtype):
        mm = MaceModel(
            model=mace_small_model,
            device=device,
            dtype=dtype,
            compute_forces=False,
        )
        si = bulk("Si", crystalstructure="diamond", a=5.43)
        si.positions[0] += 10.0
        state = atoms_to_state([si], device=device, dtype=dtype)
        results = mm(state)
        assert "energy" in results


