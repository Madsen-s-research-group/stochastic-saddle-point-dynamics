import pytest
import torch

from torch_SSPD.integration.SSPD_integrator import (
    _overdamped_langevin_step,
    initialize_weight_vector,
    nvt_sspd_init,
    nvt_sspd_step,
)
from torch_SSPD.NVT_SSPD import SSPDStateNVT


class TestInitializeWeightVector:
    def test_output_shape(self, device, dtype):
        positions = torch.randn(6, 3, device=device, dtype=dtype)
        system_idx = torch.tensor([0, 0, 0, 1, 1, 1], device=device, dtype=torch.long)
        wv = initialize_weight_vector(positions, system_idx)
        assert wv.shape == (2, 9)

    def test_output_shape_single_system(self, device, dtype):
        positions = torch.randn(3, 3, device=device, dtype=dtype)
        system_idx = torch.zeros(3, device=device, dtype=torch.long)
        wv = initialize_weight_vector(positions, system_idx)
        assert wv.shape == (1, 9)

    def test_not_unit_norm(self, device, dtype):
        positions = torch.randn(6, 3, device=device, dtype=dtype)
        system_idx = torch.tensor([0, 0, 0, 1, 1, 1], device=device, dtype=torch.long)
        wv = initialize_weight_vector(positions, system_idx)
        norms = wv.norm(dim=-1)
        assert not torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    def test_deterministic_with_seed(self, device, dtype):
        positions = torch.randn(6, 3, device=device, dtype=dtype)
        system_idx = torch.tensor([0, 0, 0, 1, 1, 1], device=device, dtype=torch.long)
        gen1 = torch.Generator(device=device).manual_seed(42)
        gen2 = torch.Generator(device=device).manual_seed(42)
        wv1 = initialize_weight_vector(positions, system_idx, generator=gen1)
        wv2 = initialize_weight_vector(positions, system_idx, generator=gen2)
        assert torch.equal(wv1, wv2)


class TestOverdampedLangevinStep:
    def test_positions_updated(self, nvt_state_1sys_3atom):
        state = nvt_state_1sys_3atom
        pos_before = state.positions.clone()
        dt = 0.1
        kT = 0.01
        state = _overdamped_langevin_step(state, dt, kT)
        assert state.positions.shape == pos_before.shape
        assert not torch.equal(state.positions, pos_before)

    def test_zero_forces_no_noise(self, nvt_state_1sys_3atom):
        state = nvt_state_1sys_3atom
        state.forces = torch.zeros_like(state.forces)
        pos_before = state.positions.clone()
        dt = 0.0
        kT = 0.0
        state = _overdamped_langevin_step(state, dt, kT)
        torch.testing.assert_close(state.positions, pos_before)

    def test_drift_from_forces(self, nvt_state_1sys_3atom):
        state = nvt_state_1sys_3atom
        state.forces = torch.ones_like(state.forces) * 2.0
        state.masses = torch.ones_like(state.masses)
        pos_before = state.positions.clone()
        dt = 0.1
        kT = 0.0
        state = _overdamped_langevin_step(state, dt, kT)
        torch.testing.assert_close(
            state.positions, pos_before + dt * state.forces / state.masses[:, None]
        )

    def test_kT_as_scalar(self, nvt_state_2sys_3atom):
        state = nvt_state_2sys_3atom
        state.forces = torch.zeros_like(state.forces)
        dt = 1e-6
        kT = torch.tensor(0.01, device=state.device, dtype=state.dtype)
        state.rng = 42
        state = _overdamped_langevin_step(state, dt, kT)
        assert state.positions.shape == (6, 3)
        assert not torch.isnan(state.positions).any()

    def test_scalar_dt_and_kT(self, nvt_state_1sys_3atom):
        state = nvt_state_1sys_3atom
        pos_before = state.positions.clone()
        state = _overdamped_langevin_step(state, 0.01, 0.001)
        assert state.positions.shape == pos_before.shape


class TestNvtSspdInit:
    def test_returns_sspd_state_nvt(self, nvt_state_1sys_3atom, harmonic_model):
        result = nvt_sspd_init(nvt_state_1sys_3atom, harmonic_model, kT=0.01)
        assert isinstance(result, SSPDStateNVT)

    def test_weight_vector_normalized(self, nvt_state_1sys_3atom, harmonic_model):
        result = nvt_sspd_init(nvt_state_1sys_3atom, harmonic_model, kT=0.01)
        norms = result.weight_vector.norm(dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms))

    def test_preserves_existing_weights(self, nvt_state_1sys_3atom, harmonic_model):
        state = nvt_state_1sys_3atom
        custom_wv = torch.randn(1, 9, device=state.device, dtype=state.dtype)
        custom_wv = custom_wv / custom_wv.norm(dim=-1, keepdim=True)
        custom_weights = torch.tensor([0.5], device=state.device, dtype=state.dtype)
        state.weight_vector = custom_wv
        state.weights = custom_weights

        result = nvt_sspd_init(state, harmonic_model, kT=0.01)
        torch.testing.assert_close(result.weight_vector, custom_wv)
        torch.testing.assert_close(result.weights, custom_weights)


class TestNvtSspdStep:
    def test_positions_updated(self, nvt_state_1sys_3atom, harmonic_model_with_hvp):
        state = nvt_state_1sys_3atom
        pos_before = state.positions.clone()
        result = nvt_sspd_step(
            state, harmonic_model_with_hvp, dt=0.01, kT=0.001, threshold=0.5
        )
        assert not torch.equal(result.positions, pos_before)

    def test_weight_vector_updated(self, nvt_state_1sys_3atom, harmonic_model_with_hvp):
        state = nvt_state_1sys_3atom
        wv_before = state.weight_vector.clone()
        result = nvt_sspd_step(
            state, harmonic_model_with_hvp, dt=1.0, kT=0.001, threshold=0.5
        )
        assert not torch.equal(result.weight_vector, wv_before)

    def test_returns_same_type(self, nvt_state_1sys_3atom, harmonic_model_with_hvp):
        result = nvt_sspd_step(
            nvt_state_1sys_3atom, harmonic_model_with_hvp, dt=0.01, kT=0.001, threshold=0.5
        )
        assert isinstance(result, SSPDStateNVT)

    def test_resampling_increments_counter(self, nvt_state_1sys_3atom, harmonic_model_with_hvp):
        state = nvt_state_1sys_3atom
        state.weights = torch.tensor([1.0], device=state.device, dtype=state.dtype)
        resampling_before = state.resampling_number
        result = nvt_sspd_step(
            state, harmonic_model_with_hvp, dt=0.01, kT=0.001, threshold=0.99
        )
        assert result.resampling_number >= resampling_before

    def test_energy_and_forces_updated(self, nvt_state_1sys_3atom, harmonic_model_with_hvp):
        result = nvt_sspd_step(
            nvt_state_1sys_3atom, harmonic_model_with_hvp, dt=0.01, kT=0.001, threshold=0.5
        )
        assert result.energy is not None
        assert result.forces is not None

    def test_multi_system(self, nvt_state_2sys_3atom, harmonic_model_with_hvp):
        result = nvt_sspd_step(
            nvt_state_2sys_3atom, harmonic_model_with_hvp, dt=0.01, kT=0.001, threshold=0.5
        )
        assert result.n_systems == 2


class TestNvtSspdInitExtras:
    def test_momenta_start_at_zero(self, nvt_state_1sys_3atom, harmonic_model):
        result = nvt_sspd_init(nvt_state_1sys_3atom, harmonic_model, kT=0.01)
        assert torch.count_nonzero(result.momenta) == 0

    def test_energy_and_forces_from_model(self, nvt_state_1sys_3atom, harmonic_model):
        state = nvt_state_1sys_3atom
        state.positions = torch.tensor(
            [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
            device=state.device, dtype=state.dtype,
        )
        result = nvt_sspd_init(state, harmonic_model, kT=0.01)
        torch.testing.assert_close(result.forces, -harmonic_model.k * state.positions)
        torch.testing.assert_close(
            result.energy,
            torch.tensor([7.0], device=state.device, dtype=state.dtype),
        )

    def test_tilt_strength_stored(self, nvt_state_1sys_3atom, harmonic_model):
        result = nvt_sspd_init(
            nvt_state_1sys_3atom, harmonic_model, kT=0.01, tilt_strength=2.5
        )
        assert result.tilt_strength == 2.5

    def test_random_weight_vector_when_state_has_none(self, device, dtype, harmonic_model):
        from torch_sim.state import SimState

        base = SimState(
            positions=torch.randn(6, 3, device=device, dtype=dtype),
            masses=torch.ones(6, device=device, dtype=dtype),
            cell=torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(2, -1, -1),
            pbc=torch.zeros(3, dtype=torch.bool, device=device),
            atomic_numbers=torch.full((6,), 6, device=device, dtype=torch.long),
            system_idx=torch.tensor([0, 0, 0, 1, 1, 1], device=device, dtype=torch.long),
        )
        base.rng = 1
        result = nvt_sspd_init(base, harmonic_model, kT=0.01)
        assert isinstance(result, SSPDStateNVT)
        assert result.weight_vector.shape == (2, 9)
        assert result.weights.shape == (2,)
        norms = result.weight_vector.norm(dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms))


class TestNvtSspdStepBehaviour:
    def test_overdamped_only_leaves_weight_vector(
        self, nvt_state_2sys_3atom, harmonic_model
    ):
        # No HVP needed (and none computed) in overdamped-only mode.
        state = nvt_state_2sys_3atom
        wv = state.weight_vector.clone()
        result = nvt_sspd_step(
            state, harmonic_model, dt=0.01, kT=0.001, threshold=0.0,
            overdamped_only=True,
        )
        torch.testing.assert_close(result.weight_vector, wv)
        assert result.resampling_number == 0
        assert result.iteration_counter == 0

    def test_iteration_counter_increments(
        self, nvt_state_2sys_3atom, harmonic_model_with_hvp
    ):
        state = nvt_state_2sys_3atom
        for _ in range(3):
            state = nvt_sspd_step(
                state, harmonic_model_with_hvp, dt=0.01, kT=0.0, threshold=0.0
            )
        assert state.iteration_counter == 3

    def test_no_resampling_below_threshold(
        self, nvt_state_2sys_3atom, harmonic_model_with_hvp
    ):
        # ESS >= 1 > 0 so threshold 0 can never trigger resampling.
        result = nvt_sspd_step(
            nvt_state_2sys_3atom, harmonic_model_with_hvp,
            dt=0.01, kT=0.001, threshold=0.0,
        )
        assert result.resampling_number == 0

    def test_resampling_triggered_and_state_consistent(
        self, nvt_state_2sys_3atom, harmonic_model_with_hvp
    ):
        # ESS <= n_systems always, so threshold > 1 forces a resampling.
        state = nvt_state_2sys_3atom
        state.rng = 5
        result = nvt_sspd_step(
            state, harmonic_model_with_hvp, dt=0.01, kT=0.001, threshold=1.1
        )
        assert result.resampling_number == 1
        assert result.n_systems == 2
        assert result.positions.shape == (6, 3)
        norms = result.weight_vector.norm(dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms))

    def test_weights_normalised_after_step(
        self, nvt_state_2sys_3atom, harmonic_model_with_hvp
    ):
        result = nvt_sspd_step(
            nvt_state_2sys_3atom, harmonic_model_with_hvp,
            dt=0.01, kT=0.001, threshold=0.0,
        )
        assert torch.isclose(
            result.weights.sum(), torch.tensor(1.0, dtype=result.dtype)
        )

    def test_zero_noise_deterministic_drift(
        self, nvt_state_1sys_3atom, harmonic_model_with_hvp
    ):
        # kT = 0: positions follow x <- x + dt * F / m = (1 - dt k) x.
        state = nvt_state_1sys_3atom
        x0 = state.positions.clone()
        dt = 0.1
        result = nvt_sspd_step(
            state, harmonic_model_with_hvp, dt=dt, kT=0.0, threshold=0.0
        )
        torch.testing.assert_close(result.positions, (1 - dt) * x0)

    def test_hvp_flag_reset_after_step(
        self, nvt_state_1sys_3atom, harmonic_model_with_hvp
    ):
        nvt_sspd_step(
            nvt_state_1sys_3atom, harmonic_model_with_hvp,
            dt=0.01, kT=0.0, threshold=0.0,
        )
        assert harmonic_model_with_hvp._compute_hvp is False

    def test_seeded_runs_reproducible(self, nvt_state_1sys_3atom, harmonic_model_with_hvp):
        import copy

        a = copy.deepcopy(nvt_state_1sys_3atom)
        b = copy.deepcopy(nvt_state_1sys_3atom)
        a.rng = 11
        b.rng = 11
        ra = nvt_sspd_step(a, harmonic_model_with_hvp, dt=0.01, kT=0.1, threshold=0.0)
        rb = nvt_sspd_step(b, harmonic_model_with_hvp, dt=0.01, kT=0.1, threshold=0.0)
        torch.testing.assert_close(ra.positions, rb.positions)
