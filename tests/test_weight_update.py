import torch

from torch_SSPD.integration.weight_update import weight_updating_step


def _rigid_overlaps(state):
    """Translation and rotation components of each system's weight vector."""
    n_sys = state.n_systems
    R = state.positions.reshape(n_sys, -1, 3)
    W = state.weight_vector.reshape(n_sys, -1, 3)
    trans = W.sum(dim=1)
    ang = torch.cross(R - R.mean(dim=1, keepdim=True), W, dim=-1).sum(dim=1)
    return trans, ang


class TestWeightUpdatingStep:
    def test_returns_same_state_type(self, nvt_state_1sys_3atom, harmonic_model_with_hvp):
        state = nvt_state_1sys_3atom
        result = weight_updating_step(state, harmonic_model_with_hvp, 0.1)
        assert type(result) is type(nvt_state_1sys_3atom)

    def test_shapes_preserved(self, nvt_state_2sys_3atom, harmonic_model_with_hvp):
        result = weight_updating_step(nvt_state_2sys_3atom, harmonic_model_with_hvp, 0.1)
        assert result.weight_vector.shape == (2, 9)
        assert result.weights.shape == (2,)

    def test_explicit_euler_norm_for_harmonic_model(
        self, nvt_state_1sys_3atom, harmonic_model_with_hvp
    ):
        # H = k I, so the drift step scales w by (1 - dt k); projecting out rigid
        # modes is rescaled back to that norm, so the norm is (1 - dt k) |w|.
        state = nvt_state_1sys_3atom
        dt = 0.25
        norm_before = state.weight_vector.norm(dim=-1)
        result = weight_updating_step(state, harmonic_model_with_hvp, dt)
        expected = (1 - dt * harmonic_model_with_hvp.k) * norm_before
        torch.testing.assert_close(result.weight_vector.norm(dim=-1), expected)

    def test_zero_dt_only_projects(self, nvt_state_1sys_3atom, harmonic_model_with_hvp):
        state = nvt_state_1sys_3atom
        norm_before = state.weight_vector.norm(dim=-1)
        result = weight_updating_step(state, harmonic_model_with_hvp, 0.0)
        torch.testing.assert_close(result.weight_vector.norm(dim=-1), norm_before)
        trans, ang = _rigid_overlaps(result)
        assert trans.abs().max() < 1e-8
        assert ang.abs().max() < 1e-8

    def test_rigid_modes_removed(self, nvt_state_2sys_3atom, harmonic_model_with_hvp):
        result = weight_updating_step(nvt_state_2sys_3atom, harmonic_model_with_hvp, 0.1)
        trans, ang = _rigid_overlaps(result)
        assert trans.abs().max() < 1e-8
        assert ang.abs().max() < 1e-8

    def test_weights_normalised(self, nvt_state_2sys_3atom, harmonic_model_with_hvp):
        result = weight_updating_step(nvt_state_2sys_3atom, harmonic_model_with_hvp, 0.1)
        assert torch.isclose(result.weights.sum(), torch.tensor(1.0, dtype=result.dtype))
        assert torch.all(result.weights > 0)

    def test_hvp_flag_reset(self, nvt_state_1sys_3atom, harmonic_model_with_hvp):
        weight_updating_step(nvt_state_1sys_3atom, harmonic_model_with_hvp, 0.1)
        assert harmonic_model_with_hvp._compute_hvp is False

    def test_flag_set_even_if_model_starts_without_hvp(
        self, nvt_state_1sys_3atom, harmonic_model
    ):
        # The step switches HVP on for its own model call.
        result = weight_updating_step(nvt_state_1sys_3atom, harmonic_model, 0.1)
        assert result.weight_vector.shape == (1, 9)
        assert harmonic_model._compute_hvp is False

    def test_stiffer_model_shrinks_vector_more(self, nvt_state_1sys_3atom, device, dtype):
        import copy

        from tests.conftest import HarmonicModel

        soft = HarmonicModel(k=0.5, device=device, dtype=dtype)
        stiff = HarmonicModel(k=2.0, device=device, dtype=dtype)
        a = weight_updating_step(copy.deepcopy(nvt_state_1sys_3atom), soft, 0.1)
        b = weight_updating_step(copy.deepcopy(nvt_state_1sys_3atom), stiff, 0.1)
        assert b.weight_vector.norm() < a.weight_vector.norm()
