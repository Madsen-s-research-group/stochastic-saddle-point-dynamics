import pytest
import torch

from torch_SSPD.NVT_SSPD import SSPDStateNVT


class TestSSPDStateNVT:
    def test_creation_from_state(self, nvt_state_1sys_3atom):
        state = nvt_state_1sys_3atom
        assert isinstance(state, SSPDStateNVT)
        assert state.weight_vector.shape == (1, 9)
        assert state.weights.shape == (1,)
        assert state.resampling_number == 0

    def test_has_md_attributes(self, nvt_state_1sys_3atom):
        state = nvt_state_1sys_3atom
        assert hasattr(state, "positions")
        assert hasattr(state, "momenta")
        assert hasattr(state, "energy")
        assert hasattr(state, "forces")
        assert hasattr(state, "masses")

    def test_n_systems(self, nvt_state_1sys_3atom, nvt_state_2sys_3atom):
        assert nvt_state_1sys_3atom.n_systems == 1
        assert nvt_state_2sys_3atom.n_systems == 2


class TestCalcWeights:
    def test_weights_sum_to_one(self, nvt_state_1sys_3atom):
        state = nvt_state_1sys_3atom
        state.calc_weights()
        assert torch.isclose(
            torch.sum(state.weights), torch.tensor(1.0, device=state.device, dtype=state.dtype)
        )

    def test_weights_positive(self, nvt_state_2sys_3atom):
        state = nvt_state_2sys_3atom
        state.calc_weights()
        assert torch.all(state.weights > 0)

    def test_larger_weight_vector_norm_gives_larger_weight(self, device, dtype):
        n_systems = 2
        n_atoms = 3
        from torch_sim.state import SimState
        base = SimState(
            positions=torch.randn(6, 3, device=device, dtype=dtype),
            masses=torch.ones(6, device=device, dtype=dtype),
            cell=torch.eye(3, device=device, dtype=dtype).unsqueeze(0).expand(2, -1, -1),
            pbc=torch.zeros(3, dtype=torch.bool, device=device),
            atomic_numbers=torch.full((6,), 6, device=device, dtype=torch.long),
            system_idx=torch.tensor([0, 0, 0, 1, 1, 1], device=device, dtype=torch.long),
        )
        state = SSPDStateNVT.from_state(
            base,
            momenta=torch.zeros_like(base.positions),
            energy=torch.zeros(2, device=device, dtype=dtype),
            forces=torch.zeros_like(base.positions),
            weight_vector=torch.tensor(
                [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                 [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
                device=device, dtype=dtype,
            ),
            weights=torch.ones(2, device=device, dtype=dtype) / 2,
        )
        state.calc_weights()
        assert state.weights[1] > state.weights[0]

    def test_invariant_to_scale(self, nvt_state_1sys_3atom):
        state = nvt_state_1sys_3atom
        wv_base = state.weight_vector.clone()
        state.calc_weights()
        w1 = state.weights.clone()

        state.weight_vector = wv_base * 10.0
        state.calc_weights()
        w2 = state.weights.clone()
        torch.testing.assert_close(w1, w2)


class TestNormalizeWeightVector:
    def test_unit_norm(self, nvt_state_2sys_3atom):
        state = nvt_state_2sys_3atom
        state.weight_vector = torch.randn_like(state.weight_vector)
        state.normalize_weight_vector()
        norms = state.weight_vector.norm(dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms))

    def test_zero_vector_produces_nan(self, nvt_state_1sys_3atom):
        state = nvt_state_1sys_3atom
        state.weight_vector = torch.zeros_like(state.weight_vector)
        state.normalize_weight_vector()
        assert torch.all(torch.isnan(state.weight_vector))

    def test_does_not_change_direction(self, nvt_state_1sys_3atom):
        state = nvt_state_1sys_3atom
        wv = torch.randn_like(state.weight_vector)
        direction = wv / wv.norm(dim=-1, keepdim=True)
        state.weight_vector = wv
        state.normalize_weight_vector()
        torch.testing.assert_close(
            state.weight_vector / state.weight_vector.norm(dim=-1, keepdim=True),
            direction,
        )


class TestESS:
    def test_ess_uniform_weights(self, nvt_state_2sys_3atom):
        state = nvt_state_2sys_3atom
        state.weights = torch.tensor(
            [0.5, 0.5], device=state.device, dtype=state.dtype
        )
        ess = state.ESS()
        torch.testing.assert_close(ess, torch.tensor(2.0, device=state.device, dtype=state.dtype))

    def test_ess_single_system(self, nvt_state_1sys_3atom):
        state = nvt_state_1sys_3atom
        state.weights = torch.tensor([1.0], device=state.device, dtype=state.dtype)
        ess = state.ESS()
        torch.testing.assert_close(ess, torch.tensor(1.0, device=state.device, dtype=state.dtype))

    def test_ess_skewed_weights(self, nvt_state_2sys_3atom):
        state = nvt_state_2sys_3atom
        state.weights = torch.tensor(
            [0.9, 0.1], device=state.device, dtype=state.dtype
        )
        ess = state.ESS()
        expected = 1.0 / (0.9**2 + 0.1**2)
        torch.testing.assert_close(ess, torch.tensor(expected, device=state.device, dtype=state.dtype))

    def test_ess_all_zero_weight(self, nvt_state_2sys_3atom):
        state = nvt_state_2sys_3atom
        state.weights = torch.tensor(
            [0.0, 1.0], device=state.device, dtype=state.dtype
        )
        ess = state.ESS()
        torch.testing.assert_close(ess, torch.tensor(1.0, device=state.device, dtype=state.dtype))

    def test_ess_returns_tensor(self, nvt_state_1sys_3atom):
        state = nvt_state_1sys_3atom
        ess = state.ESS()
        assert isinstance(ess, torch.Tensor)
        assert ess.ndim == 0


def _mass_weighted_overlaps(state, R, Y, masses):
    """Overlap of Y with the (mass-weighted) rigid generators, shape (B, 6)."""
    A = state.build_generators(R=R, masses=masses)
    Yf = (Y * masses.sqrt().view(1, -1, 1)).reshape(R.shape[0], -1, 1)
    return (A.transpose(1, 2) @ Yf).squeeze(-1)


class TestRigidGenerators:
    def test_shape(self, nvt_state_2sys_3atom):
        R = nvt_state_2sys_3atom.positions.reshape(2, 3, 3)
        gens = SSPDStateNVT._rigid_generators(R)
        assert gens.shape == (2, 3, 3, 6)

    def test_translations_are_unit_vectors(self, nvt_state_2sys_3atom):
        R = nvt_state_2sys_3atom.positions.reshape(2, 3, 3)
        gens = SSPDStateNVT._rigid_generators(R)
        for k in range(3):
            expected = torch.zeros_like(R)
            expected[..., k] = 1.0
            torch.testing.assert_close(gens[..., k], expected)

    def test_rotations_perpendicular_to_radius(self, nvt_state_2sys_3atom):
        R = nvt_state_2sys_3atom.positions.reshape(2, 3, 3)
        Rc = R - R.mean(dim=1, keepdim=True)
        gens = SSPDStateNVT._rigid_generators(R)
        for k in range(3, 6):
            dots = (gens[..., k] * Rc).sum(dim=-1)
            assert dots.abs().max() < 1e-12

    def test_mass_weighted_centre_of_mass(self, nvt_state_1sys_3atom):
        R = nvt_state_1sys_3atom.positions.reshape(1, 3, 3)
        masses = torch.tensor([1.0, 2.0, 3.0], dtype=R.dtype)
        com = (masses.view(1, 3, 1) * R).sum(dim=1, keepdim=True) / masses.sum()
        gens = SSPDStateNVT._rigid_generators(R, masses)
        expected = torch.cross(
            torch.tensor([1.0, 0.0, 0.0], dtype=R.dtype).view(1, 1, 3).expand_as(R),
            R - com,
            dim=-1,
        )
        torch.testing.assert_close(gens[..., 3], expected)

    def test_build_generators_shape(self, nvt_state_2sys_3atom):
        R = nvt_state_2sys_3atom.positions.reshape(2, 3, 3)
        masses = torch.ones(3, dtype=R.dtype)
        A = nvt_state_2sys_3atom.build_generators(R, masses)
        assert A.shape == (2, 9, 6)


class TestProjectOutModes:
    def _RY(self, state):
        R = state.positions.reshape(state.n_systems, -1, 3)
        g = torch.Generator().manual_seed(0)
        Y = torch.randn(R.shape, generator=g, dtype=R.dtype)
        return R, Y

    @pytest.mark.parametrize("method", ["normal", "svd"])
    def test_output_orthogonal_to_rigid_modes(self, nvt_state_2sys_3atom, method):
        state = nvt_state_2sys_3atom
        R, Y = self._RY(state)
        masses = torch.ones(3, dtype=R.dtype)
        Yp = state.project_out_modes_from_Y(R, Y, masses, method=method)
        assert Yp.shape == Y.shape
        assert _mass_weighted_overlaps(state, R, Yp, masses).abs().max() < 1e-7

    @pytest.mark.parametrize("method", ["normal", "svd"])
    def test_orthogonal_with_nonuniform_masses(self, nvt_state_1sys_3atom, method):
        state = nvt_state_1sys_3atom
        R, Y = self._RY(state)
        masses = torch.tensor([1.0, 4.0, 9.0], dtype=R.dtype)
        Yp = state.project_out_modes_from_Y(R, Y, masses, method=method)
        assert _mass_weighted_overlaps(state, R, Yp, masses).abs().max() < 1e-7

    def test_methods_agree(self, nvt_state_2sys_3atom):
        state = nvt_state_2sys_3atom
        R, Y = self._RY(state)
        masses = torch.ones(3, dtype=R.dtype)
        a = state.project_out_modes_from_Y(R, Y, masses, method="normal")
        b = state.project_out_modes_from_Y(R, Y, masses, method="svd")
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)

    def test_idempotent(self, nvt_state_1sys_3atom):
        state = nvt_state_1sys_3atom
        R, Y = self._RY(state)
        masses = torch.ones(3, dtype=R.dtype)
        once = state.project_out_modes_from_Y(R, Y, masses)
        twice = state.project_out_modes_from_Y(R, once, masses)
        torch.testing.assert_close(once, twice, atol=1e-6, rtol=1e-6)

    def test_pure_translation_is_removed(self, nvt_state_1sys_3atom):
        state = nvt_state_1sys_3atom
        R = state.positions.reshape(1, 3, 3)
        Y = torch.zeros_like(R)
        Y[..., 0] = 1.0
        Yp = state.project_out_modes_from_Y(R, Y, torch.ones(3, dtype=R.dtype))
        assert Yp.abs().max() < 1e-6

    def test_pure_rotation_is_removed(self, nvt_state_1sys_3atom):
        state = nvt_state_1sys_3atom
        R = state.positions.reshape(1, 3, 3)
        masses = torch.ones(3, dtype=R.dtype)
        rot = SSPDStateNVT._rigid_generators(R, masses)[..., 5]
        Yp = state.project_out_modes_from_Y(R, rot, masses)
        assert Yp.abs().max() < 1e-6

    def test_internal_mode_is_kept(self, nvt_state_1sys_3atom):
        # Breathing mode (atoms moved along their radius) has no rigid component.
        state = nvt_state_1sys_3atom
        R = state.positions.reshape(1, 3, 3)
        masses = torch.ones(3, dtype=R.dtype)
        Rc = R - R.mean(dim=1, keepdim=True)
        Yp = state.project_out_modes_from_Y(R, Rc, masses)
        torch.testing.assert_close(Yp, Rc, atol=1e-6, rtol=1e-6)

    def test_renormalise_gives_unit_norm(self, nvt_state_2sys_3atom):
        state = nvt_state_2sys_3atom
        R, Y = self._RY(state)
        Yp = state.project_out_modes_from_Y(
            R, Y, torch.ones(3, dtype=R.dtype), renormalise=True
        )
        norms = Yp.reshape(2, -1).norm(dim=1)
        torch.testing.assert_close(norms, torch.ones_like(norms))

    def test_without_masses(self, nvt_state_1sys_3atom):
        state = nvt_state_1sys_3atom
        R, Y = self._RY(state)
        Yp = state.project_out_modes_from_Y(R, Y)
        assert Yp.shape == Y.shape
        assert Yp.reshape(-1).norm() < Y.reshape(-1).norm()

    def test_unknown_method_raises(self, nvt_state_1sys_3atom):
        R, Y = self._RY(nvt_state_1sys_3atom)
        with pytest.raises(ValueError, match="method must be"):
            nvt_state_1sys_3atom.project_out_modes_from_Y(R, Y, method="bogus")

    def test_bad_shapes_raise(self, nvt_state_1sys_3atom):
        R = nvt_state_1sys_3atom.positions.reshape(1, 3, 3)
        with pytest.raises(ValueError, match="expected R, Y"):
            nvt_state_1sys_3atom.project_out_modes_from_Y(R, R[:, :2])
        with pytest.raises(ValueError, match="expected R, Y"):
            nvt_state_1sys_3atom.project_out_modes_from_Y(R[0], R[0])


class TestCalcWeightsProjection:
    def test_calc_weights_removes_rigid_modes(self, nvt_state_2sys_3atom):
        state = nvt_state_2sys_3atom
        state.calc_weights()
        R = state.positions.reshape(2, 3, 3)
        W = state.weight_vector.reshape(2, 3, 3)
        assert W.sum(dim=1).abs().max() < 1e-8
        ang = torch.cross(R - R.mean(dim=1, keepdim=True), W, dim=-1).sum(dim=1)
        assert ang.abs().max() < 1e-8

    def test_calc_weights_preserves_vector_norm(self, nvt_state_2sys_3atom):
        state = nvt_state_2sys_3atom
        state.weight_vector = torch.randn_like(state.weight_vector) * 3.0
        before = state.weight_vector.norm(dim=-1)
        state.calc_weights()
        torch.testing.assert_close(state.weight_vector.norm(dim=-1), before)

    def test_weights_scale_with_tilt_strength(self, nvt_state_2sys_3atom):
        state = nvt_state_2sys_3atom
        state.weight_vector = torch.cat(
            [state.weight_vector[:1], 2.0 * state.weight_vector[:1]], dim=0
        )
        state.tilt_strength = 1.0
        state.calc_weights()
        w1 = state.weights.clone()
        state.tilt_strength = 3.0
        state.calc_weights()
        w3 = state.weights.clone()
        # Larger tilt -> stronger preference for the larger-norm system.
        assert w3[1] > w1[1]

    def test_zero_tilt_gives_uniform_weights(self, nvt_state_2sys_3atom):
        state = nvt_state_2sys_3atom
        state.weight_vector = torch.cat(
            [state.weight_vector[:1], 5.0 * state.weight_vector[:1]], dim=0
        )
        state.tilt_strength = 0.0
        state.calc_weights()
        torch.testing.assert_close(
            state.weights, torch.full_like(state.weights, 0.5)
        )


class TestDegenerateGeometry:
    @pytest.mark.xfail(
        raises=torch.linalg.LinAlgError,
        reason="Collinear atoms make the rotation generators degenerate; the 'normal' "
        "method's eps=1e-10 regularisation is below float32 precision, so the solve "
        "can raise (seen on CUDA with a perfect 2-atom Si cell).",
        strict=False,
    )
    def test_collinear_float32_normal_method(self):
        R = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float32)
        Y = torch.randn(1, 2, 3, dtype=torch.float32)
        masses = torch.ones(2, dtype=torch.float32)
        state = SSPDStateNVT.__new__(SSPDStateNVT)
        Yp = state.project_out_modes_from_Y(R, Y, masses, method="normal")
        assert torch.isfinite(Yp).all()

    def test_collinear_float64_is_finite(self):
        R = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float64)
        Y = torch.randn(1, 2, 3, dtype=torch.float64)
        masses = torch.ones(2, dtype=torch.float64)
        state = SSPDStateNVT.__new__(SSPDStateNVT)
        Yp = state.project_out_modes_from_Y(R, Y, masses, method="svd")
        assert torch.isfinite(Yp).all()
