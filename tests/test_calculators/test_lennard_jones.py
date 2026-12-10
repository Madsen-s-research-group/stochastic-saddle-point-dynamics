import torch

from torch_SSPD.calculators.modified_lennard_jones import (
    lennard_jones_pair,
    lennard_jones_pair_force,
    LennardJonesModel,
)
from torch_sim.state import SimState


def _make_pbc_state(
    cell_rv: torch.Tensor,
    positions: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    pbc: torch.Tensor | bool = True,
) -> SimState:
    """Build a 1-system SimState from a row-vector cell (rows = lattice vectors)."""
    n_atoms = positions.shape[0]
    if isinstance(pbc, bool):
        pbc_t = torch.tensor([pbc, pbc, pbc], dtype=torch.bool, device=device)
    else:
        pbc_t = pbc.to(device=device)
    return SimState(
        positions=positions.to(device=device, dtype=dtype),
        masses=torch.ones(n_atoms, device=device, dtype=dtype),
        cell=cell_rv.mT.to(device=device, dtype=dtype).unsqueeze(0),
        pbc=pbc_t,
        atomic_numbers=torch.full((n_atoms,), 6, device=device, dtype=torch.long),
        system_idx=torch.zeros(n_atoms, device=device, dtype=torch.long),
    )


class TestLennardJonesPair:
    def test_repulsive_at_short_range(self, device, dtype):
        dr = torch.tensor([0.5], device=device, dtype=dtype)
        zi = torch.tensor([6], device=device, dtype=torch.long)
        zj = torch.tensor([6], device=device, dtype=torch.long)
        energy = lennard_jones_pair(dr, zi, zj, sigma=1.0, epsilon=1.0)
        assert energy[0] > 0

    def test_attractive_at_intermediate_range(self, device, dtype):
        dr = torch.tensor([1.2], device=device, dtype=dtype)
        zi = torch.tensor([6], device=device, dtype=torch.long)
        zj = torch.tensor([6], device=device, dtype=torch.long)
        energy = lennard_jones_pair(dr, zi, zj, sigma=1.0, epsilon=1.0)
        assert energy[0] < 0

    def test_zero_energy_at_cutoff(self, device, dtype):
        dr = torch.tensor([3.0], device=device, dtype=dtype)
        zi = torch.tensor([6], device=device, dtype=torch.long)
        zj = torch.tensor([6], device=device, dtype=torch.long)
        energy = lennard_jones_pair(dr, zi, zj, sigma=1.0, epsilon=1.0)
        assert energy[0] < 0.01

    def test_zero_distance_handling(self, device, dtype):
        dr = torch.tensor([0.0], device=device, dtype=dtype)
        zi = torch.tensor([6], device=device, dtype=torch.long)
        zj = torch.tensor([6], device=device, dtype=torch.long)
        energy = lennard_jones_pair(dr, zi, zj, sigma=1.0, epsilon=1.0)
        assert energy[0] == 0.0

    def test_batched_distances(self, device, dtype):
        dr = torch.tensor([0.8, 1.0, 1.2, 2.0], device=device, dtype=dtype)
        zi = torch.full((4,), 6, device=device, dtype=torch.long)
        zj = torch.full((4,), 6, device=device, dtype=torch.long)
        energies = lennard_jones_pair(dr, zi, zj, sigma=1.0, epsilon=1.0)
        assert energies.shape == (4,)

    def test_custom_sigma_epsilon(self, device, dtype):
        dr = torch.tensor([2.0], device=device, dtype=dtype)
        zi = torch.tensor([6], device=device, dtype=torch.long)
        zj = torch.tensor([6], device=device, dtype=torch.long)
        energy_default = lennard_jones_pair(dr, zi, zj, sigma=1.0, epsilon=1.0)
        energy_scaled = lennard_jones_pair(dr, zi, zj, sigma=2.0, epsilon=2.0)
        assert not torch.equal(energy_default, energy_scaled)


class TestLennardJonesPairForce:
    def test_positive_at_short_range(self, device, dtype):
        dr = torch.tensor([0.5], device=device, dtype=dtype)
        force = lennard_jones_pair_force(dr, sigma=1.0, epsilon=1.0)
        assert force[0] > 0

    def test_negative_at_long_range(self, device, dtype):
        dr = torch.tensor([1.2], device=device, dtype=dtype)
        force = lennard_jones_pair_force(dr, sigma=1.0, epsilon=1.0)
        assert force[0] < 0

    def test_zero_at_equilibrium(self, device, dtype):
        r_eq = 2.0 ** (1.0 / 6.0)
        dr = torch.tensor([r_eq], device=device, dtype=dtype)
        force = lennard_jones_pair_force(dr, sigma=1.0, epsilon=1.0)
        assert torch.isclose(force[0], torch.tensor(0.0, device=device, dtype=dtype), atol=1e-6)

    def test_zero_distance_handling(self, device, dtype):
        dr = torch.tensor([0.0], device=device, dtype=dtype)
        force = lennard_jones_pair_force(dr, sigma=1.0, epsilon=1.0)
        assert force[0] == 0.0


class TestLennardJonesModel:
    def test_creation(self, device, dtype):
        model = LennardJonesModel(
            sigma=1.0, epsilon=1.0, cutoff=2.5,
            device=device, dtype=dtype,
        )
        assert model.sigma == 1.0
        assert model.epsilon == 1.0

    def test_forward_returns_energy(self, device, dtype):
        model = LennardJonesModel(
            sigma=1.0, epsilon=1.0, cutoff=2.5,
            device=device, dtype=dtype, compute_forces=False,
        )
        state = SimState(
            positions=torch.tensor(
                [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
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
        assert results["energy"].shape == (1,)

    def test_forward_with_forces(self, device, dtype):
        model = LennardJonesModel(
            sigma=1.0, epsilon=1.0, cutoff=2.5,
            device=device, dtype=dtype, compute_forces=True, compute_hvp=False,
        )
        state = SimState(
            positions=torch.tensor(
                [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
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

    def test_forward_with_hvp(self, device, dtype):
        model = LennardJonesModel(
            sigma=1.0, epsilon=1.0, cutoff=2.5,
            device=device, dtype=dtype, compute_forces=True, compute_hvp=True,
        )
        from torch_SSPD.NVT_SSPD import SSPDStateNVT
        state = SimState(
            positions=torch.tensor(
                [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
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
        model = LennardJonesModel(
            sigma=1.0, epsilon=1.0, cutoff=2.5,
            device=device, dtype=dtype, compute_forces=False,
        )
        state = SimState(
            positions=torch.tensor(
                [
                    [0.0, 0.0, 0.0], [2.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0], [3.0, 0.0, 0.0],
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


def _cluster_state(device, dtype, n_systems=1):
    """Small non-degenerate LJ cluster(s), non-periodic."""
    base = torch.tensor(
        [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.5, 1.0, 0.1], [0.4, 0.3, 1.2]],
        dtype=dtype,
        device=device,
    )
    positions = torch.cat([base + 0.05 * i * torch.ones(3, dtype=dtype, device=device)
                           for i in range(n_systems)])
    n = positions.shape[0]
    return SimState(
        positions=positions,
        masses=torch.ones(n, device=device, dtype=dtype),
        cell=torch.eye(3, device=device, dtype=dtype).unsqueeze(0).repeat(n_systems, 1, 1) * 50.0,
        pbc=torch.zeros(3, dtype=torch.bool, device=device),
        atomic_numbers=torch.full((n,), 6, device=device, dtype=torch.long),
        system_idx=torch.arange(n_systems, device=device).repeat_interleave(4),
    )


def _lj(device, dtype, **kw):
    # LennardJonesModel defaults to compute_hvp=True, which needs state.weight_vector.
    kw.setdefault("compute_hvp", False)
    return LennardJonesModel(
        sigma=1.0, epsilon=1.0, cutoff=10.0, device=device, dtype=dtype, **kw
    )


class TestLennardJonesPhysics:
    """Consistency of energy / forces / HVP, the three quantities SSPD uses."""

    def test_energy_matches_analytic_dimer(self, device, dtype):
        r = 1.3
        state = SimState(
            positions=torch.tensor([[0.0, 0.0, 0.0], [r, 0.0, 0.0]], dtype=dtype),
            masses=torch.ones(2, dtype=dtype),
            cell=torch.eye(3, dtype=dtype).unsqueeze(0) * 50.0,
            pbc=torch.zeros(3, dtype=torch.bool),
            atomic_numbers=torch.full((2,), 6, dtype=torch.long),
            system_idx=torch.zeros(2, dtype=torch.long),
        )
        e = _lj(device, dtype)(state)["energy"]
        expected = 4.0 * (r**-12 - r**-6)
        torch.testing.assert_close(e, torch.tensor([expected], dtype=dtype))

    def test_forces_equal_negative_energy_gradient(self, device, dtype):
        model = _lj(device, dtype)
        state = _cluster_state(device, dtype)
        forces = model(state)["forces"]
        h = 1e-6
        fd = torch.zeros_like(forces)
        for i in range(forces.shape[0]):
            for k in range(3):
                plus, minus = state.clone(), state.clone()
                plus.positions[i, k] += h
                minus.positions[i, k] -= h
                fd[i, k] = -(model(plus)["energy"] - model(minus)["energy"]).item() / (2 * h)
        torch.testing.assert_close(forces, fd, atol=1e-6, rtol=1e-6)

    def test_forces_sum_to_zero(self, device, dtype):
        forces = _lj(device, dtype)(_cluster_state(device, dtype))["forces"]
        assert forces.sum(dim=0).abs().max() < 1e-10

    def test_translation_invariance(self, device, dtype):
        model = _lj(device, dtype)
        a = _cluster_state(device, dtype)
        b = a.clone()
        b.positions = b.positions + torch.tensor([3.0, -2.0, 1.0], dtype=dtype)
        torch.testing.assert_close(model(a)["energy"], model(b)["energy"])

    def test_hvp_matches_finite_difference_of_forces(self, device, dtype):
        model = _lj(device, dtype, compute_hvp=True)
        state = _cluster_state(device, dtype)
        g = torch.Generator().manual_seed(1)
        v = torch.randn(1, 12, generator=g, dtype=dtype)
        state.weight_vector = v
        hvp = model(state)["hvp"]
        h = 1e-6
        plus, minus = state.clone(), state.clone()
        plus.positions = plus.positions + h * v.reshape(-1, 3)
        minus.positions = minus.positions - h * v.reshape(-1, 3)
        model_f = _lj(device, dtype)
        # H v = -d F / d eps along v
        fd = -(model_f(plus)["forces"] - model_f(minus)["forces"]) / (2 * h)
        torch.testing.assert_close(hvp, fd.reshape(1, 12), atol=1e-5, rtol=1e-5)

    def test_hvp_is_linear_in_vector(self, device, dtype):
        model = _lj(device, dtype, compute_hvp=True)
        state = _cluster_state(device, dtype)
        g = torch.Generator().manual_seed(2)
        v = torch.randn(1, 12, generator=g, dtype=dtype)
        state.weight_vector = v
        h1 = model(state)["hvp"]
        state.weight_vector = 3.0 * v
        h3 = model(state)["hvp"]
        torch.testing.assert_close(h3, 3.0 * h1)

    def test_hvp_annihilates_translations(self, device, dtype):
        model = _lj(device, dtype, compute_hvp=True)
        state = _cluster_state(device, dtype)
        t = torch.zeros(1, 12, dtype=dtype)
        t[0, 0::3] = 1.0
        state.weight_vector = t
        assert model(state)["hvp"].abs().max() < 1e-9

    def test_hvp_batched_systems_independent(self, device, dtype):
        model = _lj(device, dtype, compute_hvp=True)
        two = _cluster_state(device, dtype, n_systems=2)
        g = torch.Generator().manual_seed(3)
        v = torch.randn(2, 12, generator=g, dtype=dtype)
        two.weight_vector = v
        batched = model(two)["hvp"]
        for i in range(2):
            single = _cluster_state(device, dtype, n_systems=2)
            single = single[i]
            single.weight_vector = v[i : i + 1]
            torch.testing.assert_close(model(single)["hvp"], batched[i : i + 1])

    def test_pbc_minimum_image(self, device, dtype):
        # Two atoms near opposite cell faces interact through the boundary.
        L = 5.0
        state = SimState(
            positions=torch.tensor([[0.2, 0.0, 0.0], [L - 0.9, 0.0, 0.0]], dtype=dtype),
            masses=torch.ones(2, dtype=dtype),
            cell=torch.eye(3, dtype=dtype).unsqueeze(0) * L,
            pbc=torch.ones(3, dtype=torch.bool),
            atomic_numbers=torch.full((2,), 6, dtype=torch.long),
            system_idx=torch.zeros(2, dtype=torch.long),
        )
        model = LennardJonesModel(
            sigma=1.0, epsilon=1.0, cutoff=2.5, device=device, dtype=dtype,
            compute_hvp=False,
        )
        r = 1.1  # distance through the periodic boundary
        expected = 4.0 * (r**-12 - r**-6)
        torch.testing.assert_close(
            model(state)["energy"], torch.tensor([expected], dtype=dtype)
        )


class TestLennardJonesInterface:
    def test_hvp_off_by_default(self, device, dtype):
        model = LennardJonesModel(sigma=1.0, epsilon=1.0, cutoff=10.0, device=device, dtype=dtype)
        results = model(_cluster_state(device, dtype))  # no weight_vector on the state
        assert set(results) == {"energy", "forces"}
