import pytest
import torch
from ase.build import bulk


@pytest.fixture(scope="session")
def mace_model_path(tmp_path_factory):
    pytest.importorskip("mace.calculators")
    from mace.calculators import mace_mp

    calc = mace_mp(model="small", device="cpu")
    model = calc.models[0]
    path = tmp_path_factory.mktemp("mace_models") / "small.pt"
    torch.save(model, path)
    return str(path)


@pytest.mark.mace
class TestRunSSPDMACE:
    """run_SSPD_MACE: equilibration -> SSPD -> annealed SSPD -> relaxation (NVT)."""

    def _run(self, mace_model_path, tmp_path, **kwargs):
        from torch_SSPD.runners.MACE_runners import run_SSPD_MACE

        # Rattled supercell: a perfect 2-atom cell is collinear, which makes the
        # rotational modes degenerate (see test_NVT_SSPD.TestDegenerateGeometry).
        si = bulk("Si", crystalstructure="diamond", a=5.43, cubic=True)
        si.rattle(0.05, seed=1)
        traj_dir = tmp_path / "traj"
        traj_dir.mkdir(parents=True, exist_ok=True)
        defaults = dict(
            struct=si,
            model_file=mace_model_path,
            temp_sspd=1000,
            temp_anneal=300,
            n_equil=2,
            n_sspd=2,
            n_anneal=2,
            n_relax=2,
            dt=0.01,
            N=2,
            resampling_threshold=0.99,
            log_file=str(tmp_path / "test.log"),
            n_traj_out=1,
            seed=42,
            out_path_dir=str(traj_dir),
        )
        defaults.update(kwargs)
        return run_SSPD_MACE(**defaults)

    def test_full_pipeline_returns_sspd_state(self, mace_model_path, tmp_path):
        from torch_SSPD.NVT_SSPD import SSPDStateNVT

        result = self._run(mace_model_path, tmp_path)
        assert isinstance(result, SSPDStateNVT)
        assert result.n_systems == 2
        assert result.energy.shape == (2,)
        assert result.weights.shape == (2,)
        assert torch.isclose(result.weights.sum(), torch.tensor(1.0, dtype=result.dtype))

    def test_no_equilibration(self, mace_model_path, tmp_path):
        result = self._run(mace_model_path, tmp_path, n_equil=0)
        assert result.energy.shape == (2,)

    @pytest.mark.parametrize("skipped", ["n_sspd", "n_anneal", "n_relax"])
    def test_skipping_a_stage(self, mace_model_path, tmp_path, skipped):
        result = self._run(mace_model_path, tmp_path, **{skipped: 0})
        assert result.energy.shape == (2,)

    def test_all_stages_skipped_returns_input_state(self, mace_model_path, tmp_path):
        result = self._run(
            mace_model_path, tmp_path, n_equil=0, n_sspd=0, n_anneal=0, n_relax=0
        )
        assert result.n_systems == 2
        assert not hasattr(result, "weight_vector")

    def test_stage_step_counts_are_used(self, mace_model_path, tmp_path):
        # iteration_counter counts non-overdamped steps and carries over between
        # stages; equilibration and relaxation are overdamped-only and don't count.
        result = self._run(mace_model_path, tmp_path, n_sspd=1, n_anneal=3)
        assert result.iteration_counter == 1 + 3

    def test_trajectories_written_for_anneal_and_relax(self, mace_model_path, tmp_path):
        from torch_sim.trajectory import TorchSimTrajectory

        self._run(mace_model_path, tmp_path, n_anneal=2, n_relax=2, n_traj_out=1)
        traj_dir = tmp_path / "traj"
        for stage in ("annealed", "relaxed"):
            for i in range(2):
                path = traj_dir / f"SSPD_{stage}_{i}.h5md"
                assert path.exists(), path
                with TorchSimTrajectory(path) as traj:
                    for name in ("weights", "potential_energy", "weight_vector"):
                        assert traj.get_array(name).shape[0] > 0, (path, name)

    def test_struct_from_file(self, mace_model_path, tmp_path):
        import ase.io

        si = bulk("Si", crystalstructure="diamond", a=5.43, cubic=True)
        si.rattle(0.05, seed=1)
        cif_path = tmp_path / "struct.cif"
        ase.io.write(str(cif_path), si)
        result = self._run(mace_model_path, tmp_path, struct=str(cif_path))
        assert result.energy.shape == (2,)

    def test_seed_reproducible(self, mace_model_path, tmp_path):
        a_dir, b_dir = tmp_path / "a", tmp_path / "b"
        a_dir.mkdir()
        b_dir.mkdir()
        a = self._run(mace_model_path, a_dir, n_relax=0, n_anneal=0)
        b = self._run(mace_model_path, b_dir, n_relax=0, n_anneal=0)
        torch.testing.assert_close(a.energy, b.energy)

    def test_tilt_strength_stored_on_state(self, mace_model_path, tmp_path):
        result = self._run(mace_model_path, tmp_path, tilt_strength=2.0)
        assert result.tilt_strength == 2.0
