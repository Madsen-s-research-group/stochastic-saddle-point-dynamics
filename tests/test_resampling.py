import torch

from torch_SSPD.resampling import stratified_resampling


class TestStratifiedResampling:
    def test_output_shape_and_type(self, nvt_state_2sys_3atom):
        indices = stratified_resampling(nvt_state_2sys_3atom)
        assert isinstance(indices, torch.Tensor)
        assert indices.shape == (nvt_state_2sys_3atom.n_systems,)
        assert indices.dtype == torch.long

    def test_output_range(self, nvt_state_2sys_3atom):
        indices = stratified_resampling(nvt_state_2sys_3atom)
        n = nvt_state_2sys_3atom.n_systems
        assert torch.all(indices >= 0)
        assert torch.all(indices < n)

    def test_output_values_range_for_skewed_weights(self, nvt_state_4sys_2atom):
        nvt_state_4sys_2atom.weights = torch.tensor(
            [0.97, 0.01, 0.01, 0.01],
            device=nvt_state_4sys_2atom.device,
            dtype=nvt_state_4sys_2atom.dtype,
        )
        idx = stratified_resampling(nvt_state_4sys_2atom)
        assert torch.all(idx >= 0)
        assert torch.all(idx < 4)

    def test_deterministic_with_seed(self, nvt_state_2sys_3atom):
        nvt_state_2sys_3atom.rng = 42
        result1 = stratified_resampling(nvt_state_2sys_3atom)
        nvt_state_2sys_3atom.rng = 42
        result2 = stratified_resampling(nvt_state_2sys_3atom)
        assert torch.equal(result1, result2)

    def test_single_system(self, nvt_state_1sys_3atom):
        indices = stratified_resampling(nvt_state_1sys_3atom)
        assert indices.shape == (1,)
        assert indices[0] == 0

    def test_skewed_weights(self, nvt_state_4sys_2atom):
        nvt_state_4sys_2atom.weights = torch.tensor(
            [0.97, 0.01, 0.01, 0.01],
            device=nvt_state_4sys_2atom.device, dtype=nvt_state_4sys_2atom.dtype
        )
        n_runs = 200
        counts = torch.zeros(4, dtype=torch.float)
        for _ in range(n_runs):
            nvt_state_4sys_2atom._rng = None
            idx = stratified_resampling(nvt_state_4sys_2atom)
            counts += torch.bincount(idx, minlength=4)

        frac0 = counts[0] / (n_runs * 4)
        assert frac0 > 0.70, f"frac0={frac0}"

    def test_weights_sum_to_one_required(self, nvt_state_2sys_3atom):
        nvt_state_2sys_3atom.weights = torch.tensor(
            [0.5, 0.5], device=nvt_state_2sys_3atom.device, dtype=nvt_state_2sys_3atom.dtype
        )
        indices = stratified_resampling(nvt_state_2sys_3atom)
        assert torch.all(indices >= 0) and torch.all(indices < 2)
