# torch_SSPD

Stochastic Saddle Point Dynamics (SSPD) built on
[torch-sim](https://github.com/Radical-AI/torch-sim): an ensemble of overdamped
Langevin replicas that carry a Hessian-propagated weight vector and are
resampled according to weights derived from it, steering the ensemble towards
transition-state regions of a potential energy surface (NVT, fixed cell).

## Install

Requires Python >= 3.12 (torch-sim-atomistic >= 0.4 does not support 3.11).

Install `torch` for your platform/CUDA version first.

```bash
pip install -e ".[mace]"
```

In case of CUDA 12, use the `cu12` extra:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -e ".[mace,cu12]"
```


## Quick start

```python
from torch_SSPD.runners.MACE_runners import run_SSPD_MACE

final = run_SSPD_MACE(struct="start.xyz", model_file="mace.model", N=100)
```

A Lennard-Jones cluster example is in `examples/LJ7/`.

## Tests

```bash
pytest tests          # MACE tests (marked `mace`) skip if MACE is unavailable
```

## Documentation

See [`docs/documentation.md`](docs/documentation.md).

## License

This code is licensed under the MIT License; see [`LICENSE`](LICENSE).
