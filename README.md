# torch_SSPD

Stochastic Saddle Point Dynamics (SSPD) built on
[torch-sim](https://github.com/Radical-AI/torch-sim): an ensemble of overdamped
Langevin replicas that carry a Hessian-propagated weight vector and are
resampled according to weights derived from it, steering the ensemble towards
transition-state regions of a potential energy surface (NVT, fixed cell).

## Install

```bash
pip install -e .            # ase, numpy, scipy, h5py, matplotlib
pip install torch torch-sim # plus mace-torch for the MACE calculator/runners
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
