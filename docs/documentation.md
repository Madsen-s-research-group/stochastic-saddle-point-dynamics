# torch_SSPD – Documentation

`torch_SSPD` implements **Stochastic Saddle Point Dynamics (SSPD)** on top of
[torch-sim](https://github.com/Radical-AI/torch-sim). It runs an ensemble of
overdamped Langevin replicas, carries a *weight vector* alongside each replica,
and resamples the ensemble according to weights derived from that vector. The
aim is to steer the ensemble towards transition-state (saddle point) regions of
a potential energy surface.

This document describes what the package does and how to use it. It covers the
NVT variant.

- Version: `0.1.0` (`torch_SSPD.__version__`)
- Requires: `torch`, `torch_sim`, `ase`, `numpy`, `scipy`, `h5py`, `matplotlib`;
  `mace-torch` for the MACE calculator and runners.

---

## 1. Concepts

| Term | Meaning |
|---|---|
| **Replica / system** | One copy of the atomistic system. A batch of `N` replicas is a single torch-sim `SimState` with `n_systems = N`. |
| **Weight vector** `Y_b` | One vector of size `3·n_atoms` per replica. It is propagated with the Hessian, `Y ← Y − dt·H(x)·Y`, so its length grows where the potential has negative curvature. |
| **Weights** `w_b` | Normalised, positive replica weights, `w_b ∝ ‖Y_b‖_M^tilt_strength` where `‖·‖_M` is the mass-weighted norm. They sum to 1. |
| **ESS** | Effective sample size, `1 / Σ w_b²`. It ranges from 1 (one replica dominates) to `N` (uniform weights). |
| **Resampling** | When `ESS ≤ threshold · N`, replicas are redrawn in proportion to their weights (stratified resampling). |
| **tilt strength** | Exponent applied to `‖Y_b‖` when forming weights. Larger values steer the ensemble towards the saddle region more aggressively. |

Rigid-body translation and rotation do not change the energy, so they are
projected out of `Y_b` before weights are computed. The vector is rescaled
afterwards so that the projection does not change the weights.

---

## 2. Package layout

```
src/torch_SSPD/
├── NVT_SSPD.py                    SSPDStateNVT – the ensemble state
├── resampling.py                  stratified_resampling
├── integration/
│   ├── SSPD_integrator.py         nvt_sspd_init / nvt_sspd_step (torch-sim integrator pair)
│   └── weight_update.py           weight_updating_step
├── calculators/
│   ├── modified_pair_potential.py PairPotentialModel (generic pair potential)
│   ├── modified_lennard_jones.py  LennardJonesModel
│   └── modified_mace.py           MaceModel
└── runners/
    └── MACE_runners.py            run_SSPD_MACE – complete multi-stage workflow
```

---

## 3. State: `SSPDStateNVT`  (`torch_SSPD.NVT_SSPD`)

Extends torch-sim's `MDState` with the SSPD quantities.

| Attribute | Shape | Description |
|---|---|---|
| `weight_vector` | `[n_systems, 3·n_atoms_per_system]` | The vector `Y_b` per replica. |
| `weights` | `[n_systems]` | Normalised replica weights. |
| `resampling_number` | int | Number of resampling events so far. |
| `iteration_counter` | int | Number of SSPD (non-overdamped-only) steps taken; carried across stages. |
| `tilt_strength` | float | Exponent used in the weights (default `1.0`). |

All replicas must have the same number of atoms and the same masses.

### Methods

- `calc_weights()` – projects translation and rotation out of `weight_vector`,
  rescales it to its pre-projection length, and recomputes `weights`.
- `normalize_weight_vector()` – rescales each `Y_b` to unit mass-weighted norm.
- `ESS()` – returns the effective sample size as a 0-d tensor.
- `build_generators(R, masses=None)` – returns the `(B, 3N, k)` matrix of modes to
  remove. By default `k = 6` (three translations, three rotations).
- `project_out_modes_from_Y(R, Y, masses=None, method="normal", eps=1e-10, renormalise=False)`
  – removes the span of the generators from `Y`. `R` and `Y` have shape `(B, N, 3)`.
  - `method="normal"` uses the normal equations with relative regularisation `eps`.
  - `method="svd"` uses an SVD and drops singular values below `eps·S_max`.
  - `renormalise=True` rescales the result to unit norm.
  - Raises `ValueError` for an unknown `method` or for shapes other than `(B, N, 3)`.
- `_rigid_generators(R, masses=None)` – static; the `(B, N, 3, 6)` rigid-body modes.

---

## 4. Integrator: `nvt_sspd_init` / `nvt_sspd_step`  (`torch_SSPD.integration.SSPD_integrator`)

These two functions are a torch-sim integrator pair for `ts.integrate`.

### `nvt_sspd_init(state, model, *, kT, tilt_strength=1.0)`

- Evaluates `model` for energy and forces.
- Sets momenta to zero. Momenta are not used by the overdamped dynamics.
- If `state` has no `weight_vector`, draws a random one with
  `initialize_weight_vector`. This uses `state.rng`; set `state.rng = seed` for
  reproducibility. Otherwise it keeps the existing `weight_vector` and `weights`.
- Normalises the weight vector and returns an `SSPDStateNVT`.

### `nvt_sspd_step(state, model, *, dt, kT, threshold, overdamped_only=False)`

One step:

1. Evaluate `model` and store energy and forces.
2. Unless `overdamped_only`: `weight_updating_step` – update `Y` with the
   Hessian-vector product, then recompute weights.
3. Overdamped Langevin (Euler–Maruyama) update:
   `x ← x + dt·F/m + sqrt(2·kT·dt/m)·ξ`, with `ξ ~ N(0, 1)` drawn from `state.rng`.
4. Wrap positions into the cell.
5. Unless `overdamped_only`:
   - If `ESS ≤ threshold · n_systems`, resample (stratified), increment
     `resampling_number`, and renormalise `Y`.
   - Increment `iteration_counter`.

Notes:

- `threshold = 0` never resamples, because `ESS ≥ 1`. `threshold > 1` always
  resamples, because `ESS ≤ n_systems`.
- `overdamped_only=True` gives plain overdamped Langevin dynamics. It needs no
  Hessian and leaves `weight_vector` untouched. Use it for equilibration and
  relaxation.
- After a resampling event, `weights` are recomputed at the next weight update.
- `kT` can be a scalar or a per-system tensor.

### `weight_updating_step(state, model, dt)`  (`torch_SSPD.integration.weight_update`)

Sets `model._compute_hvp = True`, evaluates the model, and applies
`Y ← Y − dt·HVP(Y)`. It then calls `state.calc_weights()` and resets
`_compute_hvp` to `False`. The Hessian-vector product is computed inside the model
(section 5), using `state.weight_vector` as the vector.

### `resampling.stratified_resampling(state)`

Returns a `LongTensor` of length `n_systems` holding the index of the replica to
copy into each slot. It uses one uniform draw per stratum from `state.rng`.

---

## 5. Calculators

All calculators are torch-sim `ModelInterface` models that additionally return a
Hessian-vector product when `compute_hvp` is enabled. They support fixed-cell
(NVT) simulations only.

Returned keys:

- `energy` – shape `[n_systems]`.
- `forces` – shape `[n_atoms, 3]`, if `compute_forces` is set.
- `hvp` – shape `state.weight_vector.shape`, if `compute_hvp` is set. It is
  `H(x)·weight_vector` per replica. A state without a `weight_vector` raises
  `AttributeError` when `compute_hvp` is on.

The Hessian-vector product is obtained by double backpropagation
(`torch.autograd.functional.vhp`).

### `PairPotentialModel(pair_fn, *, cutoff, ...)`

A generic batched pair potential. `pair_fn(distances, z_i, z_j) -> pair_energies`
takes and returns 1-D tensors. Options include `device`, `dtype` (default
`float64`), `compute_forces`, `compute_hvp` (default `False`),
`per_atom_energies`, `neighbor_list_fn` (default `torchsim_nl`),
`reduce_to_half_list`, and `retain_graph`. Periodic and
non-periodic systems are supported.

### `LennardJonesModel(sigma=1.0, epsilon=1.0, cutoff=None, ...)`

A Lennard-Jones 12-6 model built on `PairPotentialModel`. The cutoff defaults to
`2.5·sigma`.

Pair helpers: `lennard_jones_pair(dr, zi, zj, sigma, epsilon)` and
`lennard_jones_pair_force(dr, sigma, epsilon)`.

`compute_hvp` defaults to `False`. `weight_updating_step` switches it on for its
own call, so you normally do not set it. If you set it to `True` yourself, every
call needs a state with a `weight_vector`.

### `MaceModel(model, *, device, dtype, ...)`

A MACE wrapper. `model` is a path to a saved model or a loaded `torch.nn.Module`.
Options include `compute_forces`, `compute_hvp` (default `False`), `enable_cueq`,
`atomic_numbers`, `system_idx`, and `weight_idx`. Giving `atomic_numbers` and
`system_idx` at construction avoids rebuilding the batch bookkeeping at every call.
Requires the `mace` package. If it is missing, constructing `MaceModel` raises the
original import error.

**Mass scaling of the HVP.** `MaceModel` returns the HVP divided by the atomic
masses, whereas `PairPotentialModel` (and therefore `LennardJonesModel`) returns
the plain `H·v`. The pair-potential models are intended for equal-mass systems,
where this is the quantity SSPD needs; for unequal masses scale the result by the
masses yourself.

---

## 6. Workflow runner: `run_SSPD_MACE`  (`torch_SSPD.runners.MACE_runners`)

```python
run_SSPD_MACE(
    struct, model_file,
    temp_sspd=2000, temp_anneal=400,
    n_equil=1000, n_sspd=5000, n_anneal=5000, n_relax=5000,
    tilt_strength=1.0, dt=0.01, N=100, resampling_threshold=0.975,
    log_file="SSPD_dynamics.log", n_traj_out=1, seed=42, out_path_dir="traj",
) -> SSPDStateNVT
```

Parameters:

- `struct` – an `ase.Atoms`, or a path readable by `ase.io.read`.
- `model_file` – path to a saved MACE model.
- `dt` – timestep in fs.
- `N` – number of replicas.
- `temp_sspd`, `temp_anneal` – temperatures in K.
- `n_traj_out` – trajectory output interval, in steps.
- `out_path_dir` – directory that receives the `.h5md` output files.

It makes `N` copies of the structure and runs up to four stages in sequence. A
stage with a step count of `0` is skipped. The state is carried from stage to stage.

| Stage | Temperature | Mode | Resampling threshold | Output |
|---|---|---|---|---|
| 1. Equilibration (`n_equil`) | `temp_sspd` | overdamped only | – | none |
| 2. SSPD (`n_sspd`) | `temp_sspd` | SSPD | `resampling_threshold` | none |
| 3. Annealed SSPD (`n_anneal`) | `temp_anneal` | SSPD | `resampling_threshold` | `SSPD_annealed_<i>.h5md` |
| 4. Relaxation (`n_relax`) | `temp_anneal` | overdamped only | – | `SSPD_relaxed_<i>.h5md` |

Per replica `i`, each trajectory file stores the `weights`, `potential_energy`
and `weight_vector` arrays every `n_traj_out` steps, plus the usual torch-sim state.

The function returns the final `SSPDStateNVT`. If every stage count is `0`, it
returns the freshly built torch-sim state, which has no `weight_vector`.

Details:

- It uses `float32`, and CUDA if available. The seed is applied to torch and CUDA.
- The weight vector is created in the first stage that runs, and `tilt_strength`
  is passed on to every stage.
- Avoid collinear structures such as a perfect 2-atom diamond cell. The rotational
  modes are degenerate, and the `"normal"` projection can fail in float32.

---

## 7. Typical usage

### Direct use with `ts.integrate`

```python
import torch, torch_sim as ts
from torch_sim.io import atoms_to_state
import torch_SSPD.integration.SSPD_integrator as sspd
from torch_SSPD.calculators.modified_lennard_jones import LennardJonesModel

state = atoms_to_state(atoms_list, device, dtype)       # N replicas
model = LennardJonesModel(sigma=1.0, epsilon=1.0, cutoff=10.0,
                          device=device, dtype=dtype, compute_hvp=False)

# 1) overdamped equilibration (no Hessian needed)
state = ts.integrate(system=state, model=model,
                     integrator=(sspd.nvt_sspd_init, sspd.nvt_sspd_step),
                     n_steps=1000, temperature=1500, timestep=1e-5,
                     overdamped_only=True, threshold=0.0, autobatcher=False)

# 2) SSPD with resampling (model must compute the HVP; the step enables it itself)
state = ts.integrate(system=state, model=model,
                     integrator=(sspd.nvt_sspd_init, sspd.nvt_sspd_step),
                     n_steps=5000, temperature=1500, timestep=1e-5,
                     threshold=0.975, autobatcher=False,
                     init_kwargs={"tilt_strength": 1.0})
```

### Full MACE workflow

```python
from torch_SSPD.runners.MACE_runners import run_SSPD_MACE

final = run_SSPD_MACE(struct="start.xyz", model_file="mace.model",
                      N=100, temp_sspd=2000, temp_anneal=400,
                      n_equil=1000, n_sspd=5000, n_anneal=5000, n_relax=5000)
```

---

## 8. Output and diagnostics

- The step logs `Current ESS: <value>` and `performing resampling the <k> time` at
  `INFO` level through the `torch_SSPD.integration.SSPD_integrator` logger.
- `state.resampling_number` and `state.iteration_counter` summarise how often the
  ensemble collapsed and how many SSPD steps were done.
- Trajectories are torch-sim `.h5md` files, readable with
  `torch_sim.trajectory.TorchSimTrajectory`.

---

## 9. Limitations and notes

- **Degenerate geometries.** `project_out_modes_from_Y(method="normal")` can
  raise a singular-matrix error in float32 for collinear or near-collinear
  structures (for example a perfect 2-atom diamond cell). The regularisation
  `eps=1e-10` is below float32 precision. Use a non-collinear (e.g. rattled
  supercell) structure, float64, or `method="svd"`. A test records this case as
  an expected failure.
- **Weights after resampling.** `state.weights` returned from a step that
  resampled still holds the pre-resampling values. They are recomputed at the next
  weight update.
- **Tests.** Run with `pytest tests`. Tests that need MACE are marked `mace` and
  skip if MACE or its model is unavailable.
