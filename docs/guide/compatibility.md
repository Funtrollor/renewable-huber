# Upgrading to 1.0

The 1.x compatibility contract covers the documented Python estimator, its
public exceptions, the scikit-learn adapter, and reading the documented
checkpoint formats. Incompatible changes to that interface require a new
major version. Optional features may be added in minor releases. Internal
Python modules, PyO3 extension objects, C symbols, Rust crates, benchmark
schemas, dispatch thresholds and diagnostic text are not application APIs.

The base package requires Python 3.10–3.13 and NumPy. The CPU and CUDA
extensions are optional and each requires the **same** base version. If
you already use both, upgrade them together:

```bash
python -m pip install --upgrade renewable-huber==1.0.0 renewable-huber-native-cpu==1.0.0 renewable-huber-native-cuda==1.0.0
python -m pip check
renewable-huber --version
```

Omit any plugins you do not use. Before installing a native plugin, check
its [platform requirements](installation.md). GPU users need a compatible
driver. `backend="auto"` does not infer the framework from a tensor or
select native CUDA: choose `backend="native_cuda"` explicitly.

## Existing 0.7.x applications

- Pass a single target of shape `(n,)` or `(n, 1)` and, when used, a
  one-dimensional `sample_weight` with a finite positive sum. Do not flatten
  a multi-output target. The same input rules apply to scoring.
- `partial_fit` validates the result before advancing its numerical state.
  If a finite batch overflows, rescale the data consistently and retry from
  a compatible state. `fit` is a reset followed by a first batch; use
  `partial_fit` to continue an existing stream. Check
  `diagnostics_.converged` separately: reaching the iteration limit with a
  finite estimate is not an exception.
- Lightly regularized or tightly converged L1 fits can opt into
  `l1_refine=True` with `penalty="l1"` and `dtype="float64"`. The default
  is off. This option is saved and cannot be combined with float32.
- For native CUDA, `predict` still returns NumPy. `predict_device` returns
  a GPU vector in the input framework. It uploads the fitted coefficients;
  the batch and result stay on-device. See [backends](backends.md).
- Use valid v1/v2 checkpoints as-is. Format v1 uses unit weights. New
  saves use v2 and contain no historical observations. Future-to-past
  compatibility is not promised: keep the original file for rollback.
  [Loading and migration](checkpoints.md) explain how to change backend.

## What can vary

Do not rely on bitwise equality, iteration counts, or a particular automatic
backend selection across machines, releases, thread counts or numerical
libraries. The ordered batches, weights, feature order and preprocessing
are part of the model. Keep them fixed to compare runs. CUDA TF32 is
explicitly opt-in. See the [API contract](../api.md) and
[support matrix](../support-matrix.md) for details.
