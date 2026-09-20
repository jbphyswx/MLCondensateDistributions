# MLCondensateDistributions Python Package

PyTorch training for a pointwise condensate closure.

## Environment

- /net/sampo/data1/jbenjami/Code/miniconda3/envs/MLCondensate

```bash
conda run -p /net/sampo/data1/jbenjami/Code/miniconda3/envs/MLCondensate pytest
```

## Package layout

- `MLCondensateDistributions/objective.py` — the likelihoods: an exact binomial for a fraction, and a
  Gaussian whose observation variance is read off the observation for a spread or a correlation
- `MLCondensateDistributions/architectures.py` — `CondensateMLP`, whose every output is bounded by the
  range its target's kind allows
- `MLCondensateDistributions/training.py` — `fit`, `evaluate`, and `split_by_case`
- `tests/`

## Usage

```python
from MLCondensateDistributions import fit, evaluate

result = fit(X, Y, valid, kinds, counts, hidden=(32, 32), epochs=150, batchsize=2048)
scores = evaluate(result["model"], result["plan"], X_test, Y_test, valid_test, counts_test)
```

`X` is `features x rows` and `Y` is `targets x rows`. `kinds` gives each target's likelihood, one of
`fraction`, `spread` or `correlation`. `valid[i, j]` is false where row `j` says nothing about target
`i`, and that entry is skipped rather than imputed. `counts[j]` is row `j`'s sample count, which is
what fixes how much its truth is worth.
