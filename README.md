# Edge partitioning algorithms

This repository accompanies a manuscript currently under submission.
It provides [reference implementations](algorithms.py) of EPF, EPR and EPS.

## Routing

`algorithms.py` contains standalone Python implementations of the three routing rules.
The code uses NumPy and Numba. It was checked with Python 3.13, NumPy 2.3 and Numba 0.68.

```python
from algorithms import epf, epr, eps

u, v = [0, 0, 2], [1, 2, 3]
epf_ids = epf(u, v, p=128)
epr_ids = epr(u, v, x=4)     # 36 partitions
eps_ids = eps(u, v, q=5)     # 30 partitions
```

Each call accepts equal-length sequences of nonnegative integer vertex IDs and
returns one zero-based int32 partition ID per edge. The default seed is 173.
Keep the seed and configuration fixed across batches of a stream.

- EPF uses any positive partition count within the output range, scale 10 and the minimum-offset rule.
- EPR uses a positive integer x and p = x(2x+1). Same-row edges use modular addition.
- EPS uses prime q and p = q(q+1). The endpoint phases select a line for coincident points.
