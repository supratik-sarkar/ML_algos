# Contributing

Bug reports, questions and small fixes are welcome.

```bash
make demo
make test
make lint
```

A new method needs four things:

1. One readable file in `src/classical_ml/`, with NumPy and SciPy only.
2. One page of mathematics in `docs/`, in the same symbols as the code.
3. A test against a standard library, with the tolerance written in the test. Do not loosen a tolerance to make a test pass.
4. One result on a public data set in `bench.py`, next to that library and next to a simpler rule. Keep the result when the method loses.
