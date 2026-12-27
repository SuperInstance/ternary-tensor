# Changelog

## 0.2.1

Hardening release: version 0.2.0->0.2.1; README install snippet version synced; README related-crates cross-links.

## 0.2.0

`cp_decompose` now returns an exact decomposition or `None`; before, every component was the same and did not rebuild the tensor.

- Breaking: `cp_decompose` returns `Option<CPDecomposition>`.
- `contract` panics on an axis that does not exist (it was ignored).
- `SparseTernaryTensor::set` panics on an index outside the shape.
- Shapes whose size overflows `usize` are refused.
- README says plainly that addition clamps.
