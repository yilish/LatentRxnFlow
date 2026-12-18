# Data

This directory contains the dataset loader used by `train_latentrxnflow.py`
and `eval_multigpu.py`.

Large preprocessed datasets are intentionally not tracked. Place local pickle
files under this directory or pass absolute paths in the config. Each pickle
should contain a list of reaction dictionaries compatible with
`USPTOReact2MainProduct` in `uspto_main_product.py`.

The graph encoder uses `element` (atomic numbers) and these fields for each side
of the reaction, with `src_` for reactants and `tgt_` for products.

| Field suffix | Per-example shape | Meaning |
|---|---|---|
| `bond` | `[L, 6]` | Neighbor indices for each atom. Repeat indices for bond order and fill unused slots with the atom’s own index. |
| `aroma` | `[L]` | Aromaticity flags |
| `charge` | `[L]` | Formal charges |
| `mask` | `[L]` | True for masked positions |
| `segment` | `[L]` | Segment IDs |

Use the same atom indexing on both sides. The epoch 490 configuration uses
`condition_fp` (one 512-bit fingerprint per condition molecule) and
`condition_num` (the number of condition molecules). The loader also handles
`reactant_tokens` and `product_tokens` when present.

See [the smoke test](../smoke_test.py) for a minimal synthetic example and
[the Top-K guide](../TOPK.md) for the benchmark file checksums.
