# Data

This directory contains the dataset loader used by `train_latentrxnflow.py`
and `eval_multigpu.py`.

## Download USPTO-MIT

Run these commands from the repository root. Choose the first command for
evaluation or the second for training.

```bash
# Epoch 490 checkpoint and test split
python download_assets.py

# Training and validation splits
python download_assets.py --only train valid
```

The [GitHub release](https://github.com/yilish/LatentRxnFlow/releases/tag/epoch-490)
also provides separate gzip downloads and checksums. The script installs the
decompressed pickles here and places the weights in `checkpoints/`.

The reaction records originate from [Daniel Lowe’s USPTO dataset](https://doi.org/10.6084/m9.figshare.5104873.v1).
The source train, validation and test files match the [USPTO split by Jin et al.](https://github.com/wengong-jin/nips17-rexgen/tree/fb7dea369b0721b88cd0133a7d66348d244f65d3/USPTO).
The release includes the [upstream license notice](https://github.com/yilish/LatentRxnFlow/releases/download/epoch-490/USPTO-MIT-LICENSE.txt).
The processed splits contain 408,792 training, 29,983 validation and 39,988 test reactions.

## Data format

For your own data, point the config to trusted local pickle files. Each
pickle should contain a list of reaction dictionaries compatible with
[`USPTOReact2MainProduct`](uspto_main_product.py).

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
