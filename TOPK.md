# Stochastic Top-K decoding for LatentRxnFlow

Run [eval_topk.py](eval_topk.py) from the repository root to reproduce the stochastic search in Table 3 on USPTO-MIT. It loads the epoch 490 checkpoint and test pickle and generates candidates from scratch.

## Inputs and environment

From the repository root, download the [release assets](https://github.com/yilish/LatentRxnFlow/releases/tag/epoch-490) with the standard-library helper.

```bash
python download_assets.py
```

The helper verifies the following SHA-256 hashes of the installed files after decompression.

```text
63f34a6d8786850a7f9bb9c63e38a44524678945d899c06a4a8af2cdb6e4ba08  checkpoints/flow_nerf_baseline_epoch_490.pt
74d31e4d8682b8dbce885f6643b51e7b36f9aa37e607487cd13587f97560639e  data/test_data_rr_only_condition.pickle
```

The released checkpoint contains only `model_state`. All 366 tensors match the original training checkpoint (SHA-256 `35b0ecf2de3bd6ddf009d62918f12d3de86580c2f2dbbf689ec6d1e6f81fab91`). The downloader accepts either checkpoint. Pass `--checkpoint` and `--pickle` to the evaluator to use custom paths.

The rerun used Linux, Python 3.10.18, PyTorch 2.4.0+cu121, RDKit 2024.03.3 and one RTX 3090. For a new Python 3.10 environment, the following commands install the main dependencies of that setup. The repository's original Python 3.7 environment differs from the one used here.

```bash
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-topk.txt
```

## Generate and inspect

Run from the repository root. Give each run a new output directory.

```bash
export OMP_NUM_THREADS=1 WANDB_MODE=disabled
# First 400 test reactions, one decoder call per temperature, with all predictions saved
python eval_topk.py --max-batches 50 --save-raw --workers 6 --out reference400
python score_top5.py reference400/raw.csv
# All 39,988 test reactions, grouped decoder calls
python eval_topk.py --out full --chunk 16 --workers 8
python check_ranked.py full
```

* `full/ranked.csv` contains one record per retained rank. `sample_id` and `temperature_idx` start at zero. `rank` starts at one. `sigma` is the actual noise multiplier. `pred_smiles` preserves all decoded fragments. `correct` tests whether all reference fragments occur in this one prediction.
* `full/metrics.json` records counts and cumulative accuracies through K. `check_ranked.py` recomputes hits from SMILES and verifies order and counts. It does not repeat candidate generation.
* `--save-raw` adds `raw.csv` with all 100 entries per reaction, including duplicates. Only this raw file is suitable for `score_top5.py`, which uses the stored correctness flags. `verify_top5.py` independently checks the flags against the SMILES and repeats deduplication. Use `python verify_top5.py reference400/raw.csv`.
* Set `--k 10` to retain the first ten distinct entries. The default is five. This does not change the sampling budget. For sequential decoding use `--chunk 1`, the default. If memory is limited, reduce `--chunk` first.

## What is reproduced

The [epoch 490 config](configs/reproduce_epoch490_test_9017.yaml) supplies the model architecture and input paths. The script explicitly uses batch size 8, seed 42, `ode_delta`, fused decoder inputs and 20 RK4 steps. The RK4 setting overrides the single-prediction evaluator’s Heun setting. The evaluation uses the existing test loader in dataset order. The legacy code still encodes the target and computes a training-flow delta to preserve random-number consumption. In eval mode the ODE branch uses the source embedding and condition vector and ignores both target-derived deltas. The target is used to score predictions.

1. Compute the fused decoder input once. Decode that clean embedding. Draw independent standard Gaussian tensors and add them to the fused embedding with multipliers T = 3i/99 for i = 0 through 99. Graph decoding itself is greedy. The temperature argument has no separate effect with the legacy VAE and temperature flags disabled.
2. Preserve the historical indexing. There are 101 outputs including the clean one. Only the first 100 are scored, so the zero-noise case occurs twice and the last T = 3 output is discarded. Its random draw is retained to keep the next batch aligned.
3. Convert each graph with the public `result2mol`. Canonicalize the entire dot-separated SMILES with RDKit after clearing atom maps. Keep first occurrences in scan order. Empty or unparseable strings occupy individual slots. Stop retaining entries at K without padding missing ranks. No frequency or likelihood sorting is applied.
4. Count a hit when every target fragment is present in a single retained prediction. Additional fragments are allowed. The archived experiment scored 36,059/39,988 Top-1 and 37,582/39,988 Top-5. Different runtime versions can change individual predictions and canonicalization.

The sequential and grouped runs produced identical ranked rows on the first 400 reactions in the tested environment. The sequential run yielded 355 Top-1 and 377 Top-5 hits. These are subset checks only.

## Full rerun results

The grouped run generated candidates for all 39,988 reactions in 547.5 seconds. Top-1 through Top-5 hit counts were 36,058, 36,726, 37,161, 37,405 and 37,582. There were 134 reactions with fewer than five entries after deduplication. Recomputing the scores from the ranked SMILES confirmed all five counts.

Top-5 was 93.983195%. Every reaction's Top-5 hit status agreed with the archived CSV rescored using RDKit 2023.09.5. Top-1 was 90.172052%, one hit below the archive. Sample 21780 moved from rank one to rank two. Its clean prediction was the same under both chunk settings in a separate test. The exact reason for the difference is unresolved. The reported one-decimal accuracies are 90.2% and 94.0%. Individual SMILES can vary even when hit status agrees.
