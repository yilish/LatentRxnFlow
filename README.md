# LatentRxnFlow

**[Driving Reaction Trajectories via Latent Flow Matching](https://doi.org/10.1145/3770855.3819042)**<br>
Yili Shen and Xiangliang Zhang · KDD 2026 AI for Sciences Oral · Jeju, Korea

[arXiv](https://arxiv.org/abs/2602.10476) · [KDD slides](https://yilish.github.io/files/latentrxnflow-kdd2026-slides.pdf) · [Results](#uspto-mit-results) · [Weights & data](https://github.com/yilish/LatentRxnFlow/releases/tag/epoch-490) · [Quick start](#quick-start) · [Reproduce Table 3](#reproduce-table-3) · [Training](#training) · [Citation](#citation)

LatentRxnFlow predicts the major product of a chemical reaction and lets you inspect how the prediction changes along the way. It learns a continuous path between reactant and product embeddings from paired examples alone.

![An amine reacts with 1,4-dichlorobutane. Two intermediate decodes show the attached chain before the final ring closes.](docs/ring-closure.png)

*In this example, the model first attaches the chain to the amine, then closes the ring. Only the reactants and final product were labeled. The intermediate structures show the model’s predictions along the path. They do not establish a physical reaction mechanism.*

## How it works

1. **Encode.** A shared graph encoder maps the reactants and the training product into the same latent space.
2. **Learn the motion.** Conditional flow matching trains a velocity field at sampled points between the two embeddings. FiLM layers use reaction conditions to modulate that field.
3. **Predict.** Starting from the reactant embedding, an ODE solver follows the learned field. The decoder combines the original embedding with the predicted change to recover a molecular graph.

![Model architecture showing the shared encoder, condition-modulated velocity field, neural ODE solver and graph decoder.](docs/framework.png)

**Why inspect the path?** In the paper’s trajectory analysis, 17.5% of incorrect final predictions had already reached the correct product at an earlier step. Decoding along the path distinguishes these cases from reactions where the model never finds the product. The paper also examines how direction changes and detours relate to prediction confidence.

| Substitution | Addition–elimination | Coupling |
|:---:|:---:|:---:|
| ![Substitution trajectory](SN1.gif) | ![Addition and elimination trajectory](add_elim.gif) | ![Coupling trajectory](coupling.gif) |

## USPTO-MIT results

Top-k product prediction accuracy (%) from [Table 3](https://arxiv.org/pdf/2602.10476).

| Model | Top-1 | Top-2 | Top-3 | Top-5 | Top-10 |
|:---|---:|---:|---:|---:|---:|
| Direct decoding without flow | 89.6 | 90.9 | 91.8 | 92.5 | 92.8 |
| Flow without FiLM conditioning | 90.1 | 91.0 | 91.7 | 92.1 | 92.5 |
| **LatentRxnFlow** | **90.2** | **91.8** | **92.9** | **94.0** | **94.8** |

## Quick start

Clone the default branch and run the commands below from the repository root. The CPU test runs without a GPU, trained weights or a dataset. To reproduce the paper, you will also need the [checkpoint and preprocessed test data](#required-inputs).

```bash
git clone https://github.com/yilish/LatentRxnFlow.git
cd LatentRxnFlow
```

Create a Python 3.10 environment for the smoke test and stochastic Top-K evaluation. For [training](#training) or [single-prediction evaluation](#single-prediction-evaluation), use the separate Python 3.7 environment below.

```bash
conda create -n latentrxnflow-topk python=3.10 -y
conda activate latentrxnflow-topk
```

Choose **one** PyTorch installation command for your platform.

| Platform | Command |
|:---|:---|
| Linux with CUDA 12.1 (Table 3 rerun) | `python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121` |
| Linux CPU | `python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cpu` |
| macOS on Apple silicon | `python -m pip install torch==2.4.0` |

Install the remaining dependencies and run the [CPU smoke test](smoke_test.py).

```bash
python -m pip install -r requirements-topk.txt
python smoke_test.py
```

Look for `CPU smoke test passed`. The test loads a synthetic two-atom example, runs the flow model with random weights, decodes 100 candidates and checks the ranking. It only verifies the pipeline. It does not measure prediction accuracy.

## Reproduce Table 3

### Required inputs

From the repository root, run the following command to download the [epoch 490 weights and USPTO-MIT test set](https://github.com/yilish/LatentRxnFlow/releases/tag/epoch-490) (about 88 MB).

```bash
python download_assets.py
```

The [downloader](download_assets.py) needs only the Python standard library. It decompresses each split, verifies SHA-256 checksums and installs the files at the paths below. It skips matching files and stops if a local file has an unexpected checksum. Use `python download_assets.py --all` for every split (about 411 MB to download and 4.73 GB installed).

| Direct download | Size | Installed path |
|:---|---:|:---|
| [Epoch 490 weights](https://github.com/yilish/LatentRxnFlow/releases/download/epoch-490/flow_nerf_baseline_epoch_490.pt) | 58.4 MB | `checkpoints/flow_nerf_baseline_epoch_490.pt` |
| [Test · 39,988 reactions](https://github.com/yilish/LatentRxnFlow/releases/download/epoch-490/test_data_rr_only_condition.pickle.gz) | 29.5 MB | `data/test_data_rr_only_condition.pickle` |
| [Validation · 29,983 reactions](https://github.com/yilish/LatentRxnFlow/releases/download/epoch-490/valid_data_rr_only_condition.pickle.gz) | 22.1 MB | `data/valid_data_rr_only_condition.pickle` |
| [Training · 408,792 reactions](https://github.com/yilish/LatentRxnFlow/releases/download/epoch-490/train_data_rr_only_condition.pickle.gz) | 301.3 MB | `data/train_data_rr_only_condition.pickle` |

For manual downloads, verify the files against [SHA256SUMS](https://github.com/yilish/LatentRxnFlow/releases/download/epoch-490/SHA256SUMS) before decompressing the `.gz` files. The checkpoint contains the original model tensors without optimizer state. See the [data guide](data/README.md) for provenance and the [Top-K guide](TOPK.md) for scoring details.

### Stochastic Top-5 evaluation

The full rerun used Linux, PyTorch 2.4.0 with CUDA 12.1, RDKit 2024.03.3 and one RTX 3090. With the [Python 3.10 environment](#quick-start) active and both inputs in place, start with a small run before evaluating the full test set.

```bash
export OMP_NUM_THREADS=1 WANDB_MODE=disabled

# Check the first 400 reactions
python eval_topk.py --max-batches 50 --workers 6 --out experiments/first400
python check_ranked.py experiments/first400

# Evaluate the full test set
python eval_topk.py --chunk 16 --workers 8 --out experiments/top5
python check_ranked.py experiments/top5
```

Use a fresh output directory for each run. Reduce `--chunk` if GPU memory is limited. For Top-10, add `--k 10` and choose a new `--out` path.

The evaluator integrates once per reaction using 20 RK4 steps, then perturbs the fused decoder embedding with Gaussian noise. Each graph decode is greedy. The evaluator scans 100 outputs in order, retaining the first five distinct predictions by canonical SMILES. A prediction counts as correct if it contains every target fragment. Extra fragments are allowed.

| Output | Contents |
|:---|:---|
| `ranked.csv` | Retained candidates, ranks, noise scales, target and predicted SMILES, and hit flags |
| `metrics.json` | Run settings, reaction count and cumulative accuracy at each rank |

For the first 400 reactions, the reference run produced **355 Top-1** and **377 Top-5** hits. The [full rerun](TOPK.md#full-rerun-results) scored **36,058/39,988 Top-1** and **37,582/39,988 Top-5**. Top-1 differed from the original run by one reaction. Both scores match Table 3 to one decimal place.

### Single-prediction evaluation

For one prediction per reaction, use the original [Python 3.7 environment](environment.yml) and the [epoch 490 configuration](configs/reproduce_epoch490_test_9017.yaml) with the [same two inputs](#required-inputs). This path uses 20 Heun steps and writes `eval_results.json` under the run directory in `experiments/`.

```bash
conda env create -f environment.yml
conda activate latentrxnflow-py37
python download_assets.py
python eval_multigpu.py --config configs/reproduce_epoch490_test_9017.yaml
```

Check the log for `[Checkpoint] loaded.` before interpreting the score. The single-prediction evaluator can continue with random weights if the checkpoint is missing.

The expected `ode_delta` accuracy is approximately **90.17%**. For validation, run `python download_assets.py --only valid` and use [configs/reproduce_epoch490_valid.yaml](configs/reproduce_epoch490_valid.yaml).

## Training

Create and activate the [Python 3.7 environment](#single-prediction-evaluation), then download the training and validation splits.

```bash
python download_assets.py --only train valid
```

In [configs/base.yaml](configs/base.yaml), set the following paths under the existing `data` section. Keep the other settings unchanged.

```yaml
data:
  train_pickle_path: data/train_data_rr_only_condition.pickle
  eval_pickle_path: data/valid_data_rr_only_condition.pickle
```

For a single dataset, leave both paths null and set `pickle_path`, `train_ratio` and `eval_ratio` under `data`. The [training script](train_latentrxnflow.py) logs to Weights & Biases, so sign in before starting.

```bash
wandb login
python train_latentrxnflow.py --config configs/base.yaml
```

The default run saves its config, log and final checkpoint under `experiments/<timestamp>_latentrxnflow/`. Set `train.save_last_ckpt: true` to save each epoch. To continue training, append `--resume PATH_TO_CHECKPOINT`.

The base config starts a new experiment with a ControlNet head. To evaluate the published epoch 490 weights, use the reproduction configs above, which select `film_residual_add` and fingerprint conditioning.

## Citation

```bibtex
@inproceedings{shen2026latentrxnflow,
  author    = {Shen, Yili and Zhang, Xiangliang},
  title     = {Driving Reaction Trajectories via Latent Flow Matching},
  booktitle = {Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2},
  series    = {KDD '26},
  year      = {2026},
  pages     = {11960--11971},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3770855.3819042}
}
```
