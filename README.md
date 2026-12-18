# LatentRxnFlow

**[Driving Reaction Trajectories via Latent Flow Matching](https://doi.org/10.1145/3770855.3819042)**<br>
Yili Shen and Xiangliang Zhang · KDD 2026 AI for Sciences Oral · Jeju, Korea

[arXiv](https://arxiv.org/abs/2602.10476) · [KDD slides](https://yilish.github.io/files/latentrxnflow-kdd2026-slides.pdf) · [Results](#uspto-mit-results) · [Reproduce Table 3](#reproduce-table-3) · [Training](#training) · [Citation](#citation)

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

## Reproduce Table 3

The data loader, YAML configs and stochastic evaluator are on the [reproducibility branch](https://github.com/yilish/LatentRxnFlow/tree/codex/reproducibility-files). The commands below pin the revision used for the full Top-5 rerun. Keep this page open as you work, since that revision has an earlier README.

```bash
git clone https://github.com/yilish/LatentRxnFlow.git
cd LatentRxnFlow
git switch --detach 4e7b065d2c56d2cf050c01935608e36567f2bc24
```

### Required inputs

The repository does not include trained weights, preprocessed data or a raw SMILES preprocessing pipeline. For the published model, place these two files at the paths below. The [Top-K guide](https://github.com/yilish/LatentRxnFlow/blob/4e7b065d2c56d2cf050c01935608e36567f2bc24/TOPK.md) lists their SHA-256 checksums and the full sampling schedule.

```text
checkpoints/flow_nerf_baseline_epoch_490.pt
data/test_data_rr_only_condition.pickle
```

To use other locations, pass `--checkpoint PATH` and `--pickle PATH` to `eval_topk.py`.

Run the remaining commands from the repository root.

### Stochastic Top-5 evaluation

The rerun used Linux, Python 3.10, PyTorch 2.4.0 with CUDA 12.1, RDKit 2024.03.3 and one RTX 3090.

```bash
conda create -n latentrxnflow-topk python=3.10 -y
conda activate latentrxnflow-topk
python -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-topk.txt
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

The [full rerun](https://github.com/yilish/LatentRxnFlow/blob/4e7b065d2c56d2cf050c01935608e36567f2bc24/TOPK.md#full-rerun-results) scored **36,058/39,988 Top-1** and **37,582/39,988 Top-5**. Top-1 differed from the original run by one reaction. Both scores match Table 3 to one decimal place.

### Single-prediction evaluation

For one prediction per reaction, use the original Python 3.7 environment and the epoch 490 configuration. This path uses 20 Heun steps and writes `eval_results.json` under the run directory in `experiments/`.

```bash
conda env create -f environment.yml
conda activate latentrxnflow-py37
python eval_multigpu.py --config configs/reproduce_epoch490_test_9017.yaml
```

Check the log for `[Checkpoint] loaded.` before interpreting the score. The single-prediction evaluator can continue with random weights if the checkpoint is missing.

The expected `ode_delta` accuracy is approximately **90.17%**. For validation, place `data/valid_data_rr_only_condition.pickle` alongside the test file and use `configs/reproduce_epoch490_valid.yaml`.

## Training

Use the same pinned checkout and activate the Python 3.7 environment above. Prepare NERF-format pickles containing lists of reaction dictionaries. The [data guide](https://github.com/yilish/LatentRxnFlow/blob/4e7b065d2c56d2cf050c01935608e36567f2bc24/data/README.md) describes the graph and token fields. For fingerprint conditioning, include `condition_fp` and `condition_num`.

In [configs/base.yaml](https://github.com/yilish/LatentRxnFlow/blob/4e7b065d2c56d2cf050c01935608e36567f2bc24/configs/base.yaml), update these two entries under the existing `data` section, keeping the other settings.

```yaml
data:
  train_pickle_path: data/train_reactions.pkl
  eval_pickle_path: data/valid_reactions.pkl
```

For a single dataset, leave both paths null and set `pickle_path`, `train_ratio` and `eval_ratio` under `data`. The training script logs to Weights & Biases, so sign in before starting.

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
