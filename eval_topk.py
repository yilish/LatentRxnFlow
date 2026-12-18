"""Generate and rank stochastic candidates for Table 3 using the epoch 490 checkpoint."""
import argparse
import csv
import json
import multiprocessing as mp
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import rdkit
import torch
from rdkit import Chem

from eval_multigpu import (SimpleArgs, DecoderConfig, FlowNERFModel,
                           build_eval_dataloader, load_config, load_checkpoint, set_seed)
from utils.data_utils import result2mol

# Historical zip paired the clean prediction and the first 99 noisy predictions
# with 100 labels. Store the actual sigma instead of the shifted label.
SIGMAS = [0.] + [3. * i / 99 for i in range(99)]


def init_model(cfg, device):
    a = SimpleArgs()
    a.model = SimpleNamespace(**cfg)
    a.model.film_s_gamma = 1.0
    a.model.film_s_beta = 0.2
    a.model.cond_drop_prob = 0.2
    a.model.force_zero_cond = False
    dec = DecoderConfig(delta_source="ode", input_mode="fuse", ode_method="heun")
    return FlowNERFModel(
        args=a, decoder_cfg=dec, nfe=5,
        **{k: cfg[k] for k in ("latent_dim", "cond_dim", "time_embed_dim", "ntoken",
                               "flow_weight", "detach_encoder_for_flow", "flow_sampling_cfg",
                               "fm_sigma", "use_conditional_flow")}).to(device)


def build_model(cfg, checkpoint, device):
    if not checkpoint.is_file():
        raise FileNotFoundError(str(checkpoint))
    model = init_model(cfg, device)
    load_checkpoint(model, {"checkpoint_path": str(checkpoint)})
    model.eval()
    return model


@torch.no_grad()
def generate(model, x, chunk):
    src, tgt, mask, _ = model._encode_src_tgt_nodes(x)
    cond = model.build_condition_vector(x)
    # Retain the original RNG consumption even though ode mode uses neither delta.
    _, delta, _ = model._flow_forward(src, tgt, mask, cond_flat=cond, tensors=x)
    z = model._build_decoder_embedding(
        src_enc=src, tgt_enc=tgt, src_mask=mask, delta_z_true=tgt-src,
        delta_z_flow=delta, nfe=20, ode_method="rk4", atol=1e-4, rtol=1e-4,
        options=None, cond_flat=cond)
    decoder = model.backbone.M_decoder
    if decoder.vae or decoder.args.use_temp:
        raise ValueError("Expected the deterministic epoch-490 graph decoder")
    # Keep one random draw per temperature, including T=0 and the unused T=3.
    # Batch only the decoder. For chunk=1 the calls match the legacy sequence.
    outputs = []
    for start in range(0, 101, chunk):
        group = []
        for i in range(start, min(101, start + chunk)):
            t = 3. * (i - 1) / 99 if i else 0.
            group.append(z if not i else z + torch.randn_like(z) * t)
        size = len(group)
        out = decoder.sample(src_embedding=torch.cat(group, dim=1),
                             src_bond=x["src_bond"].repeat(size, 1, 1),
                             padding_mask=x["src_mask"].repeat(size, 1),
                             temperature=t)
        outputs.append(torch.cat([out["bond"], out["aroma"].unsqueeze(-1),
                                  out["charge"].unsqueeze(-1)], dim=-1))
    return torch.cat(outputs).view(101, z.size(1), z.size(0), -1)[:100].cpu().numpy()


def canonical(s):
    mol = Chem.MolFromSmiles(s) if s else None
    if mol is None:
        return ""
    for atom in mol.GetAtoms():
        if atom.GetAtomMapNum():
            atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol)


def rank_one(args):
    idx, data, graphs, k, save_raw = args
    el, mask, tm, tb, ta, tc = map(torch.from_numpy, data)
    target = result2mol((el, tm, tb, ta.bool().long(), tc, None))[1]
    truth = set(target.split("."))
    seen, cache, ranked, raw = set(), {}, [], []
    for i, graph in enumerate(graphs):
        signature = graph.tobytes()
        if signature not in cache:
            g = torch.from_numpy(graph)
            s = result2mol((el, mask, g[:, :-2], g[:, -2], g[:, -1], None))[1] or ""
            cache[signature] = s, canonical(s)
        s, key = cache[signature]
        match = truth.issubset(s.split(".") if s else [])
        if save_raw:
            raw.append((idx, i, SIGMAS[i], target, s, match))
        # Failures get separate keys and can consume a rank.
        key = key or i
        if key not in seen and len(ranked) < k:
            seen.add(key)
            ranked.append((idx, len(ranked)+1, i, SIGMAS[i], target, s, match))
        if len(ranked) == k and not save_raw:
            break
    return ranked, raw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/reproduce_epoch490_test_9017.yaml"))
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--pickle", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--chunk", type=int, default=1, help="temperatures per decoder call")
    p.add_argument("--max-batches", type=int)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--save-raw", action="store_true")
    a = p.parse_args()
    if not 1 <= a.k <= 100 or min(a.chunk, a.workers, a.max_batches or 1) < 1 or a.max_batches == 0:
        p.error("k must be 1..100 and other counts must be positive")
    cfg = load_config(a.config)
    ckpt = a.checkpoint or Path(cfg["eval"]["checkpoint_path"])
    data = a.pickle or Path(cfg["eval"]["pickle_path"])
    a.out.mkdir(parents=True, exist_ok=False)
    with mp.Pool(a.workers) as pool, (a.out/"ranked.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("sample_id rank temperature_idx sigma tgt_smiles pred_smiles correct".split())
        if a.save_raw:
            rawfile = (a.out/"raw.csv").open("w", newline="")
            rawwriter = csv.writer(rawfile)
            rawwriter.writerow("sample_id temperature_idx sigma tgt_smiles pred_smiles correct".split())
        set_seed(a.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        loader = build_eval_dataloader(str(data), 8, False, num_workers=2)
        model = build_model(cfg["model"], ckpt, device)
        meta = dict(torch=str(torch.__version__), rdkit=rdkit.__version__, device=str(device),
                    seed=a.seed, chunk=a.chunk, checkpoint=str(ckpt), data=str(data),
                    batch_size=8, nfe=20, ode_method="rk4", num_candidates=100)
        print(meta, flush=True)
        pending = deque()
        counts = [0]*a.k
        n = 0
        start = time.monotonic()

        def collect():
            nonlocal n
            for ranked, raw in pending.popleft().get():
                writer.writerows(ranked)
                if a.save_raw:
                    rawwriter.writerows(raw)
                first = next((row[1] for row in ranked if row[-1]), a.k+1)
                for j in range(first-1, a.k):
                    counts[j] += 1
                n += 1
            if n % 400 == 0 or n == 8:
                f.flush()
                print(n, counts, round(time.monotonic()-start, 2), "seconds", flush=True)

        for bi, batch in enumerate(loader):
            if a.max_batches is not None and bi >= a.max_batches:
                break
            x = dict(batch.reactant.data)
            x.update(batch.condition.data)
            gpu = {name: v.to(device) if torch.is_tensor(v) else
                   [t.to(device) for t in v] if isinstance(v, list) and v and torch.is_tensor(v[0])
                   else v for name, v in x.items()}
            graphs = generate(model, gpu, a.chunk)
            inputs = [x[name].numpy() for name in
                      ("element", "src_mask", "tgt_mask", "tgt_bond", "tgt_aroma", "tgt_charge")]
            jobs = [(bi*8+j, row, graphs[:, j], a.k, a.save_raw)
                    for j, row in enumerate(zip(*inputs))]
            pending.append(pool.map_async(rank_one, jobs, chunksize=1))
            if len(pending) >= 4:
                collect()
        while pending:
            collect()
        if a.save_raw:
            rawfile.close()
        meta.update(n=n, hits=counts, seconds=time.monotonic()-start)
        meta.update({"top_%d_unique" % (i+1): h/n for i,h in enumerate(counts)})
        (a.out/"metrics.json").write_text(json.dumps(meta, indent=2)+"\n")
        print(meta)


if __name__ == "__main__":
    main()
