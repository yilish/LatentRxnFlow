"""Run one synthetic example through the Top-K pipeline on CPU with random weights."""
from pathlib import Path

import torch

from data.uspto_main_product import USPTOReact2MainProduct, collate_fn
from eval_topk import generate, init_model, load_config, rank_one, set_seed


def example():
    # Two carbon atoms. Repeat a neighbor for a double bond and pad with self.
    row = {"element": [6, 6], "condition_fp": [[1] + [0] * 511], "condition_num": 1}
    for side, order in (("src", 2), ("tgt", 1)):
        row[side + "_bond"] = [[1 - i] * order + [i] * (6 - order) for i in range(2)]
        for field in ("aroma", "charge", "mask", "segment"):
            row[side + "_" + field] = [0, 0]
    return row


def main():
    torch.set_num_threads(1)
    set_seed(42)
    cfg = load_config(Path("configs/reproduce_epoch490_test_9017.yaml"))
    model = init_model(cfg["model"], torch.device("cpu")).eval()
    dataset = USPTOReact2MainProduct([example()], if_shuffle=False)
    batch = collate_fn([dataset[0]])
    x = {**batch.reactant.data, **batch.condition.data}
    graphs = generate(model, x, chunk=16)
    fields = ("element", "src_mask", "tgt_mask", "tgt_bond", "tgt_aroma", "tgt_charge")
    inputs = [x[key][0].numpy() for key in fields]
    ranked, raw = rank_one((0, inputs, graphs[:, 0], 5, True))
    if len(raw) != 100 or not 1 <= len(ranked) <= 5 or raw[0][3] != "CC":
        raise RuntimeError("Unexpected candidate count, ranking or target graph")
    print("CPU smoke test passed (synthetic input, random weights, 100 candidates).")


if __name__ == "__main__":
    main()
