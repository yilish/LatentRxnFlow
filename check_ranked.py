"""Audit ranked.csv and metrics.json from eval_topk.py with Python's standard library."""
import csv
import itertools
import json
import sys
from pathlib import Path


def check(folder):
    meta = json.loads((folder / "metrics.json").read_text())
    k = len(meta["hits"])
    hits = [0]*k
    n = short = 0
    with (folder / "ranked.csv").open(newline="") as f:
        for sid, group in itertools.groupby(csv.DictReader(f), lambda r: r["sample_id"]):
            rows = list(group)
            if int(sid) != n or not 1 <= len(rows) <= k:
                raise ValueError("Missing, reordered, or extra rows at sample %d" % n)
            target = rows[0]["tgt_smiles"]
            prev = -1
            first = None
            for rank, row in enumerate(rows, 1):
                i = int(row["temperature_idx"])
                if (not prev < i < 100 or (rank == 1 and i != 0)
                        or int(row["rank"]) != rank or row["tgt_smiles"] != target
                        or float(row["sigma"]) != 3.*max(0, i-1)/99):
                    raise ValueError("Unexpected rank, index, sigma, or target at sample %d" % n)
                prev = i
                s = row["pred_smiles"]
                hit = all(t in (s.split(".") if s else []) for t in target.split("."))
                if str(hit) != row["correct"]:
                    raise ValueError("Mismatch at sample %d rank %d" % (n, rank))
                if hit and first is None:
                    first = rank
            if first is not None:
                hits[first-1] += 1
            n += 1
            short += len(rows) < k
    if n != meta["n"]:
        raise ValueError("Reaction count mismatch")
    print("%d reactions, %d with fewer than %d ranked candidates" % (n, short, k))
    for i, total in enumerate(itertools.accumulate(hits), 1):
        if total != meta["hits"][i-1] or total/n != meta["top_%d_unique" % i]:
            raise ValueError("Metric mismatch at rank %d" % i)
        print("Top-%d  %d/%d  %.6f%%  first hit at this rank %d" %
              (i, total, n, 100*total/n, hits[i-1]))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
