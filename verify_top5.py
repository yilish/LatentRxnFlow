"""Usage: python verify_top5.py multi_temp_results_rank0.csv [eval_results.json]"""
import csv, itertools, json, sys
from collections import Counter
import rdkit
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
print("RDKit", rdkit.__version__)
hits = Counter()
rows = mismatch = any_hit = 0
with open(sys.argv[1], newline="") as f:
    reader = csv.reader(f)
    fields = next(reader)
    sid, idx, target, pred, correct = map(fields.index, [
        "sample_id", "temperature_idx", "tgt_smiles", "pred_smiles", "correct"])
    for n, (sample, group) in enumerate(itertools.groupby(reader, lambda r: r[sid]), 1):
        assert int(sample) == n-1
        batch = list(group)
        assert len(batch) == 100
        rows += len(batch)
        truth = batch[0][target]
        fragments = set(truth.split("."))
        unique = set()
        rank = 0
        found = False
        for i, r in enumerate(batch):
            assert int(r[idx]) == i and r[target] == truth
            s = r[pred]
            match = fragments.issubset(s.split(".") if s else [])
            mismatch += str(match) != r[correct]
            found |= match
            if rank or len(unique) >= 5:
                continue
            mol = Chem.MolFromSmiles(s) if s else None
            if mol is not None:
                for atom in mol.GetAtoms():
                    if atom.GetAtomMapNum():
                        atom.SetAtomMapNum(0)
            key = (Chem.MolToSmiles(mol) if mol is not None else "") or i
            if key not in unique:
                unique.add(key)
                if match:
                    rank = len(unique)
        hits[rank] += 1
        any_hit += found
print("reactions", n, "rows", rows, "correct flag mismatches", mismatch)
print("first hit rank (0 = miss)", dict(sorted(hits.items())))
metrics = {"top_%s_unique" % k: sum(hits[j] for j in range(1,k+1)) for k in (1,2,3,5)}
metrics["acc_topk"] = any_hit
for name, count in metrics.items():
    print(name, count, "/", n, "%.6f%%" % (100*count/n))
if len(sys.argv) > 2:
    with open(sys.argv[2]) as f:
        ref = json.load(f)["ode_delta"]
    for name, count in metrics.items():
        print(name, "hit difference vs archive:", count - round(ref[name]*n))
    assert all(metrics[name]/n == ref[name] for name in ("top_1_unique", "top_5_unique"))
    print("Top-1 and Top-5 match eval_results.json exactly.")
assert mismatch == 0
