"""Score the archived multi_temp_results_rank0.csv in sample/temperature order."""
import csv
import itertools
import sys
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def key(smiles, index):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None:
        return ("failed", index)
    for atom in mol.GetAtoms():
        if atom.GetAtomMapNum():
            atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol) or ("failed", index)


def score(rows):
    seen = set()
    cache = {}
    for i, row in enumerate(rows):
        assert int(row["temperature_idx"]) == i
        pred = row["pred_smiles"]
        if pred not in cache:
            k = key(pred, i)
            if isinstance(k, str):
                cache[pred] = k
        else:
            k = cache[pred]
        if k in seen:
            continue
        seen.add(k)
        if row["correct"] == "True":
            return len(seen)
        if len(seen) == 5:
            break
    return 0


with open(sys.argv[1], newline="") as file:
    ranks = [score(group) for _, group in itertools.groupby(
        csv.DictReader(file), key=lambda row: row["sample_id"])]
for cutoff in (1, 5):
    hits = sum(0 < rank <= cutoff for rank in ranks)
    print(f"Top-{cutoff}: {hits}/{len(ranks)} = {100*hits/len(ranks):.6f}%")
