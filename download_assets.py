"""Install the epoch 490 weights and USPTO-MIT data using only the standard library."""
import argparse
import gzip
import hashlib
import tempfile
from pathlib import Path
from urllib.request import urlopen

BASE_URL = "https://github.com/yilish/LatentRxnFlow/releases/download/epoch-490"
ROOT = Path(__file__).resolve().parent
# SHA-256 hashes apply to the files used by the evaluators, after decompression.
ASSETS = {
    "model": ("checkpoints/flow_nerf_baseline_epoch_490.pt",
              "63f34a6d8786850a7f9bb9c63e38a44524678945d899c06a4a8af2cdb6e4ba08"),
    "test": ("data/test_data_rr_only_condition.pickle",
             "74d31e4d8682b8dbce885f6643b51e7b36f9aa37e607487cd13587f97560639e"),
    "valid": ("data/valid_data_rr_only_condition.pickle",
              "56144324df8e5a2b111f01c89d7c3aaae3ec8e77ba506b0adc47e298dd76f9f3"),
    "train": ("data/train_data_rr_only_condition.pickle",
              "01190642a0e87d03d9f9ef4b3496624ec8c4b8fe1f2b876b362f1e4cf297067f"),
}
ORIGINAL_CHECKPOINT = "35b0ecf2de3bd6ddf009d62918f12d3de86580c2f2dbbf689ec6d1e6f81fab91"


def sha256(stream, output=None):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(block)
        if output is not None:
            output.write(block)
    return digest.hexdigest()


def install(name):
    relative, expected = ASSETS[name]
    path = ROOT / relative
    if path.exists():
        with path.open("rb") as existing:
            checksum = sha256(existing)
        if checksum == expected or (name == "model" and checksum == ORIGINAL_CHECKPOINT):
            print("Already verified", relative)
            return
        raise SystemExit(f"Checksum mismatch for {path}. Move it aside before retrying.")

    path.parent.mkdir(parents=True, exist_ok=True)
    compressed = path.suffix == ".pickle"
    filename = path.name + (".gz" if compressed else "")
    print("Downloading", filename, flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        with urlopen(f"{BASE_URL}/{filename}", timeout=120) as response, staged.open("wb") as out:
            if compressed:
                with gzip.GzipFile(fileobj=response, mode="rb") as data:
                    checksum = sha256(data, out)
            else:
                checksum = sha256(response, out)
        if checksum != expected:
            raise SystemExit(f"Checksum mismatch for {filename}. Download discarded.")
        staged.replace(path)
    print("Installed and verified", relative)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="download the model and all three splits")
    group.add_argument("--only", nargs="+", choices=list(ASSETS), help="select assets (default: model test)")
    args = parser.parse_args()
    for name in (ASSETS if args.all else args.only or ("model", "test")):
        install(name)


if __name__ == "__main__":
    main()
