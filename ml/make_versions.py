"""Build dataset v1 and v2 from data/clean_dataset.npz.

v1 = training images from source A only + the full validation and test sets
v2 = training images from sources A and B + the SAME validation and test sets

The validation and test sets are identical in both versions, so a champion
trained on v1 and a candidate trained on v2 are always compared on the same
held-out images.

Run from the repo root:   python ml/make_versions.py
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np


def sha256_of(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()
    data_dir = Path(args.data_dir)

    d = np.load(data_dir / "clean_dataset.npz")
    images, labels, split, source = d["images"], d["labels"], d["split"], d["source"]

    held_out = split != "train"  # validation + test
    masks = {
        "v1": held_out | ((split == "train") & (source == "A")),
        "v2": np.ones(len(split), dtype=bool),  # everything: train A + train B + valid + test
    }

    held_out_hashes = {}
    for name, mask in masks.items():
        out = data_dir / f"dataset_{name}.npz"
        np.savez(out, images=images[mask], labels=labels[mask],
                 split=split[mask], source=source[mask])

        keep = mask & held_out
        held_out_hashes[name] = sha256_of(images[keep], labels[keep])

        print(f"\n{name} -> {out}")
        for s in ("train", "valid", "test"):
            for src in ("A", "B"):
                n = int(((split == s) & (source == src) & mask).sum())
                print(f"  {s:5s} source {src}: {n}")
        print(f"  total images: {int(mask.sum())}")

    assert held_out_hashes["v1"] == held_out_hashes["v2"], "validation/test differ between versions!"
    print("\nOK: validation + test sets are identical in v1 and v2")
    print("held-out sha256:", held_out_hashes["v1"])


if __name__ == "__main__":
    main()