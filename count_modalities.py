"""
Count available samples per modality across the patient JSON dataset.

A modality is considered "available" for a sample if it has at least one
non-null, non-NaN, non-empty value.
"""

import json
import math
import os
import argparse
from collections import defaultdict


def is_missing(value):
    """Return True if value is effectively missing (None, NaN, empty string)."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def has_modality(data, key):
    """Return True if the modality dict has at least one non-missing value."""
    modality = data.get(key)
    if not modality or not isinstance(modality, dict):
        return False
    return any(not is_missing(v) for v in modality.values())


def main(data_dir):
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".json"))

    counts = defaultdict(int)
    total = len(files)

    for fname in files:
        with open(os.path.join(data_dir, fname)) as f:
            data = json.load(f)

        has_imaging   = has_modality(data, "Imaging")
        has_omics     = has_modality(data, "Genetics")
        has_clinical  = has_modality(data, "Clinical")
        has_cognitive = has_modality(data, "Cognitive")

        if has_imaging:   counts["imaging"]   += 1
        if has_omics:     counts["omics"]     += 1
        if has_clinical:  counts["clinical"]  += 1
        if has_cognitive: counts["cognitive"] += 1
        if has_imaging and has_omics and has_clinical and has_cognitive:
            counts["all_four"] += 1

    print(f"Total samples : {total}")
    print(f"{'Modality':<12}  {'N':>5}  {'%':>6}")
    print("-" * 28)
    for mod in ["imaging", "omics", "clinical", "cognitive", "all_four"]:
        n = counts[mod]
        label = "all four" if mod == "all_four" else mod
        print(f"{label:<12}  {n:>5}  {n/total*100:>5.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Count available samples per modality.")
    parser.add_argument(
        "--data_dir",
        default="/path/to/sparrow/results/json",
        help="Directory containing patient JSON files",
    )
    args = parser.parse_args()
    main(args.data_dir)
