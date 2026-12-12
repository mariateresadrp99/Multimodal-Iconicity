#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aggregate reference-level CRA, VR and CRT into the model-level table.

    python aggregate_metrics.py --input still_references_results.csv \
                                --out table1_still.csv --n-references 369
    python aggregate_metrics.py --input dynamic_references_results.csv \
                                --out table1_moving.csv --n-references 392

Input: one row per (model, reference) with columns model, slug, CRA, VR, CRT,
as written by compute_cra_vr_crt.py. VR is blank where the reference was not
recognized; that is meaningful, not missing data.

Definitions
-----------
A generation is recognized when its CLIP similarity to the reference exceeds
tau_CRA; CRA is the fraction of a reference's n generations that are recognized.

  CRA_r   proportion of references with CRA > 0, i.e. recognized in at least one
          generation, over the FULL reference set.
  CRA_mu  mean CRA over the full reference set; unrecognized references enter as
          0, so CRA_mu <= CRA_r always.
  VR      mean VR over RECOGNIZED references only. VR is undefined where nothing
          was recognized; those rows are dropped rather than zeroed, since
          zeroing them would deflate VR and break CRT = CRA x (1 - VR).
  VR@k    mean VR over the k references recognized by EVERY model, so models are
          compared on identical content.
  CRT     mean CRT over the full reference set. CRT is 0 where nothing was
          recognized, which is a real value rather than a missing one.

SDs are sample standard deviations (pandas default, ddof = 1).
"""

import argparse

import pandas as pd

CRT_HIGH = 0.8  # "high CRT" threshold used in the CRA-VR figure


def aggregate_metrics(df, n_references=None, crt_high=CRT_HIGH):
    # Ensure each model-reference pair occurs only once
    if df.duplicated(["model", "slug"]).any():
        dup = df[df.duplicated(["model", "slug"], keep=False)]
        raise ValueError(f"Duplicate model-reference pairs found:\n{dup.head()}")

    # Ensure all models are evaluated on the same references
    reference_sets = [set(group["slug"]) for _, group in df.groupby("model")]
    if not all(s == reference_sets[0] for s in reference_sets):
        raise ValueError("Models have different reference sets.")

    # Identify references jointly recognized by all models
    recognition = df.pivot(index="slug", columns="model", values="CRA")
    jointly_recognized = recognition.index[(recognition > 0).all(axis=1)]
    k = len(jointly_recognized)

    results = []

    for model, group in df.groupby("model"):

        # Denominator for CRA_r. Without --n-references this is however many
        # rows the model has, which silently rescales CRA_r if a reference is
        # ever dropped. Pass the size of the reference set to pin it down.
        n = n_references if n_references is not None else len(group)
        if n_references is not None and len(group) != n_references:
            raise ValueError(
                f"{model}: {len(group)} references present, expected {n_references}.")

        recognized = group[group["CRA"] > 0]
        joint = group[group["slug"].isin(jointly_recognized)]

        # VR must be defined for exactly the recognized references and no others.
        n_vr = recognized["VR"].notna().sum()
        if n_vr != len(recognized):
            raise ValueError(
                f"{model}: VR defined for {n_vr} references but {len(recognized)} "
                f"are recognized. VR must be present for every recognized "
                f"reference and absent for every unrecognized one.")
        if group.loc[group["CRA"] == 0, "VR"].notna().any():
            raise ValueError(
                f"{model}: VR is present for an unrecognized reference. If VR "
                f"defaults to 0 there, CRT = CRA x (1 - VR) no longer holds.")

        row = {
            "model": model,
            "n_references": n,
            "n_recognized": len(recognized),
            "k": k,

            "CRA_r": len(recognized) / n,

            "CRA_mu": group["CRA"].mean(),
            "CRA_sd": group["CRA"].std(),

            "VR_mean": recognized["VR"].mean(),
            "VR_sd": recognized["VR"].std(),

            "VR_at_k_mean": joint["VR"].mean(),
            "VR_at_k_sd": joint["VR"].std(),

            "CRT_mean": group["CRT"].mean(),
            "CRT_sd": group["CRT"].std(),

            # CRA-VR figure: share of recognized references with high CRT
            "n_high_CRT": int((recognized["CRT"] > crt_high).sum()),
            "pct_high_CRT": 100 * (recognized["CRT"] > crt_high).mean(),
        }

        # Invariants. Each of these has been violated by a hand-edited table.
        if row["CRA_mu"] > row["CRA_r"] + 1e-9:
            raise ValueError(f"{model}: CRA_mu {row['CRA_mu']:.4f} exceeds "
                             f"CRA_r {row['CRA_r']:.4f}.")
        if row["CRT_mean"] > row["CRA_mu"] + 1e-9:
            raise ValueError(f"{model}: CRT {row['CRT_mean']:.4f} exceeds "
                             f"CRA_mu {row['CRA_mu']:.4f}; CRT = CRA x (1 - VR) "
                             f"forbids this.")
        if not 0.0 <= row["CRA_r"] <= 1.0:
            raise ValueError(f"{model}: CRA_r out of range.")

        results.append(row)

    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate reference-level CRA, VR and CRT.")

    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-references", type=int, default=None,
                        help="Size of the reference set, used as the CRA_r "
                             "denominator (369 still, 392 moving). Omit to use "
                             "the number of rows per model.")
    parser.add_argument("--crt-high", type=float, default=CRT_HIGH,
                        help=f"High-CRT threshold for the CRA-VR figure "
                             f"(default {CRT_HIGH}).")

    args = parser.parse_args()

    df = pd.read_csv(args.input)
    results = aggregate_metrics(df, args.n_references, args.crt_high)

    results.to_csv(args.out, index=False, float_format="%.6f")

    print(results.round(3).to_string(index=False))
    print(f"\nResults saved to {args.out}")


if __name__ == "__main__":
    main()
