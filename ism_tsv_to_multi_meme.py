#!/usr/bin/env python3

import argparse
import numpy as np
import pandas as pd

BASES = ["A", "C", "G", "T"]

# ------------------------------------------------------------
# Utilities
# ------------------------------------------------------------

def extract_top_nonoverlapping_positions(scores, top_k=10, min_dist=20):
    """
    scores: (L,) position importance
    returns sorted list of indices
    """
    ranked = np.argsort(-scores)
    selected = []

    for idx in ranked:
        if all(abs(idx - s) >= min_dist for s in selected):
            selected.append(idx)
        if len(selected) == top_k:
            break

    return sorted(selected)


def extract_window(mat, center, window_size):
    half = window_size // 2
    start = max(0, center - half)
    end = min(mat.shape[0], center + half + 1)
    return mat[start:end]


def hard_onehot_from_ism(ism_window):
    """
    Convert ISM window to hard one-hot PWM.
    Assumes exactly one non-zero base per position.
    """
    pwm = np.zeros_like(ism_window, dtype=np.float32)

    for i in range(ism_window.shape[0]):
        j = np.argmax(np.abs(ism_window[i]))
        pwm[i, j] = 1.0

    return pwm


def write_multi_meme(pwms, names, out_file):
    with open(out_file, "w") as f:
        f.write("MEME version 4\n\n")
        f.write("ALPHABET= ACGT\n\n")
        f.write("strands: + -\n\n")
        f.write("Background letter frequencies:\n")
        f.write("A 0.25 C 0.25 G 0.25 T 0.25\n\n")

        for name, pwm in zip(names, pwms):
            f.write(f"MOTIF {name}\n")
            f.write(
                f"letter-probability matrix: alength= 4 w= {pwm.shape[0]}\n"
            )
            for row in pwm:
                f.write(" ".join(str(int(x)) for x in row) + "\n")
            f.write("\n")

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main(args):
    print(f"[INFO] Reading ISM TSV: {args.input_tsv}")

    df = pd.read_csv(args.input_tsv, sep="\t")

    for b in BASES:
        if b not in df.columns:
            raise ValueError(f"Missing column: {b}")

    mat = df[BASES].values

    # position importance
    pos_score = np.sum(np.abs(mat), axis=1)

    centers = extract_top_nonoverlapping_positions(
        pos_score,
        top_k=args.top_k,
        min_dist=args.min_dist
    )

    print(f"[INFO] Selected motif centers: {centers}")

    pwms = []
    names = []

    for i, center in enumerate(centers):
        window = extract_window(mat, center, args.window)
        pwm = hard_onehot_from_ism(window)

        pwms.append(pwm)
        names.append(f"{args.motif_prefix}_motif_{i+1}_pos_{center}")

    write_multi_meme(pwms, names, args.output_meme)

    print(f"[DONE] Wrote {len(pwms)} hard motifs to {args.output_meme}")
    print("Next step: run TOMTOM")

# ------------------------------------------------------------
# CLI
# ------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ISM TSV → top non-overlapping HARD PWMs → MEME"
    )

    parser.add_argument(
        "--input-tsv",
        required=True,
        help="Input ISM TSV file (chrom position A C G T)"
    )
    parser.add_argument(
        "--output-meme",
        required=True,
        help="Path to write the output MEME file"
    )
    parser.add_argument(
        "--motif-prefix",
        required=True,
        help="Prefix for naming motifs inside the MEME file (e.g., the cell type)"
    )
    parser.add_argument(
        "--window",
        type=int,
        default=15,
        help="Motif width (default: 15)"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of motifs (default: 10)"
    )
    parser.add_argument(
        "--min-dist",
        type=int,
        default=20,
        help="Minimum distance between motif centers"
    )

    args = parser.parse_args()
    main(args)
