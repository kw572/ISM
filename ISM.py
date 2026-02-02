#!/usr/bin/env python3

import argparse
import os
import sys
import torch
import numpy as np
import pandas as pd
from pyfaidx import Fasta
from tqdm import trange
import matplotlib.pyplot as plt
import logomaker

# Assuming 'ResNeXt_conv1_128_btnk_2dense' is in the python path or same directory
from ResNeXt_conv1_128_btnk_2dense import resnext34

# ============================================================
#  UTILITIES
# ============================================================

BASES = ["A", "C", "G", "T"]

def dna_one_hot(seq):
    seq = seq.upper()
    arr = np.zeros((len(seq), 4), dtype=np.float32)
    for i, b in enumerate(seq):
        if b in BASES:
            arr[i, BASES.index(b)] = 1.0
    return arr

def parse_region(region):
    chrom, start, end = region.split("-")
    return chrom, int(start), int(end)

def select_device(device_str):
    if device_str == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if device_str == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

# ============================================================
#  MODEL LOADING (TRAINING-CONSISTENT)
# ============================================================

def load_model(ckpt_path, device, num_cells):
    model = resnext34(num_classes=num_cells)
    state_dict = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

# ============================================================
#  ISM
# ============================================================

def run_ism(model, seq_1hot, ref_pred, device):
    """
    Returns:
      ism: (n_cells, L, 4)
    """
    L = seq_1hot.shape[0]
    n_cells = ref_pred.shape[0]

    ism = np.zeros((n_cells, L, 4), dtype=np.float32)
    ref_pred = ref_pred.to(device)

    for pos in trange(L, desc="Running ISM"):
        muts = []
        for b in range(4):
            mut = seq_1hot.copy()
            mut[pos, :] = 0
            mut[pos, b] = 1
            muts.append(mut)

        muts = np.stack(muts)                            # (4, L, 4)
        x = torch.tensor(muts).permute(0, 2, 1).to(device)

        with torch.no_grad():
            preds = model(x)                             # (4, n_cells)

        delta = preds - ref_pred                         # (4, n_cells)
        ism[:, pos, :] = delta.T.cpu().numpy()

    return ism

# ============================================================
#  ISM POST-PROCESSING
# ============================================================

def reference_weight_ism(ism, seq_1hot, subtract_cell_mean=True):
    """
    scBasset-style reference-weighted ISM
    """
    ref_scores = (
        seq_1hot[np.newaxis, :, :] *
        (ism - ism.mean(axis=2, keepdims=True))
    )

    if subtract_cell_mean:
        ref_scores -= ref_scores.mean(axis=0, keepdims=True)

    return ref_scores

def aggregate_by_cell_type(ref_scores, cell_types, ct):
    idx = np.where(cell_types == ct)[0]
    if len(idx) == 0:
        return None
    return ref_scores[idx].mean(axis=0)   # (L, 4)

# ============================================================
#  TSV OUTPUT
# ============================================================

def write_position_tsv(mat, chrom, start, out_tsv):
    """
    mat: (L, 4)
    """
    L = mat.shape[0]
    df = pd.DataFrame(mat, columns=["A", "C", "G", "T"])
    df.insert(0, "position", np.arange(start, start + L))
    df.insert(0, "chrom", chrom)
    df.to_csv(out_tsv, sep="\t", index=False)

# ============================================================
#  LOGO PLOTTING
# ============================================================

def plot_logo(mat, region, cell_type, out_png):
    df = pd.DataFrame(mat, columns=["A", "C", "G", "T"])
    fig, ax = plt.subplots(figsize=(10, 2))
    logomaker.Logo(df, ax=ax)
    ax.set_title(f"{region} ({cell_type})")
    ax.set_ylabel("ISM score")

    vmax = np.max(np.abs(mat))
    if vmax > 0:
        ax.set_ylim(-vmax * 1.1, vmax * 1.1)

    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close()

# ============================================================
#  MAIN
# ============================================================

def main(args):
    device = select_device(args.device)
    print(f"[INFO] Device: {device}")

    # ---- annotation
    anno = pd.read_csv(args.anno, sep="\t")
    cell_types = anno["predicted.id"].values
    num_cells = anno.shape[0]

    print(f"[INFO] Number of cells: {num_cells}")

    # ---- model
    model = load_model(args.ckpt, device, num_cells)
    print("[INFO] Model loaded")

    # ---- sequence
    chrom, start, end = parse_region(args.region)
    genome = Fasta(args.genome)
    seq = genome[chrom][start:end].seq
    seq_1hot = dna_one_hot(seq)

    # ---- reference prediction
    x = torch.tensor(seq_1hot).unsqueeze(0).permute(0, 2, 1).to(device)
    with torch.no_grad():
        ref_pred = model(x).squeeze(0)

    # ---- ISM
    ism = run_ism(model, seq_1hot, ref_pred, device)
    np.save(os.path.join(args.output_dir, "ism.npy"), ism)

    # ---- reference-weighted ISM
    ref_scores = reference_weight_ism(
        ism, seq_1hot, subtract_cell_mean=not args.keep_cell_mean
    )
    np.save(os.path.join(args.output_dir, "ref_scores.npy"), ref_scores)

    # ---- outputs
    tsv_dir = os.path.join(args.output_dir, "tsv")
    logos_dir = os.path.join(args.output_dir, "logos")
    os.makedirs(tsv_dir, exist_ok=True)
    os.makedirs(logos_dir, exist_ok=True)

    # ---- per-cell-type TSV + logo
    for ct in np.unique(cell_types):
        mat = aggregate_by_cell_type(ref_scores, cell_types, ct)
        if mat is None:
            print(f"[WARN] No cells for {ct}, skipping")
            continue

        # TSV for ALL positions
        out_tsv = os.path.join(tsv_dir, f"{ct}.tsv")
        write_position_tsv(mat, chrom, start, out_tsv)

        # Logo (adaptive window)
        L = mat.shape[0]
        window = mat

        out_png = os.path.join(logos_dir, f"{ct}.png")
        plot_logo(window, args.region, ct, out_png)

        print(f"[INFO] Wrote TSV + logo for {ct}")

    print("[DONE] ISM, TSVs, and logos complete")

# ============================================================
#  CLI
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Full ISM pipeline with per-position TSV output"
    )

    parser.add_argument("--region", required=True,
                        help="chr-start-end")
    parser.add_argument("--genome", required=True,
                        help="Genome FASTA")
    parser.add_argument("--ckpt", required=True,
                        help="best_model.pth")
    parser.add_argument("--anno", required=True,
                        help="Annotation TSV (cell_type column)")
    parser.add_argument("--device", default="cpu",
                        choices=["cpu", "cuda", "mps"])
    parser.add_argument("--output-dir", required=True,
                        help="Directory to save all results")

    parser.add_argument(
        "--keep-cell-mean",
        action="store_true",
        help="Do NOT subtract mean across cells (debugging)"
    )

    args = parser.parse_args()
    main(args)
