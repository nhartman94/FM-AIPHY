"""
Flavour-tagging ROC curves from saved checkpoints (train.py --metrics-out
also writes a sibling .pt with weights + the config needed to rebuild the
exact validation split).

x-axis: b-jet efficiency. y-axis: c-jet and light-jet mistag efficiency
(the rate at which that background flavour passes a cut on P(b), the raw
softmax output for the bottom class -- a simplified stand-in for the
log-likelihood-ratio discriminant real flavour-tagging papers use).

  python eval_roc.py results/transformer.pt results/gnn-no-res.pt ...
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from data import CLASS_NAMES, load_real_jets, make_synthetic_jets
from models import GNNJetTagger, TransformerJetTagger


def rebuild_val_set(saved_args: dict):
    if saved_args["data"] == "synthetic":
        dataset = make_synthetic_jets(saved_args["n_jets"], max_tracks=saved_args["max_tracks"], seed=saved_args["seed"])
    else:
        dataset = load_real_jets(saved_args["data_path"], max_jets=saved_args["n_jets"], max_tracks=saved_args["max_tracks"])
    torch.manual_seed(saved_args["seed"])
    n_val = max(1, len(dataset) // 5)
    _, val_set = random_split(dataset, [len(dataset) - n_val, n_val])
    return val_set


@torch.no_grad()
def predict(model, val_set, device, batch_size=512):
    model.eval().to(device)
    all_probs, all_labels = [], []
    for tracks, mask, labels in DataLoader(val_set, batch_size=batch_size):
        probs = F.softmax(model(tracks.to(device), mask.to(device)), dim=-1)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_probs), np.concatenate(all_labels)


def roc_curve(score: np.ndarray, is_positive: np.ndarray):
    """Efficiency-vs-efficiency ROC: fraction of each class passing score > threshold, swept over all thresholds."""
    order = np.argsort(-score)
    is_positive = is_positive[order]
    tpr = np.cumsum(is_positive) / is_positive.sum()
    fpr = np.cumsum(~is_positive) / (~is_positive).sum()
    return np.concatenate([[0.0], fpr]), np.concatenate([[0.0], tpr])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", help="*.pt files written by train.py")
    parser.add_argument("-o", "--output", default="results/roc_curves.png")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    b_idx, c_idx, light_idx = (CLASS_NAMES.index(n) for n in ("bottom", "charm", "light"))

    fig, ax = plt.subplots(figsize=(7, 6))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for path, color in zip(args.checkpoints, colors):
        name = os.path.splitext(os.path.basename(path))[0]
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model_cls = GNNJetTagger if ckpt["model_type"] == "gnn" else TransformerJetTagger
        model = model_cls(**ckpt["model_kwargs"])
        model.load_state_dict(ckpt["state_dict"])

        val_set = rebuild_val_set(ckpt["args"])
        probs, labels = predict(model, val_set, device)
        p_b = probs[:, b_idx]

        for bkg_name, bkg_idx, linestyle in [("charm", c_idx, "--"), ("light", light_idx, "-")]:
            keep = (labels == b_idx) | (labels == bkg_idx)
            fpr, tpr = roc_curve(p_b[keep], labels[keep] == b_idx)
            ax.plot(tpr, fpr, color=color, linestyle=linestyle, label=f"{name} ({bkg_name})")

    ax.set_xlabel("b-jet efficiency")
    ax.set_ylabel("mistag efficiency")
    ax.set_yscale("log")
    ax.set_title("Flavour-tagging ROC (P(b) discriminant)")
    ax.legend(fontsize=8)
    fig.tight_layout()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    fig.savefig(args.output, dpi=150)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
