"""
Plot validation loss parsed straight out of train.py's stdout logs.

For runs from before --metrics-out existed, val loss only lives in the
"epoch N | val loss ... | val acc ... | Ts" lines of the SLURM .out file.

  python plot_val_loss.py --log gnn=slurm/logs/job_28177012.out \\
                           --log transformer=slurm/logs/job_28177013.out
"""
import argparse
import os
import re

import matplotlib.pyplot as plt

LINE_RE = re.compile(r"epoch\s+(\d+)\s*\|\s*val loss\s+([\d.]+)")


def parse_log(path):
    epochs, val_losses = [], []
    with open(path) as f:
        for line in f:
            m = LINE_RE.search(line)
            if m:
                epochs.append(int(m.group(1)))
                val_losses.append(float(m.group(2)))
    return epochs, val_losses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log", action="append", required=True, metavar="NAME=PATH",
        help="repeatable, e.g. --log gnn=slurm/logs/job_28177012.out",
    )
    parser.add_argument("-o", "--output", default="results/val_loss_curves.png")
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(7, 5))
    for entry in args.log:
        name, path = entry.split("=", 1)
        epochs, val_losses = parse_log(path)
        ax.plot(epochs, val_losses, marker="o", markersize=3, label=name)

    ax.set_xlabel("epoch")
    ax.set_ylabel("validation cross-entropy loss")
    ax.set_title("GNN vs. transformer jet-flavour tagging -- validation loss")
    ax.legend()
    fig.tight_layout()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    fig.savefig(args.output, dpi=150)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
