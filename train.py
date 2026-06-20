"""
Train a GNN or transformer jet-flavour tagger.

  python train.py --model gnn --data synthetic
  python train.py --model transformer --data real --data-path /path/to/jetset_small.h5

Run smoke_test.py first -- it checks the same pipeline end to end in a
couple of seconds before you point it at the real (slow-to-download) data.
"""
import argparse
import csv
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from data import CLASS_NAMES, N_CLASSES, TRACK_FEATURES, load_real_jets, make_synthetic_jets
from models import GNNJetTagger, TransformerJetTagger

# These models are small (≤a few hundred K params); on a shared/HPC node
# torch's default thread count (often == every visible core) adds far more
# scheduling overhead than it saves. Cap it instead of letting it guess.
torch.set_num_threads(min(8, os.cpu_count() or 8))


def build_dataset(args):
    if args.data == "synthetic":
        return make_synthetic_jets(args.n_jets, max_tracks=args.max_tracks, seed=args.seed)
    return load_real_jets(args.data_path, max_jets=args.n_jets, max_tracks=args.max_tracks)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    for tracks, mask, labels in loader:
        tracks, mask, labels = tracks.to(device), mask.to(device), labels.to(device)
        logits = model(tracks, mask)
        loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(-1) == labels).sum().item()
        total += labels.numel()
    return loss_sum / total, correct / total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["gnn", "transformer"], required=True)
    parser.add_argument("--data", choices=["synthetic", "real"], default="synthetic")
    parser.add_argument("--data-path", default=None, help="path to a JetSet HDF5 file (required if --data real)")
    parser.add_argument("--n-jets", type=int, default=20_000)
    parser.add_argument("--max-tracks", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--no-residual", action="store_true", help="ablate residual connections around attention/feed-forward"
    )
    parser.add_argument("--no-layer-norm", action="store_true", help="ablate layer norm")
    parser.add_argument("--metrics-out", default=None, help="if set, write per-epoch train/val loss to this CSV")
    args = parser.parse_args()

    if args.data == "real" and not args.data_path:
        parser.error("--data-path is required when --data real")

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = build_dataset(args)
    n_val = max(1, len(dataset) // 5)
    train_set, val_set = random_split(dataset, [len(dataset) - n_val, n_val])
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size)

    model_cls = GNNJetTagger if args.model == "gnn" else TransformerJetTagger
    model = model_cls(
        n_features=len(TRACK_FEATURES),
        n_classes=N_CLASSES,
        dim=args.dim,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        use_residual=not args.no_residual,
        use_layer_norm=not args.no_layer_norm,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.model} tagger: {n_params:,} parameters on {device}, classes={CLASS_NAMES}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        train_loss_sum, train_n = 0.0, 0
        for tracks, mask, labels in train_loader:
            tracks, mask, labels = tracks.to(device), mask.to(device), labels.to(device)
            logits = model(tracks, mask)
            loss = F.cross_entropy(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * labels.numel()
            train_n += labels.numel()

        train_loss = train_loss_sum / train_n
        val_loss, val_acc = evaluate(model, val_loader, device)
        history.append((epoch, train_loss, val_loss, val_acc))
        print(
            f"epoch {epoch:>3} | train loss {train_loss:.4f} | val loss {val_loss:.4f} "
            f"| val acc {val_acc:.3f} | {time.time() - t0:.1f}s"
        )

    if args.metrics_out:
        os.makedirs(os.path.dirname(args.metrics_out) or ".", exist_ok=True)
        with open(args.metrics_out, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "val_loss", "val_acc"])
            writer.writerows(history)

        # Saved next to the metrics CSV so a later eval/plotting script can
        # rebuild this exact model and re-derive this exact val split
        # (val_set is a deterministic function of seed + dataset + n_val).
        checkpoint_path = os.path.splitext(args.metrics_out)[0] + ".pt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "model_kwargs": dict(
                    n_features=len(TRACK_FEATURES),
                    n_classes=N_CLASSES,
                    dim=args.dim,
                    n_heads=args.n_heads,
                    n_layers=args.n_layers,
                    use_residual=not args.no_residual,
                    use_layer_norm=not args.no_layer_norm,
                ),
                "model_type": args.model,
                "args": vars(args),
            },
            checkpoint_path,
        )


if __name__ == "__main__":
    main()
