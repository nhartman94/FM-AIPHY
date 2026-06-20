"""
Fast sanity check -- run this first: `python smoke_test.py`

Confirms two things in a few seconds on a CPU, before you point train.py at
the (100GB) real dataset:

  1. The GNN and transformer taggers are, weight-for-weight, the same
     function. That's the point of this repo -- see README.md.
  2. The training pipeline (data -> model -> loss -> optimizer) actually
     works, on tiny synthetic jets.
"""
import time

import torch
import torch.nn.functional as F

from data import N_CLASSES, TRACK_FEATURES, make_synthetic_jets
from models import GNNJetTagger, TransformerJetTagger

# These tensors are tiny; on shared/HPC nodes torch's default thread count
# (often == all visible cores) adds far more overhead than it saves.
torch.set_num_threads(1)

MODEL_KWARGS = dict(n_features=len(TRACK_FEATURES), n_classes=N_CLASSES, dim=16, n_heads=2, n_layers=2)


def check_gnn_transformer_equivalence():
    torch.manual_seed(0)
    gnn = GNNJetTagger(**MODEL_KWARGS)
    transformer = TransformerJetTagger(**MODEL_KWARGS)
    transformer.load_state_dict(gnn.state_dict())  # identical architecture -> identical keys

    tracks = torch.randn(5, 7, len(TRACK_FEATURES))
    mask = torch.ones(5, 7, dtype=torch.bool)
    mask[0, 4:] = False  # one jet with only 4 real tracks, to exercise masking/padding

    with torch.no_grad():
        out_gnn = gnn(tracks, mask)
        out_transformer = transformer(tracks, mask)

    assert torch.allclose(out_gnn, out_transformer, atol=1e-6), "GNN and transformer outputs diverged!"
    print("OK: with the same weights, the GNN and the transformer give identical outputs.")
    print("    A fully-connected attention GNN *is* a transformer encoder.\n")


def train_briefly(model_cls, name: str, dataset, epochs: int = 5):
    torch.manual_seed(0)
    model = model_cls(**MODEL_KWARGS)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    tracks, mask, labels = dataset.tracks, dataset.mask, dataset.labels
    t0 = time.time()
    for _ in range(epochs):
        logits = model(tracks, mask)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    acc = (logits.argmax(-1) == labels).float().mean().item()
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"{name:>11}: loss {loss.item():.3f} -> train acc {acc:.2f} "
        f"in {time.time() - t0:.2f}s ({n_params:,} params)"
    )


def main():
    check_gnn_transformer_equivalence()

    print("Training both taggers on tiny synthetic jets (this should take well under a second)...")
    dataset = make_synthetic_jets(n_jets=300, max_tracks=8, seed=1)
    train_briefly(GNNJetTagger, "GNN", dataset)
    train_briefly(TransformerJetTagger, "Transformer", dataset)
    print("\nSmoke test passed. Next: python train.py --model transformer --data synthetic")


if __name__ == "__main__":
    main()
