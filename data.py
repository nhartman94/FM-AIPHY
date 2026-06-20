"""
Particle-level inputs for jet flavour classification.

Two sources, same shape out the other end -- (tracks, mask, label) -- so the
models never need to know which one they're looking at:

  - `make_synthetic_jets`: dependency-free toy data for fast smoke-testing.
  - `load_real_jets`: the real ATLAS Open Data jet-flavour-tagging dataset
    ("JetSet"), https://opendata.cern.ch/record/93940. Variable names follow
    that dataset's HDF5 schema (see the linked record's GitLab docs).
"""
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

N_CLASSES = 3
CLASS_NAMES = ("light", "charm", "bottom")

# A subset of the real dataset's per-track fields: kinematics plus the
# impact-parameter variables that are the actual physical b-tagging signal
# (tracks from a displaced b-hadron decay don't point back to the primary
# vertex, giving them non-zero d0/z0).
TRACK_FEATURES = [
    "pt",
    "theta",
    "qOverP",
    "d0",
    "d0Uncertainty",
    "z0SinTheta",
    "z0SinThetaUncertainty",
    "lifetimeSignedD0Significance",
    "lifetimeSignedZ0SinThetaSignificance",
]


class JetDataset(Dataset):
    def __init__(self, tracks: np.ndarray, mask: np.ndarray, labels: np.ndarray):
        self.tracks = torch.as_tensor(tracks, dtype=torch.float32)
        self.mask = torch.as_tensor(mask, dtype=torch.bool)
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx):
        return self.tracks[idx], self.mask[idx], self.labels[idx]


def _standardize(feats: np.ndarray, mask: np.ndarray) -> np.ndarray:
    valid = feats[mask]
    mean = valid.mean(axis=0)
    std = valid.std(axis=0) + 1e-6
    return (feats - mean) / std


def make_synthetic_jets(n_jets: int, max_tracks: int = 15, seed: int = 0) -> JetDataset:
    """
    Toy jets with the same (tracks, mask, label) shape as the real dataset.

    Heavier-flavour jets get more tracks and a larger displaced-vertex-like
    offset in the impact-parameter features -- a cartoon of why b-jets are
    identifiable in real data, just enough signal for a smoke test to learn.
    """
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, N_CLASSES, size=n_jets)

    n_features = len(TRACK_FEATURES)
    tracks = np.zeros((n_jets, max_tracks, n_features), dtype=np.float32)
    mask = np.zeros((n_jets, max_tracks), dtype=bool)

    track_lambda = {0: 4.0, 1: 6.0, 2: 8.0}
    displacement_scale = {0: 0.02, 1: 0.08, 2: 0.20}

    for i, y in enumerate(labels):
        n_tracks = int(np.clip(rng.poisson(track_lambda[y]), 1, max_tracks))
        mask[i, :n_tracks] = True

        pt = rng.lognormal(mean=1.0, sigma=0.5, size=n_tracks)
        theta = rng.normal(loc=np.pi / 2, scale=0.5, size=n_tracks)
        q_over_p = rng.normal(scale=1.0, size=n_tracks)

        scale = displacement_scale[y]
        d0 = rng.normal(scale=scale, size=n_tracks)
        d0_unc = np.full(n_tracks, 0.01)
        z0 = rng.normal(scale=scale, size=n_tracks)
        z0_unc = np.full(n_tracks, 0.01)

        feats = np.stack(
            [pt, theta, q_over_p, d0, d0_unc, z0, z0_unc, d0 / d0_unc, z0 / z0_unc],
            axis=-1,
        )
        tracks[i, :n_tracks] = feats

    tracks = _standardize(tracks, mask)
    return JetDataset(tracks, mask, labels)


def load_real_jets(path: str, max_jets: Optional[int] = None, max_tracks: int = 40) -> JetDataset:
    """
    Load the ATLAS Open Data 'JetSet' HDF5 file.

    https://opendata.cern.ch/record/93940 -- download one of the released
    files (e.g. the "small" split) and pass its path here. Tau-jets
    (HadronConeExclTruthLabelID == 15) are dropped to keep this a 3-class
    light/charm/bottom problem.
    """
    import h5py

    with h5py.File(path, "r") as f:
        jets = f["jets"][:max_jets]
        tracks = f["tracks"][:max_jets, :max_tracks]

    pdg = jets["HadronConeExclTruthLabelID"]
    keep = np.isin(pdg, [0, 4, 5])
    tracks, pdg = tracks[keep], pdg[keep]

    label_lut = np.zeros(16, dtype=np.int64)
    label_lut[4] = 1  # charm
    label_lut[5] = 2  # bottom
    labels = label_lut[pdg]

    mask = tracks["valid"]
    feats = np.stack([tracks[name] for name in TRACK_FEATURES], axis=-1).astype(np.float32)
    feats = np.nan_to_num(feats)

    has_tracks = mask.any(axis=1)
    feats, mask, labels = feats[has_tracks], mask[has_tracks], labels[has_tracks]

    feats = _standardize(feats, mask)
    return JetDataset(feats, mask, labels)
