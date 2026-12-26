"""UCI HAR loading and preprocessing.

Pipeline (all statistics fitted on TRAINING subjects only):
    raw (N,128,9) -> per-channel z-score -> non-overlapping mean-pool to (N,T,9)
                  -> PCA to (N,T,K) -> per-feature z-score
The official test set is loaded lazily by `load_har_test`, never by the training split loader.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

SIGNALS = ["body_acc_x", "body_acc_y", "body_acc_z",
           "body_gyro_x", "body_gyro_y", "body_gyro_z",
           "total_acc_x", "total_acc_y", "total_acc_z"]
CLASSES = ["walking", "upstairs", "downstairs", "sitting", "standing", "laying"]
RAW_STEPS = 128


def _load_split(root: Path, split: str):
    """Return X (N,128,9), y (N,) in 0..5, subjects (N,) for 'train' or 'test'."""
    sig_dir = root / split / "Inertial Signals"
    chans = []
    for s in SIGNALS:
        path = sig_dir / f"{s}_{split}.txt"
        if not path.is_file():
            raise FileNotFoundError(f"Missing inertial signal file: {path}")
        arr = np.loadtxt(path, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != RAW_STEPS:
            raise ValueError(f"{path}: expected (N,{RAW_STEPS}), got {arr.shape}")
        chans.append(arr)
    X = np.stack(chans, axis=-1)
    y = np.loadtxt(root / split / f"y_{split}.txt", dtype=np.int64) - 1
    subj = np.loadtxt(root / split / f"subject_{split}.txt", dtype=np.int64)
    if not (len(X) == len(y) == len(subj)):
        raise ValueError(f"{split}: X/y/subject length mismatch")
    if not np.array_equal(np.unique(y), np.arange(len(CLASSES))):
        raise ValueError(f"{split}: expected labels 0..5")
    return X, y, subj


def downsample(X: np.ndarray, n_steps: int) -> np.ndarray:
    """Mean-pool (N,T,C) into (N,n_steps,C); T must be divisible by n_steps."""
    n, t, c = X.shape
    if t % n_steps:
        raise ValueError(f"{t} steps not divisible by {n_steps}")
    return X.reshape(n, n_steps, t // n_steps, c).mean(axis=2)


class HARPreprocessor:
    """z-score -> temporal average pooling -> PCA -> z-score, fitted on training data only."""

    def __init__(self, n_steps: int = 16, n_features: int = 4, use_pca: bool = True):
        self.use_pca = use_pca
        self.n_steps = n_steps
        self.n_features = n_features if use_pca else len(SIGNALS)
        self.pca = PCA(n_components=n_features) if use_pca else None

    def fit(self, X_raw: np.ndarray) -> "HARPreprocessor":
        flat_raw = X_raw.reshape(-1, X_raw.shape[-1])
        self.mu, self.sd = flat_raw.mean(0), flat_raw.std(0)
        X = downsample((X_raw - self.mu) / self.sd, self.n_steps)
        Z = X.reshape(-1, X.shape[-1])
        if self.use_pca:
            Z = self.pca.fit_transform(Z)
        self.pmu, self.psd = Z.mean(0), Z.std(0)   # final per-feature z-score (PCA or raw channels)
        return self

    def transform(self, X_raw: np.ndarray) -> np.ndarray:
        X = downsample((X_raw - self.mu) / self.sd, self.n_steps)
        n, t, c = X.shape
        Z = X.reshape(-1, c)
        if self.use_pca:
            Z = self.pca.transform(Z)
        Z = (Z - self.pmu) / self.psd
        return Z.reshape(n, t, self.n_features).astype(np.float32)


@dataclass
class HARSplits:
    """Preprocessed train/validation partitions plus the fitted preprocessor."""
    X_train: np.ndarray
    y_train: np.ndarray
    s_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    s_val: np.ndarray
    preproc: HARPreprocessor


def load_har_splits(root, n_steps=16, n_features=4, val_size=0.2, split_seed=42, use_pca=True,
                    inner_split=None) -> HARSplits:
    """Subject-grouped train/val split of the official training set (no test access).

    inner_split = 0 or 1: the validation people are left out completely and 5 of the 16 training people (a different
    5 for each value) take their place, so that new ideas can be compared without using the validation people."""
    root = Path(root)
    X, y, subj = _load_split(root, "train")
    tr, va = next(GroupShuffleSplit(1, test_size=val_size, random_state=split_seed)
                  .split(X, y, groups=subj))
    if inner_split is not None:
        if inner_split not in (0, 1):
            raise ValueError("inner_split must be 0, 1 or null")
        people = np.random.default_rng(split_seed).permutation(np.unique(subj[tr]))
        select = np.isin(subj[tr], people[5 * inner_split:5 * inner_split + 5])
        tr, va = tr[~select], tr[select]
    if np.intersect1d(subj[tr], subj[va]).size:
        raise RuntimeError("Subject leakage between train and validation")
    pre = HARPreprocessor(n_steps, n_features, use_pca).fit(X[tr])
    return HARSplits(pre.transform(X[tr]), y[tr], subj[tr],
                     pre.transform(X[va]), y[va], subj[va], pre)


def load_har_test(root, preproc: HARPreprocessor):
    """Load and transform the official test set. Call only for final evaluation."""
    X, y, subj = _load_split(Path(root), "test")
    return preproc.transform(X), y, subj


def participant_balanced_sampler(subjects: np.ndarray, seed: int) -> WeightedRandomSampler:
    """Each participant gets equal aggregate sampling probability."""
    ids, inv, counts = np.unique(subjects, return_inverse=True, return_counts=True)
    w = 1.0 / counts[inv]
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(w), True, generator=g)


def make_loader(X, y, batch_size, sampler=None, shuffle=False, seed=0) -> DataLoader:
    """Wrap numpy arrays in a DataLoader (seeded shuffling, no worker processes)."""
    ds = TensorDataset(torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y, dtype=torch.long))
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, generator=gen,
                      shuffle=shuffle if sampler is None else False, num_workers=0)
