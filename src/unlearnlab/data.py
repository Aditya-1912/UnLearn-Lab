"""IDs inside the engine are offsets into concatenated official train and test."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from .common import digest, encode, checksum

ARCHIVE = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"


def partition(train, forget):
    train = np.asarray(train)
    forget = np.asarray(forget)
    if (
        not len(forget)
        or forget.dtype.kind not in "iu"
        or forget.ndim != 1
        or len(np.unique(forget)) != len(forget)
        or not np.isin(forget, train).all()
    ):
        raise ValueError("Deletion IDs must be unique training indices")
    keep = np.setdiff1d(train, forget)
    if not len(keep) or not np.array_equal(np.sort(np.r_[keep, forget]), np.sort(train)):
        raise ValueError("Invalid reconstruction")
    return keep


def draw(pool, n, seed):
    return np.sort(np.random.default_rng(seed).choice(pool, n, replace=False))


@dataclass
class Plan:
    labels: np.ndarray
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    shard: np.ndarray
    slice: np.ndarray
    requests: dict
    smoke: bool

    def ids(self, rows):
        return [f"{self.split[i]}:{i if i < self.test[0] else i - self.test[0]}" for i in rows]

    @property
    def split(self):
        return self._split

    def request_id(self, name):
        return digest(encode(self.ids(self.requests[name])))

    def manifest(self):
        return {
            "dataset": "synthetic-v1" if self.smoke else "cifar10-python:" + ARCHIVE,
            "columns": ["id", "label", "shard", "slice"],
            "rows": [
                [key, int(y), int(sh), int(sl)]
                for key, y, sh, sl in zip(
                    self.ids(range(len(self.labels))), self.labels, self.shard, self.slice
                )
            ],
            "requests": {k: self.ids(v) for k, v in self.requests.items()},
        }


def make_plan(labels, cfg, smoke=False):
    labels = np.asarray(labels, dtype=np.int64)
    n, v, t = (400, 100, 150) if smoke else (50000, 5000, 10000)
    if (
        len(labels) != n + t
        or not np.all(np.bincount(labels[:n], minlength=10) == n // 10)
        or not np.all(np.bincount(labels[n:], minlength=10) == t // 10)
    ):
        raise ValueError("Unexpected class counts")
    train, val = map(
        np.sort,
        train_test_split(
            np.arange(n), test_size=v, random_state=cfg["split_seed"], stratify=labels[:n]
        ),
    )
    test = np.arange(n, n + t)
    if not np.array_equal(np.sort(np.r_[train, val, test]), np.arange(n + t)):
        raise ValueError("Split leakage")
    shard = np.full(n + t, -1)
    sl = shard.copy()
    rng = np.random.default_rng(cfg["assignment_seed"])
    for y in range(10):
        ix = rng.permutation(train[labels[train] == y])
        shard[ix] = np.arange(len(ix)) % cfg["shards"]
        sl[ix] = (np.arange(len(ix)) // cfg["shards"]) % cfg["slices"]
    seeds = cfg["requests"]
    k = len(train) // 20
    primary = draw(train, k, seeds["random5"])
    requests = dict(
        random5=primary, development=draw(partition(train, primary), k, seeds["development"])
    )
    requests.update({f"probe{x}": draw(train, x, seeds["probes"] + x) for x in cfg["probes"]})
    for ids in requests.values():
        partition(train, ids)
    plan = Plan(labels, train, val, test, shard, sl, requests, smoke)
    plan._split = np.full(n + t, "train", dtype="U5")
    plan._split[val] = "val"
    plan._split[test] = "test"
    return plan


def dataset(root, cfg, smoke=False):
    if smoke:
        rng = np.random.default_rng(186)
        return rng.integers(0, 256, (550, 32, 32, 3), dtype=np.uint8), make_plan(
            np.arange(550) % 10, cfg, True
        )
    from torchvision.datasets import CIFAR10
    from torchvision.datasets.utils import download_url, extract_archive

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    archive = root / CIFAR10.filename
    if not archive.exists():
        download_url(
            "https://cave.cs.toronto.edu/kriz/" + archive.name,
            str(root),
            archive.name,
            CIFAR10.tgz_md5,
        )
    if checksum(archive) != ARCHIVE:
        raise ValueError("Unverified CIFAR-10 archive")
    if not (root / CIFAR10.base_folder / "data_batch_1").exists():
        extract_archive(str(archive), str(root))
    parts = [CIFAR10(str(root), train=train, download=False) for train in (True, False)]
    return np.concatenate([x.data for x in parts]), make_plan(
        parts[0].targets + parts[1].targets, cfg
    )
