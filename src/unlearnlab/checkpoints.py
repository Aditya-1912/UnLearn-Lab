"""Local trusted research states. Never load checkpoints from an export."""

import random
import time
import uuid
import numpy as np
import torch
from .common import checksum, read, save, space, digest, encode


def random_state():
    alg, keys, pos, gauss, cached = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(alg, keys.tolist(), pos, gauss, cached),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def restore(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


class Store:
    """A verified sidecar commits a version. Keep two recent versions and pinned boundaries."""

    def __init__(self, path, key):
        self.path = path
        path.mkdir(parents=True, exist_ok=True)
        self.key = key
        save(path / "identity.json", {"key": key}, immutable=True)

    def versions(self, epoch=None):
        for meta in sorted(self.path.glob("v*.json"), reverse=True):
            try:
                info = read(meta)
                if info["key"] != self.key or (epoch is not None and info["epoch"] != epoch):
                    continue
                if digest(encode(info["stats"])) != info["stats_hash"]:
                    continue
                path = meta.with_suffix(".pt")
                if checksum(path) == info["sha256"]:
                    yield path, info
            except (KeyError, OSError, ValueError, TypeError):
                continue

    def load(self, epoch=None):
        for path, info in self.versions(epoch):
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state["key"] == self.key and state["epoch"] == info["epoch"]:
                return state, info["stats"]
        if epoch is not None:
            raise ValueError(f"Missing or corrupt boundary {epoch}")
        return None, None

    def write(self, state, stats, pin=False):
        t = time.perf_counter()
        epoch = state["epoch"]
        space(self.path, sum(v.numel() * v.element_size() for v in state["model"].values()) * 3)
        path = self.path / f"v{epoch:05d}-{time.time_ns()}-{uuid.uuid4().hex}.pt"
        torch.save(dict(state, key=self.key), path)
        sha = checksum(path)
        if sha != checksum(path):
            raise IOError("Unstable checkpoint")
        stats["checkpoint_s"] += time.perf_counter() - t
        stats["bytes_written"] += path.stat().st_size
        save(
            path.with_suffix(".json"),
            dict(
                key=self.key,
                epoch=epoch,
                sha256=sha,
                pin=pin,
                stats=stats,
                stats_hash=digest(encode(stats)),
            ),
            immutable=True,
        )
        # Only prune older recovery files after committing a verified successor.
        for old in sorted(self.path.glob("v*.json"), reverse=True)[2:]:
            try:
                if read(old)["pin"] is False:
                    old.with_suffix(".pt").unlink(missing_ok=True)
                    old.unlink()
            except (KeyError, ValueError):
                continue
