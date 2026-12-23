import random
import time
import numpy as np
import torch
from .models import model
from .checkpoints import Store, random_state, restore
from .common import digest, encode
from .unlearning import objective, Output


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def clock(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    return time.perf_counter()


def blank():
    return dict(
        training_s=0.0,
        checkpoint_s=0.0,
        setup_s=0.0,
        steps=0,
        examples=0,
        max_grad=0.0,
        bytes_written=0,
        peak_gpu_bytes=None,
        learning_rates=[],
    )


def seconds(stats):
    return sum(stats[k] for k in ("training_s", "checkpoint_s", "setup_s"))


class Trainer:
    def __init__(self, images, plan, cfg, arch, lr, epochs, path, identity):
        self.images = images
        self.device = images.device
        self.plan = plan
        self.cfg = cfg
        self.arch = arch
        self.lr = lr
        self.epochs = epochs
        self.path = path
        self.identity = identity

    def store(self, name, job, shard=None):
        key = digest(
            encode(
                [
                    self.identity,
                    self.arch,
                    self.lr,
                    self.epochs,
                    name,
                    job.seed,
                    job.method,
                    job.request,
                    job.recipe,
                    shard,
                    digest(job.retain.tobytes()),
                    digest(job.forget.tobytes()),
                ]
            )
        )
        return Store(self.path / name, key)

    def fit(self, name, job, shard=None, boundary=None, pin=False, stop=None):
        """One training path for base, reference, update and cumulative shard stages."""
        t = clock(self.device)
        cfg = self.cfg
        update = job.method in ("finetune", "ascent")
        stream = job.seed * 1000 + (0 if shard is None else shard + 1)
        seed_all(stream)
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        per_slice = cfg["slice_epochs"][self.arch]
        epochs = per_slice * cfg["slices"] if shard is not None else self.epochs
        steps = job.recipe.get("steps") if update else None
        pool = job.forget if job.method == "ascent" else job.retain
        if steps:
            epochs = (steps - 1) // int(np.ceil(len(pool) / cfg["batch"])) + 1
        store = self.store(name, job, shard)
        prev, stats = store.recover(per_slice) if pin else store.load()
        if prev is not None and prev["epoch"] == epochs:
            return Output(prev["model"], stats, {"key": store.key, "cached": True})
        if prev is None and boundary is not None:
            prev = boundary()
        stats = stats or blank()
        net = model(self.arch)
        if update:
            net.load_state_dict(job.start)
        net.to(self.device)
        origin = (
            {k: v.to(self.device) for k, v in job.start.items()} if job.method == "ascent" else None
        )
        optimizer = torch.optim.SGD(
            net.parameters(),
            lr=job.recipe.get("lr", self.lr),
            momentum=cfg["momentum"],
            weight_decay=cfg["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        start = 0
        if prev is not None:
            start = prev["epoch"]
            net.load_state_dict(prev["model"])
            optimizer.load_state_dict(prev["optimizer"])
            scheduler.load_state_dict(prev["scheduler"])
            scaler.load_state_dict(prev["scaler"])
            restore(prev["rng"])
            if prev["sampler"] != [stream, start]:
                raise ValueError("Sampler mismatch")

        def snapshot(epoch):
            return dict(
                model=net.state_dict(),
                optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(),
                scaler=scaler.state_dict(),
                epoch=epoch,
                rng=random_state(),
                sampler=[stream, epoch],
            )

        stats["setup_s"] += clock(self.device) - t
        if prev is None and pin:
            store.write(snapshot(0), stats, True)
        for epoch in range(start, epochs):
            tick = clock(self.device)
            ids = pool
            if shard is not None:
                ids = pool[
                    (self.plan.shard[pool] == shard) & (self.plan.slice[pool] <= epoch // per_slice)
                ]
            if not len(ids):
                raise ValueError("Empty training prefix")
            order = np.random.default_rng([711, stream, epoch]).permutation(ids)
            gen = torch.Generator(device=self.device).manual_seed(87000000 + stream * 10000 + epoch)
            stats["learning_rates"].append(float(optimizer.param_groups[0]["lr"]))
            norms = []
            for i in range(0, len(order), cfg["batch"]):
                batch = order[i : i + cfg["batch"]]
                x, y = self.images.batch(batch, gen)
                optimizer.zero_grad(set_to_none=True)
                loss = objective(job.method, net, x, y, origin, job.recipe.get("penalty", 0))
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    net.parameters(), float("inf"), error_if_nonfinite=True
                )
                norms.append(norm.detach())
                optimizer.step()
                stats["examples"] += len(batch)
                stats["steps"] += 1
                if steps and stats["steps"] >= steps:
                    break
            scheduler.step()
            stats["max_grad"] = max(stats["max_grad"], float(torch.stack(norms).max()))
            if not torch.isfinite(
                torch.stack([p.detach().abs().amax() for p in net.parameters()])
            ).all():
                raise FloatingPointError("Non-finite parameters")
            if self.device == "cuda":
                stats["peak_gpu_bytes"] = max(
                    stats["peak_gpu_bytes"] or 0, torch.cuda.max_memory_allocated()
                )
            stats["training_s"] += clock(self.device) - tick
            store.write(snapshot(epoch + 1), stats, pin and (epoch + 1) % per_slice == 0)
            if stop == epoch + 1:
                break
        return Output(
            {k: v.detach().cpu() for k, v in net.state_dict().items()},
            stats,
            {"key": store.key, "cached": False},
        )

    @torch.inference_mode()
    def predict(self, states, ids):
        t = clock(self.device)
        net = model(self.arch).to(self.device).eval()
        total = None
        for state in states:
            net.load_state_dict(state)
            chunks = []
            for i in range(0, len(ids), 256):
                x, _ = self.images.batch(ids[i : i + 256])
                chunks.append(net(x).softmax(-1))
            probs = torch.cat(chunks).cpu().numpy().astype(float)
            if not np.isfinite(probs).all():
                raise FloatingPointError("Invalid probabilities")
            total = probs if total is None else total + probs
        return total / len(states), clock(self.device) - t
