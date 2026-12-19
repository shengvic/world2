"""Trace the first step after a shared gsplat checkpoint, in three isolated processes.

Run against the pinned capture and code. Stop at 2,200 without changing the 7,000-step
schedule. This is a diagnostic, never ADR-023 quality evidence. Only hashes and counts
leave the temporary workspaces. The CUDA replay discards its results.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
from itertools import combinations
from pathlib import Path
from typing import Any

from world2.common.io import load_json, save_json_strict, sha256_file

SCENE = "living_room"
ROLES = ("continuous", "restart-a", "restart-b")
INTERRUPT = 2000
LAST = 2200


def fingerprint(tensor: Any) -> str:
    return hashlib.sha256(tensor.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def loss_replay(rgb: Any, target: Any, weight: float, *, deterministic: bool) -> dict[str, Any]:
    """Run the same loss graph twice. Compare both sides of each SSIM convolution."""
    from unittest.mock import patch

    import torch
    import torch.nn.functional as F

    from world2.recon.losses import photometric_loss

    image = rgb.detach().requires_grad_()
    conv = F.conv2d
    calls: list[tuple[int, str, str]] = []
    index = 0

    def observed(*args: Any, **kwargs: Any) -> Any:
        nonlocal index
        index += 1
        number = index
        y = conv(*args, **kwargs)

        def hook(inputs: Any, outputs: Any) -> None:
            calls.append((number, fingerprint(outputs[0]), fingerprint(inputs[0])))

        if y.requires_grad:
            y.grad_fn.register_hook(hook)
        return y

    with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=deterministic):
        with patch.object(F, "conv2d", observed):
            loss = photometric_loss(image, target, weight)
        first = torch.autograd.grad(loss, image, retain_graph=True)[0]
        split = len(calls)
        second = torch.autograd.grad(loss, image)[0]
    if index != 5 or split != 3 or [x[0] for x in calls[:split]] != [x[0] for x in calls[split:]]:
        raise ValueError("unexpected SSIM graph")
    return {
        "convolutions": [
            {"conv": a[0], "same_incoming_gradient": a[1] == b[1], "same_returned_gradient": a[2] == b[2]}
            for a, b in zip(calls[:split], calls[split:], strict=True)
        ],
        "rgb_grad_different": int((first != second).sum()),
        "max_abs": float((first - second).abs().max()),
    }


def worker(role: str, temp: Path, out: Path) -> None:
    import gsplat
    import torch
    from gsplat.cuda import _wrapper
    from gsplat.strategy import MCMCStrategy, ops

    from world2.common.budget import TimeBudget
    from world2.common.paths import Workspace
    from world2.recon import train
    from world2.recon.dataset import ColmapDataset
    from world2.stages import load_stage_config, run

    workspace = Workspace(temp / role)
    prefix = temp / "prefix"
    step = 0 if role == ROLES[0] else INTERRUPT
    if step:
        dest = workspace.stage_dir("recon", SCENE) / "run"
        shutil.copytree(prefix, dest)
        if sha256_file(dest / "ckpt_latest.pt") != sha256_file(prefix / "ckpt_latest.pt"):
            raise ValueError("restart bytes differ")

    trace: list[dict[str, Any]] = []
    replays: dict[str, dict[str, Any]] = {}
    losses: list[float] = []

    def mark(name: str, *tensors: Any) -> None:
        if step == INTERRUPT + 1:
            trace.append({"operation": name, "hashes": [fingerprint(t) for t in tensors if t is not None]})

    save = train._save_ckpt

    def save_prefix(*args: Any, **kwargs: Any) -> None:
        save(*args, **kwargs)
        if args[2] == INTERRUPT:
            shutil.copytree(args[0], prefix)

    train._save_ckpt = save_prefix
    get = ColmapDataset.__getitem__

    def image(ds: Any, index: int) -> Any:
        nonlocal step
        step += 1
        item = get(ds, index)
        mark(f"image/{item.camera.name}", item.image)
        return item

    ColmapDataset.__getitem__ = image
    cfg = load_stage_config("recon", SCENE)
    ordered = cfg.get("ordered_gradients", False)
    if ordered:
        from world2.recon import ordered as module

        raster = module.ordered_rasterization
    else:
        raster = gsplat.rasterization

    def render(*args: Any, **kwargs: Any) -> Any:
        if step == INTERRUPT + 1:
            mark("params/camera", *args[:7])
            mark("rng", torch.get_rng_state(), *torch.cuda.get_rng_state_all())
        return raster(*args, **kwargs)

    if ordered:
        module.ordered_rasterization = render
    else:
        gsplat.rasterization = render
    photo = train.photometric_loss

    def observed_loss(rgb: Any, target: Any, weight: float) -> Any:
        if step != INTERRUPT + 1:
            return photo(rgb, target, weight)
        from unittest.mock import patch

        import torch.nn.functional as F

        for flag in (False, True):
            replays[f"cudnn_deterministic_{flag}"] = loss_replay(rgb, target, weight, deterministic=flag)
        conv = F.conv2d
        names = iter(("x", "y", "xx", "yy", "xy"))

        def observed(*args: Any, **kwargs: Any) -> Any:
            name = f"ssim/conv_{next(names)}"
            y = conv(*args, **kwargs)
            mark(name, args[0], args[1], y)

            def hook(inputs: Any, outputs: Any) -> None:
                mark(name + "/backward_in", outputs[0])
                mark(name + "/backward_out", inputs[0])

            if y.requires_grad:
                y.grad_fn.register_hook(hook)
            return y

        with patch.object(F, "conv2d", observed):
            return photo(rgb, target, weight)

    train.photometric_loss = observed_loss
    cuda = _wrapper._make_lazy_cuda_func

    def instrument(name: str) -> Any:
        op = cuda(name)
        if step != INTERRUPT + 1 or name not in ("rasterize_to_pixels_3dgs_fwd", "rasterize_to_pixels_3dgs_bwd"):
            return op

        def observed(*args: Any, **kwargs: Any) -> Any:
            # Projection leaves culled elements unspecified. Only intersecting Gaussians are read.
            active = args[10].long().unique()
            mark("projected/active", *(x.flatten(0, 1)[active] for x in args[:4]))
            mark("tiles", *args[9:11])
            if name.endswith("bwd"):
                mark("backward.alpha/last/grad_rgb/grad_alpha", *args[11:15])
            result = op(*args, **kwargs)
            mark(name, *result)
            if name.endswith("bwd"):
                again = op(*args, **kwargs)
                for key, a, b in zip(("xy", "conic", "color", "opacity"), result[1:], again[1:], strict=True):
                    replays[key] = {
                        "different": int((a != b).sum()),
                        "total": a.numel(),
                        "max_abs": float((a - b).abs().max()),
                    }
            return result

        return observed

    _wrapper._make_lazy_cuda_func = instrument
    backward = torch.Tensor.backward

    def observed_backward(loss: Any, *args: Any, **kwargs: Any) -> Any:
        if step > INTERRUPT:
            losses.append(float(loss.detach()))
            mark("loss", loss)
        return backward(loss, *args, **kwargs)

    torch.Tensor.backward = observed_backward
    adam = torch.optim.Adam.step

    def update(optimizer: Any, *args: Any, **kwargs: Any) -> Any:
        group = optimizer.param_groups[0]
        p = group["params"][0]
        mark(f"gradient/{group['name']}", p.grad)
        result = adam(optimizer, *args, **kwargs)
        mark(f"adam/{group['name']}", p)
        return result

    torch.optim.Adam.step = update
    sample = ops._multinomial_sample

    def draw(*args: Any, **kwargs: Any) -> Any:
        if step == INTERRUPT + 1:
            mark("sampling/weights/rng", args[0], torch.get_rng_state(), *torch.cuda.get_rng_state_all())
            if not ordered:
                # fork_rng restores both streams before the real draw and each replay.
                draws = []
                for _ in range(8):
                    with torch.random.fork_rng():
                        draws.append(sample(*args, **kwargs))
                replays[f"sampling_{len(trace)}"] = {
                    "draws": len(draws),
                    "samples": draws[0].numel(),
                    "different_indices": [int((x != draws[0]).sum()) for x in draws[1:]],
                }
        indices = sample(*args, **kwargs)
        mark("multinomial", indices)
        return indices

    ops._multinomial_sample = draw
    post = MCMCStrategy.step_post_backward

    class EndOfProbeError(Exception):
        pass

    def strategy(self: Any, params: Any, *args: Any, **kwargs: Any) -> None:
        post(self, params, *args, **kwargs)
        mark("mcmc", *params.values())
        if step == LAST:
            raise EndOfProbeError

    MCMCStrategy.step_post_backward = strategy
    if cfg["max_steps"] != 7000 or INTERRUPT % cfg["checkpoint_every"]:
        raise ValueError("expected the f1214 schedule")
    try:
        run("recon", SCENE, cfg, workspace, TimeBudget.unlimited())
    except EndOfProbeError:
        if len(losses) != LAST - INTERRUPT or not replays:
            raise ValueError("incomplete trace") from None
        save_json_strict(out / f"{role}.json", {"trace": trace, "replays": replays, "losses": losses})
        return
    raise ValueError("diagnostic did not stop")


def compare(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    rows = list(zip(left["trace"], right["trace"], strict=True))
    if any(a["operation"] != b["operation"] for a, b in rows):
        raise ValueError("inconsistent operations or views")
    changed = [a["operation"] for a, b in rows if a != b]
    losses = zip(left["losses"], right["losses"], strict=True)
    return {
        "first_different_operation": changed[0] if changed else None,
        "different_operations": changed,
        "first_different_loss_step": next((i for i, (a, b) in enumerate(losses, INTERRUPT + 1) if a != b), None),
    }


def main(out: Path) -> None:
    out.mkdir()
    with tempfile.TemporaryDirectory() as folder:
        temp = Path(folder)
        for role in ROLES:
            subprocess.run([sys.executable, __file__, str(out), "--role", role, "--temp", str(temp)], check=True)
        traces = {role: load_json(out / f"{role}.json") for role in ROLES}
        result = {
            "diagnostic_only": True,
            "shared_prefix_sha256": sha256_file(temp / "prefix/ckpt_latest.pt"),
            "pairs": {f"{a}/{b}": compare(traces[a], traces[b]) for a, b in combinations(ROLES, 2)},
            "same_input_replay": {key: data["replays"] for key, data in traces.items()},
        }
        save_json_strict(out / "diagnosis.json", result)
        print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--role", choices=ROLES)
    parser.add_argument("--temp", type=Path)
    args = parser.parse_args()
    if args.role:
        worker(args.role, args.temp, args.out)
    else:
        main(args.out.resolve())
