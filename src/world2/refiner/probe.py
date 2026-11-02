"""T4 feasibility probe for the optional proxy-conditioned video refiner (ADR-002 gate).

Measures peak memory and seconds/step of one LoRA training step on a small video DiT
(Wan2.1-T2V-1.3B by default) at 16×256×256 fp16 with gradient checkpointing. Go/no-go:
``peak_gb < 14`` and ``s_per_step < 8``. Writes probe.json. Runs only with CUDA + diffusers.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch

from world2.common.budget import TimeBudget
from world2.common.io import save_json


def run_probe(out_dir: Path, cfg: dict[str, Any], budget: TimeBudget | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "model": cfg.get("model", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"),
        "frames": int(cfg.get("frames", 16)),
        "size": int(cfg.get("size", 256)),
        "go": False,
    }
    if not torch.cuda.is_available():
        result["status"] = "skipped: no CUDA"
        save_json(out_dir / "probe.json", result)
        return {"complete": True, **result}
    try:
        from diffusers import WanTransformer3DModel  # type: ignore[import-not-found]
        from peft import LoraConfig, get_peft_model  # type: ignore[import-not-found]

        dev = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats()
        tr = WanTransformer3DModel.from_pretrained(
            result["model"], subfolder="transformer", torch_dtype=torch.float16
        ).to(dev)
        tr.enable_gradient_checkpointing()
        lora = LoraConfig(
            r=int(cfg.get("rank", 16)), lora_alpha=16, target_modules=["to_q", "to_k", "to_v", "to_out.0"]
        )
        model = get_peft_model(tr, lora)
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()  # fp32 master weights for the LoRA params
        f, s = result["frames"], result["size"]
        lat_f, lat_s = f // 4 + 1, s // 8
        in_ch = int(getattr(tr.config, "in_channels", 16))
        x = torch.randn(1, in_ch, lat_f, lat_s, lat_s, device=dev, dtype=torch.float16)
        t = torch.tensor([500], device=dev)
        text_dim = int(getattr(tr.config, "text_dim", 4096))
        ctx = torch.randn(1, 512, text_dim, device=dev, dtype=torch.float16)  # fixed prompt embedding stand-in
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        times = []
        n_steps = int(cfg.get("steps", 3))
        for _ in range(n_steps):
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(hidden_states=x, timestep=t, encoder_hidden_states=ctx, return_dict=False)[0]
                loss = out.float().pow(2).mean()
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            times.append(time.time() - t0)
        result.update(
            {
                "status": "ok",
                "s_per_step": float(sum(times[1:]) / max(len(times) - 1, 1)),
                "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
                "n_trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            }
        )
        result["go"] = result["peak_gb"] < float(cfg.get("max_gb", 14.0)) and result["s_per_step"] < float(
            cfg.get("max_s_per_step", 8.0)
        )
    except Exception as e:
        result["status"] = f"failed: {e!r}"[:800]
    save_json(out_dir / "probe.json", result)
    return {"complete": True, **{k: v for k, v in result.items() if k != "trace"}}
