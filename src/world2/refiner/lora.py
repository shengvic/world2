"""Minimal LoRA for ``nn.Linear`` layers (the DiT attention projections).

Same maths as peft's ``LoraConfig(r, lora_alpha)`` on ``nn.Linear`` (``W x + (alpha / r) · B A x``,
``A`` Kaiming-uniform, ``B`` zero so the wrapped model starts exactly at the base model), written out
here so the refiner path is CPU-testable without peft and so the adapter parameters stay plain
fp32 master weights next to a frozen fp16 base (ADR-011).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r, self.scale = int(r), float(alpha) / float(r)
        dev = base.weight.device  # next to the (possibly GPU, fp16) base layer; fp32 masters
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        # the adapter runs at the activation dtype (fp16 under autocast); its parameters stay fp32
        a = self.lora_A.to(x.dtype)
        b = self.lora_B.to(x.dtype)
        return y + (x @ a.t() @ b.t()) * self.scale


def inject_lora(
    module: nn.Module, targets: Iterable[str] = ("to_q", "to_k", "to_v", "to_out.0"), r: int = 16, alpha: float = 16.0
) -> int:
    """Replace every ``nn.Linear`` whose qualified name ends with one of ``targets`` (diffusers'
    attention naming: ``blocks.N.attn1.to_q`` …) by a ``LoRALinear``. Returns the number of layers
    wrapped. Every other parameter of ``module`` is frozen."""
    targets = tuple(targets)
    for p in module.parameters():
        p.requires_grad_(False)
    n = 0
    for name, child in list(module.named_modules()):
        if not isinstance(child, nn.Linear) or isinstance(child, LoRALinear):
            continue
        if not any(name == t or name.endswith("." + t) for t in targets):
            continue
        parent_name, _, attr = name.rpartition(".")
        parent = module.get_submodule(parent_name) if parent_name else module
        setattr(parent, attr, LoRALinear(child, r=r, alpha=alpha))
        n += 1
    return n


def trainable_parameters(module: nn.Module) -> Iterator[nn.Parameter]:
    return (p for p in module.parameters() if p.requires_grad)


def lora_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    """Only the adapter (and any other trainable) tensors, for a small checkpoint."""
    return {k: v.detach().cpu() for k, v in module.state_dict().items() if "lora_" in k}
