"""GaussianSet: the splat container shared by recon, proxy, render and eval.

Conventions: quaternions ``wxyz``; ``scales_log`` = log of per-axis std; ``opacities_logit``;
``sh0`` (N,1,3) and ``shN`` (N,K,3) spherical-harmonic colour coefficients (K = (deg+1)^2 - 1);
``object_ids`` int64 with ``-1`` = background. Stored as ``.pt`` (torch) or standard 3DGS ``.ply``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from world2.common.io import load_torch, save_torch

SH_C0 = 0.28209479177387814
WORLD_SH_FRAME = "world2.world-sh/1"


def quat_normalize_t(q: torch.Tensor) -> torch.Tensor:
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def quat_to_rotmat_t(q: torch.Tensor) -> torch.Tensor:
    q = quat_normalize_t(q)
    w, x, y, z = q.unbind(-1)
    R = torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    )
    return R.reshape(q.shape[:-1] + (3, 3))


def quat_mul_t(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def rotmat_to_quat_t(R: torch.Tensor) -> torch.Tensor:
    """(3,3) → (4,) wxyz."""
    from world2.common.se3 import rotmat_to_quat

    return torch.as_tensor(rotmat_to_quat(R.detach().cpu().numpy()), dtype=torch.float32)


@dataclass
class GaussianSet:
    means: torch.Tensor
    quats: torch.Tensor
    scales_log: torch.Tensor
    opacities_logit: torch.Tensor
    sh0: torch.Tensor
    shN: torch.Tensor
    object_ids: torch.Tensor
    meta: dict[str, Any] = field(default_factory=dict)

    # ---- basics -----------------------------------------------------------------------------
    def __post_init__(self) -> None:
        n = self.means.shape[0]
        if self.shN.ndim == 2:  # (N,0)
            self.shN = self.shN.reshape(n, 0, 3)
        assert self.quats.shape == (n, 4), self.quats.shape
        assert self.scales_log.shape == (n, 3)
        assert self.opacities_logit.shape == (n,)
        assert self.sh0.shape == (n, 1, 3), self.sh0.shape
        assert self.object_ids.shape == (n,)

    def __len__(self) -> int:
        return int(self.means.shape[0])

    @property
    def device(self) -> torch.device:
        return self.means.device

    @property
    def sh_degree(self) -> int:
        k = int(self.shN.shape[1])
        return int(round((k + 1) ** 0.5)) - 1

    @property
    def scales(self) -> torch.Tensor:
        return torch.exp(self.scales_log)

    @property
    def opacities(self) -> torch.Tensor:
        return torch.sigmoid(self.opacities_logit)

    def colors_rgb(self) -> torch.Tensor:
        return (SH_C0 * self.sh0[:, 0, :] + 0.5).clamp(0.0, 1.0)

    def tensors(self) -> dict[str, torch.Tensor]:
        return {
            "means": self.means,
            "quats": self.quats,
            "scales_log": self.scales_log,
            "opacities_logit": self.opacities_logit,
            "sh0": self.sh0,
            "shN": self.shN,
            "object_ids": self.object_ids,
        }

    def to(self, device: torch.device | str) -> GaussianSet:
        return GaussianSet(**{k: v.to(device) for k, v in self.tensors().items()}, meta=dict(self.meta))

    def detach(self) -> GaussianSet:
        return GaussianSet(**{k: v.detach() for k, v in self.tensors().items()}, meta=dict(self.meta))

    def clone(self) -> GaussianSet:
        return GaussianSet(**{k: v.detach().clone() for k, v in self.tensors().items()}, meta=dict(self.meta))

    def subset(self, index: torch.Tensor | np.ndarray) -> GaussianSet:
        idx = torch.as_tensor(np.asarray(index) if isinstance(index, np.ndarray) else index, device=self.device)
        return GaussianSet(**{k: v[idx] for k, v in self.tensors().items()}, meta=dict(self.meta))

    def by_object(self, object_id: int) -> GaussianSet:
        return self.subset(self.object_ids == object_id)

    def aligned_to_world(self, T: np.ndarray) -> GaussianSet:
        """Bake a reconstruction into a versioned proxy. Only call on the original recon output."""
        if "sh_frame" in self.meta:
            raise ValueError("splat set already has a colour frame; align the original reconstruction")
        result = self.transformed(T)
        result.meta["sh_frame"] = WORLD_SH_FRAME
        return result

    def transformed(self, T: np.ndarray | torch.Tensor, *, rotate_sh: bool = True) -> GaussianSet:
        """Re-express the geometry and colour in a new coordinate frame (world ← local).

        Pass rotate_sh=False for object motion under the existing world-fixed lighting convention.
        """
        Tt = torch.as_tensor(
            np.asarray(T) if not isinstance(T, torch.Tensor) else T, dtype=torch.float32, device=self.device
        )
        A = Tt[:3, :3]
        t = Tt[:3, 3]
        s = float(torch.det(A.double()).abs().pow(1.0 / 3.0))
        if not np.isfinite(s) or s <= 0:
            raise ValueError("expected a proper similarity with positive scale")
        R = A / s
        shN = self.shN
        if rotate_sh:
            from world2.recon.sh import rotate_sh_bands

            rotation = R.detach().cpu().double().numpy()
            if np.linalg.det(rotation) <= 0 or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
                raise ValueError("expected a proper similarity, without reflection or shear")
            shN = rotate_sh_bands(shN, rotation)
        qR = rotmat_to_quat_t(R).to(self.device)
        means = self.means @ A.T + t
        quats = quat_mul_t(qR.expand_as(self.quats), self.quats)
        scales_log = self.scales_log + float(np.log(s)) if abs(s - 1.0) > 1e-6 else self.scales_log
        return GaussianSet(
            means, quats, scales_log, self.opacities_logit, self.sh0, shN, self.object_ids, dict(self.meta)
        )

    @staticmethod
    def concat(sets: Sequence[GaussianSet]) -> GaussianSet:
        sets = [s for s in sets if len(s) > 0]
        if not sets:
            raise ValueError("concat: no Gaussians")
        kmax = max(int(s.shN.shape[1]) for s in sets)
        dev = sets[0].device
        parts: dict[str, list[torch.Tensor]] = {k: [] for k in sets[0].tensors()}
        for s in sets:
            s = s.to(dev)
            for k, v in s.tensors().items():
                if k == "shN" and v.shape[1] < kmax:
                    v = torch.cat([v, torch.zeros(len(s), kmax - v.shape[1], 3, device=dev, dtype=v.dtype)], 1)
                parts[k].append(v)
        meta = dict(sets[0].meta)
        return GaussianSet(**{k: torch.cat(v, 0) for k, v in parts.items()}, meta=meta)

    def param_dict(self) -> dict[str, torch.nn.Parameter]:
        return {k: torch.nn.Parameter(v.detach().clone()) for k, v in self.tensors().items() if k != "object_ids"}

    @classmethod
    def from_params(
        cls,
        params: Mapping[str, torch.Tensor],
        object_ids: torch.Tensor | None = None,
        meta: dict[str, Any] | None = None,
    ) -> GaussianSet:
        n = params["means"].shape[0]
        ids = (
            object_ids
            if object_ids is not None
            else torch.full((n,), -1, dtype=torch.int64, device=params["means"].device)
        )
        return cls(
            params["means"],
            params["quats"],
            params["scales_log"],
            params["opacities_logit"],
            params["sh0"],
            params["shN"],
            ids,
            dict(meta or {}),
        )

    # ---- constructors -----------------------------------------------------------------------
    @classmethod
    def from_points(
        cls,
        xyz: np.ndarray | torch.Tensor,
        rgb: np.ndarray | torch.Tensor,
        scale: float | np.ndarray | torch.Tensor = 0.02,
        opacity: float = 0.5,
        object_ids: np.ndarray | torch.Tensor | None = None,
        sh_degree: int = 0,
        quats: np.ndarray | torch.Tensor | None = None,
    ) -> GaussianSet:
        means = torch.as_tensor(
            np.array(xyz, dtype=np.float32) if not isinstance(xyz, torch.Tensor) else xyz, dtype=torch.float32
        )
        col = torch.as_tensor(
            np.array(rgb, dtype=np.float32) if not isinstance(rgb, torch.Tensor) else rgb, dtype=torch.float32
        )
        n = means.shape[0]
        sh0 = ((col - 0.5) / SH_C0).reshape(n, 1, 3)
        k = (sh_degree + 1) ** 2 - 1
        shN = torch.zeros(n, k, 3)
        if isinstance(scale, (int, float)):
            scales_log = torch.full((n, 3), float(np.log(scale)))
        else:
            s = torch.as_tensor(
                np.asarray(scale) if not isinstance(scale, torch.Tensor) else scale, dtype=torch.float32
            )
            scales_log = torch.log(s.reshape(n, -1).expand(n, 3).clone() if s.numel() == n else s.reshape(n, 3))
        if quats is None:
            q = torch.zeros(n, 4)
            q[:, 0] = 1.0
        else:
            q = torch.as_tensor(
                np.asarray(quats) if not isinstance(quats, torch.Tensor) else quats, dtype=torch.float32
            ).reshape(n, 4)
        op = torch.full((n,), float(np.log(opacity / (1 - opacity))))
        ids = (
            torch.full((n,), -1, dtype=torch.int64)
            if object_ids is None
            else torch.as_tensor(
                np.asarray(object_ids) if not isinstance(object_ids, torch.Tensor) else object_ids, dtype=torch.int64
            )
        )
        return cls(means, q, scales_log, op, sh0, shN, ids)

    # ---- IO ---------------------------------------------------------------------------------
    def save_pt(self, path: Path | str) -> None:
        save_torch(path, {"tensors": {k: v.detach().cpu() for k, v in self.tensors().items()}, "meta": self.meta})

    @classmethod
    def load_pt(cls, path: Path | str) -> GaussianSet:
        d = load_torch(path)
        return cls(**d["tensors"], meta=d.get("meta", {}))

    def save_ply(self, path: Path | str) -> None:
        """Standard 3DGS PLY (x y z nx ny nz f_dc_* f_rest_* opacity scale_* rot_*)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        header, body = self._ply_parts()
        with path.open("wb") as f:
            f.write(header)
            f.write(body)

    def ply_sha256(self) -> str:
        """Hash the same bytes as save_ply without writing a second file."""
        header, body = self._ply_parts()
        digest = hashlib.sha256(header)
        digest.update(body)
        return digest.hexdigest()

    def _ply_parts(self) -> tuple[bytes, bytes]:
        n = len(self)
        k = int(self.shN.shape[1])
        names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        names += [f"f_rest_{i}" for i in range(3 * k)]
        names += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        dtype = np.dtype([(nm, "<f4") for nm in names])
        arr = np.empty(n, dtype=dtype)
        means = self.means.detach().cpu().numpy()
        arr["x"], arr["y"], arr["z"] = means[:, 0], means[:, 1], means[:, 2]
        arr["nx"] = arr["ny"] = arr["nz"] = 0.0
        sh0 = self.sh0.detach().cpu().numpy()[:, 0, :]
        for c in range(3):
            arr[f"f_dc_{c}"] = sh0[:, c]
        if k:
            shN = self.shN.detach().cpu().numpy().transpose(0, 2, 1).reshape(n, 3 * k)  # (N, 3, K) → c*K + j
            for i in range(3 * k):
                arr[f"f_rest_{i}"] = shN[:, i]
        arr["opacity"] = self.opacities_logit.detach().cpu().numpy()
        sc = self.scales_log.detach().cpu().numpy()
        for c in range(3):
            arr[f"scale_{c}"] = sc[:, c]
        q = self.quats.detach().cpu().numpy()
        for c in range(4):
            arr[f"rot_{c}"] = q[:, c]
        header = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
        header += [f"property float {nm}" for nm in names]
        header += ["end_header"]
        return ("\n".join(header) + "\n").encode("ascii"), arr.tobytes()

    @classmethod
    def load_ply(cls, path: Path | str) -> GaussianSet:
        with open(path, "rb") as f:
            header: list[str] = []
            while True:
                line = f.readline().decode("ascii").strip()
                header.append(line)
                if line == "end_header":
                    break
            n = int(next(ln for ln in header if ln.startswith("element vertex")).split()[-1])
            props = [ln.split()[-1] for ln in header if ln.startswith("property")]
            fmt = next(ln for ln in header if ln.startswith("format"))
            if "binary_little_endian" not in fmt:
                raise ValueError("only binary_little_endian PLY is supported")
            dtype = np.dtype([(p, "<f4") for p in props])
            arr = np.frombuffer(f.read(n * dtype.itemsize), dtype=dtype)
        means = np.stack([arr["x"], arr["y"], arr["z"]], 1)
        sh0 = np.stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]], 1)[:, None, :]
        rest = sorted([p for p in props if p.startswith("f_rest_")], key=lambda s: int(s.split("_")[-1]))
        k = len(rest) // 3
        shN = (
            np.stack([arr[p] for p in rest], 1).reshape(n, 3, k).transpose(0, 2, 1)
            if k
            else np.zeros((n, 0, 3), np.float32)
        )
        scales = np.stack([arr[f"scale_{c}"] for c in range(3)], 1)
        quats = np.stack([arr[f"rot_{c}"] for c in range(4)], 1)
        t = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32)  # noqa: E731
        return cls(
            t(means), t(quats), t(scales), t(arr["opacity"]), t(sh0), t(shN), torch.full((n,), -1, dtype=torch.int64)
        )
