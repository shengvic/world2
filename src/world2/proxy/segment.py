"""2D segmentation behind a protocol: SAM 2 on Kaggle, ground-truth/synthetic masks in tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from world2.common.io import check_valid_pixels, load_json, load_npz, save_json, save_npz


@dataclass
class ViewMasks:
    """Per-view label map: ``labels[v, u]`` is a per-view segment id (-1 = none)."""

    name: str
    labels: np.ndarray  # (H, W) int16
    scores: dict[int, float] = field(default_factory=dict)
    names: dict[int, str] = field(default_factory=dict)  # optional semantic names per segment

    valid: np.ndarray | None = None  # False is unobserved, distinct from a background vote.

    def __post_init__(self) -> None:
        if self.valid is not None:
            check_valid_pixels(self.valid, self.labels.shape)
            self.labels = np.where(self.valid, self.labels, -1)
            ids = set(self.segment_ids())
            self.names = {k: v for k, v in self.names.items() if k in ids}
            self.scores = {k: v for k, v in self.scores.items() if k in ids}

    def segment_ids(self) -> list[int]:
        ids = np.unique(self.labels)
        return [int(i) for i in ids if i >= 0]


class Segmenter(Protocol):
    def segment(self, image: np.ndarray, name: str, *, valid: np.ndarray | None = None) -> ViewMasks: ...


class SyntheticSegmenter:
    """Returns stored label maps; ``shuffle=True`` renumbers ids per view like a real segmenter."""

    def __init__(
        self,
        label_maps: dict[str, np.ndarray],
        names: dict[int, str] | None = None,
        shuffle: bool = False,
        seed: int = 0,
        *,
        native_size: int | None = None,
    ) -> None:
        self.native_size = native_size
        self.label_maps = label_maps
        self.names = names or {}
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

    def segment(self, image: np.ndarray, name: str, *, valid: np.ndarray | None = None) -> ViewMasks:
        labels: np.ndarray = self.label_maps[name].astype(np.int16)
        if valid is not None:
            check_valid_pixels(valid, image.shape[:2])
            # Native labels are categorical. Only resample when the source
            # calibration is known. Apply the stricter image footprint afterwards.
            if labels.shape != valid.shape and labels.shape == (self.native_size, self.native_size):
                import cv2

                labels = cv2.resize(labels, (valid.shape[1], valid.shape[0]), interpolation=cv2.INTER_NEAREST_EXACT)
            check_valid_pixels(valid, labels.shape)
            labels[~valid] = -1
        names: dict[int, str] = {}
        if self.shuffle:
            ids = [int(i) for i in np.unique(labels) if i >= 0]
            perm = self.rng.permutation(len(ids))
            remap = {old: int(new) for old, new in zip(ids, perm, strict=True)}
            out = np.full_like(labels, -1)
            for old, new in remap.items():
                out[labels == old] = new
                if old in self.names:
                    names[new] = self.names[old]
            labels = out
        else:
            names = {i: self.names[i] for i in np.unique(labels) if i in self.names}
        return ViewMasks(name, labels, {int(i): 1.0 for i in np.unique(labels) if i >= 0}, names, valid)


class Sam2Segmenter:
    """SAM 2 automatic masks (GPU). Smaller masks are painted on top of larger ones."""

    def __init__(
        self,
        model_id: str = "facebook/sam2.1-hiera-small",
        min_area_frac: float = 0.002,
        points_per_side: int = 24,
        device: str = "cuda",
    ) -> None:
        self.model_id = model_id
        self.min_area_frac = min_area_frac
        self.points_per_side = points_per_side
        self.device = device
        self._gen: object | None = None

    def _generator(self) -> object:
        if self._gen is None:
            from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator  # type: ignore[import-not-found]

            from world2.common.paths import resolve_model

            kw = dict(points_per_side=self.points_per_side, pred_iou_thresh=0.8, stability_score_thresh=0.9)
            local = resolve_model(self.model_id)
            if local != self.model_id:
                # offline: the world2-models snapshot holds the Hub repo's files (<name>.pt + yaml);
                # sam2's hydra config of the same architecture ships inside the package
                from pathlib import Path

                from sam2.build_sam import HF_MODEL_ID_TO_FILENAMES, build_sam2  # type: ignore[import-not-found]

                config_name, ckpt_name = HF_MODEL_ID_TO_FILENAMES[self.model_id]
                model = build_sam2(config_name, str(Path(local) / ckpt_name), device=self.device)
                self._gen = SAM2AutomaticMaskGenerator(model, **kw)
            else:
                self._gen = SAM2AutomaticMaskGenerator.from_pretrained(self.model_id, device=self.device, **kw)
        return self._gen

    def segment(self, image: np.ndarray, name: str, *, valid: np.ndarray | None = None) -> ViewMasks:
        import torch

        if valid is not None:
            check_valid_pixels(valid, image.shape[:2])
            image = np.where(valid[..., None], image, 0)
        img_u8 = np.clip(image * 255 + 0.5, 0, 255).astype(np.uint8) if image.dtype != np.uint8 else image
        gen = self._generator()
        with (
            torch.inference_mode(),
            torch.autocast("cuda", dtype=torch.float16, enabled=self.device.startswith("cuda")),
        ):
            anns = gen.generate(img_u8)  # type: ignore[attr-defined]
        h, w = img_u8.shape[:2]
        labels = np.full((h, w), -1, dtype=np.int16)
        scores: dict[int, float] = {}
        area = h * w
        if valid is not None:
            area = int(valid.sum())
            anns = [
                {**a, "segmentation": m, "area": int(m.sum())} for a in anns if (m := a["segmentation"] & valid).any()
            ]
        anns = sorted(anns, key=lambda a: -a["area"])
        k = 0
        for a in anns:
            if a["area"] < self.min_area_frac * area:
                continue
            labels[a["segmentation"]] = k
            scores[k] = float(a.get("predicted_iou", 1.0))
            k += 1
        return ViewMasks(name, labels, scores, valid=valid)


def save_masks(path: Path | str, masks: list[ViewMasks]) -> None:
    path = Path(path)
    # In the archive -2 denotes an excluded pixel. A count distinguishes an all-valid
    # spherical mask from a flat one and guards against losing the support metadata.
    save_npz(path, **{m.name: m.labels if m.valid is None else np.where(m.valid, m.labels, -2) for m in masks})
    meta = {}
    for m in masks:
        row: dict[str, object] = {"scores": m.scores, "names": m.names}
        if m.valid is not None:
            row["n_valid_pixels"] = int(m.valid.sum())
        meta[m.name] = row
    save_json(path.with_suffix(".json"), meta)


def load_masks(path: Path | str) -> list[ViewMasks]:
    path = Path(path)
    arrays = load_npz(path)
    meta = load_json(path.with_suffix(".json")) if path.with_suffix(".json").exists() else {}
    out = []
    for name, labels in arrays.items():
        m = meta.get(name, {})
        valid = None
        if "n_valid_pixels" in m:
            valid = labels != -2
            if int(valid.sum()) != m["n_valid_pixels"]:
                raise ValueError(f"Changed valid pixel count for {name}")
        elif (labels == -2).any():
            raise ValueError(f"Missing validity metadata for {name}")
        out.append(
            ViewMasks(
                name,
                labels,
                {int(k): v for k, v in m.get("scores", {}).items()},
                {int(k): v for k, v in m.get("names", {}).items()},
                valid,
            )
        )
    return out
