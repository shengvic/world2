"""Names for proxy boxes (ADR-015): CLIP zero-shot classification of each object's mask crops.

SAM 2 gives no labels, so real-scene objects leave the proxy stage as ``object_<id>``. This pass
gives each box a class from a fixed vocabulary (indoor furniture, garden objects, ``other``):

1. **Crops.** For every object the Gaussians it owns (``object_ids.npy`` / ``splats.pt``) are projected
   into every segmented view (``masks.npz``); the segment most of them land on is the object's mask
   in that view when it holds ≥ ``min_hit_frac`` of the visible projections. The ``n_views`` views
   with the largest such masks give the crops: the mask's bounding box padded by ``margin`` (context
   helps CLIP), from the capture images. Objects without a mask in any view fall back to the
   bounding box of their projected Gaussians.
2. **Scores.** An ``ImageTextScorer`` (HF CLIP ViT-B/32 from ``world2-models``; a colour-lookup
   stand-in in tests) returns image–text logits for the crops against prompt templates per class;
   per view the class probabilities are the softmax over all prompts summed per class.
3. **Decision.** Mean class probability over the views → the top class and its ``confidence``;
   ``agreement`` = share of views whose own top class is that class. The object is named when
   ``confidence ≥ min_confidence`` and ``agreement ≥ min_agreement`` and the class is not ``other``;
   otherwise it keeps ``object_<id>`` (``cls`` ``object``). ``cls_source`` records ``clip`` /
   ``prior``; ``cls_confidence`` the probability. Mass / friction / mobility are left as the proxy
   stage set them unless ``apply_priors`` (the settle decisions stand).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from world2.common.camera import Camera
from world2.common.log import get_logger
from world2.proxy.program import SceneObject, SceneProgram
from world2.proxy.segment import ViewMasks

log = get_logger(__name__)

# class → prompt nouns (the first is the display class). Indoor furniture (Mundo's categories
# plus what the Mip-NeRF 360 room holds) + garden objects + "other".
VOCABULARY: dict[str, list[str]] = {
    "sofa": ["sofa", "couch"],
    "armchair": ["armchair"],
    "chair": ["chair", "dining chair"],
    "stool": ["stool"],
    "table": ["table", "dining table"],
    "coffee_table": ["coffee table", "low table"],
    "side_table": ["side table", "nightstand"],
    "desk": ["desk"],
    "bed": ["bed"],
    "cabinet": ["cabinet", "dresser", "sideboard"],
    "shelf": ["bookshelf", "shelf"],
    "television": ["television", "tv screen"],
    "monitor": ["computer monitor"],
    "piano": ["piano", "upright piano"],
    "lamp": ["lamp", "floor lamp"],
    "plant": ["potted plant", "houseplant"],
    "vase": ["vase"],
    "bowl": ["bowl"],
    "bottle": ["bottle"],
    "cup": ["cup", "mug"],
    "cushion": ["cushion", "pillow"],
    "rug": ["rug", "carpet"],
    "curtain": ["curtain"],
    "door": ["door"],
    "window": ["window"],
    "picture": ["framed picture", "painting on the wall"],
    "mirror": ["mirror"],
    "box": ["cardboard box", "box"],
    "trash_bin": ["trash bin", "waste basket"],
    "basket": ["basket"],
    "book": ["book", "stack of books"],
    "laptop": ["laptop"],
    "backpack": ["backpack", "bag"],
    "tree": ["tree", "tree trunk"],
    "bush": ["bush", "hedge", "shrub"],
    "flower_pot": ["flower pot", "planter"],
    "bench": ["garden bench", "bench"],
    "garden_table": ["garden table", "patio table"],
    "wheelbarrow": ["wheelbarrow"],
    "lawn_mower": ["lawn mower"],
    "fence": ["fence"],
    "rock": ["rock", "stone"],
    "ball": ["ball"],
    "other": ["object", "thing", "clutter"],
}
TEMPLATES = ("a photo of a {}.", "a photo of a {} in a room.", "a close-up photo of a {}.")

# size prior (Part H, ADR-015 outcome): the longest extent (m) of a proxy box a class can have. A class
# whose range excludes the box's size is dropped from the decision for that object (a 7.7 m hedge box
# or a 0.3 m vase piece cannot be a garden table; the round table filled their padded crops on garden).
SIZE_PRIORS: dict[str, tuple[float, float]] = {
    # indoor furniture: SAM 2 splits a sofa, a shelf or a piano into fragments of 0.3–1 m, so the lower
    # bounds stay small; the upper bounds rule out wall- and room-sized boxes
    "sofa": (0.3, 4.0),
    "armchair": (0.3, 1.5),
    "chair": (0.3, 1.4),
    "stool": (0.2, 0.9),
    "table": (0.4, 3.5),
    "coffee_table": (0.3, 1.8),
    "side_table": (0.2, 1.0),
    "desk": (0.4, 3.0),
    "bed": (0.5, 3.0),
    "cabinet": (0.3, 3.5),
    "shelf": (0.3, 4.0),
    "television": (0.3, 3.0),
    "monitor": (0.2, 3.0),
    "piano": (0.4, 2.0),
    "lamp": (0.15, 2.5),
    "plant": (0.15, 3.0),
    "vase": (0.05, 0.9),
    "bowl": (0.05, 0.6),
    "bottle": (0.05, 0.5),
    "cup": (0.03, 0.3),
    "cushion": (0.15, 0.9),
    "rug": (0.3, 6.0),
    "curtain": (0.3, 5.0),
    "door": (0.4, 3.0),
    "window": (0.3, 5.0),
    "picture": (0.1, 3.0),
    "mirror": (0.2, 3.0),
    "box": (0.1, 2.0),
    "trash_bin": (0.2, 1.2),
    "basket": (0.15, 1.0),
    "book": (0.05, 0.6),
    "laptop": (0.2, 0.6),
    "backpack": (0.2, 0.9),
    # garden: the round table filled the padded crops of vase pieces and of the hedge / wall / trunk boxes
    # behind it (ADR-015 outcome) — a box under 0.6 m or over 3 m is no garden table
    "tree": (0.8, 20.0),
    "bush": (0.3, 8.0),
    "flower_pot": (0.1, 1.2),
    "bench": (0.4, 3.0),
    "garden_table": (0.6, 3.0),
    "wheelbarrow": (0.6, 2.0),
    "lawn_mower": (0.4, 1.5),
    "fence": (0.5, 30.0),
    "rock": (0.05, 3.0),
    "ball": (0.05, 0.8),
}


def size_compatible(cls: str, extent_m: float, priors: dict[str, tuple[float, float]] | None = None) -> bool:
    """Whether a box whose longest side is ``extent_m`` can be a ``cls`` (classes without a prior: yes)."""
    rng = (priors if priors is not None else SIZE_PRIORS).get(cls)
    return rng is None or rng[0] <= extent_m <= rng[1]


def prompts_for(vocab: dict[str, list[str]], templates: tuple[str, ...] = TEMPLATES) -> tuple[list[str], list[str]]:
    """Flattened prompt list and the class of each prompt."""
    prompts: list[str] = []
    classes: list[str] = []
    for cls, nouns in vocab.items():
        for noun in nouns:
            for t in templates:
                prompts.append(t.format(noun))
                classes.append(cls)
    return prompts, classes


class ImageTextScorer(Protocol):
    name: str

    def scores(self, images: list[np.ndarray], prompts: list[str]) -> np.ndarray: ...  # (n_images, n_prompts) logits


def clip_features(out: Any) -> Any:
    """``get_text_features`` / ``get_image_features`` return the projected embeddings as a tensor
    in transformers 4 and as ``BaseModelOutputWithPooling.pooler_output`` in transformers 5."""
    import torch

    if torch.is_tensor(out):
        return out
    pooled = getattr(out, "pooler_output", None)
    if pooled is not None:
        return pooled
    return out[0]


class ClipScorer:
    """HF CLIP (``openai/clip-vit-base-patch32`` from the ``world2-models`` snapshot via
    ``paths.resolve_model``), CPU or CUDA, fp32."""

    def __init__(self, model_id: str = "openai/clip-vit-base-patch32", device: str = "cpu") -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor  # type: ignore[import-not-found]

        from world2.common.paths import resolve_model

        self.name = f"clip:{model_id}"
        local = resolve_model(model_id)
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        model: Any = CLIPModel.from_pretrained(local)
        self.model = model.to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(local)
        self._text: dict[tuple[str, ...], Any] = {}

    def _text_features(self, prompts: list[str]) -> Any:
        import torch

        key = tuple(prompts)
        if key not in self._text:
            with torch.no_grad():
                tok = self.proc(text=prompts, return_tensors="pt", padding=True).to(self.device)
                f = clip_features(self.model.get_text_features(**tok))
                self._text[key] = f / f.norm(dim=-1, keepdim=True)
        return self._text[key]

    def scores(self, images: list[np.ndarray], prompts: list[str]) -> np.ndarray:
        import torch

        text = self._text_features(prompts)
        out = []
        with torch.no_grad():
            for i in range(0, len(images), 32):
                batch = [np.ascontiguousarray(im) for im in images[i : i + 32]]
                px = self.proc(images=batch, return_tensors="pt")["pixel_values"].to(self.device)
                f = clip_features(self.model.get_image_features(pixel_values=px))
                f = f / f.norm(dim=-1, keepdim=True)
                out.append((self.model.logit_scale.exp() * f @ text.T).float().cpu().numpy())
        return np.concatenate(out, 0) if out else np.zeros((0, len(prompts)), np.float32)


class ColourLookupScorer:
    """CPU stand-in: a crop scores a prompt by how close its mean colour is to the colour listed
    for the prompt's noun (``colours``: noun → rgb in [0, 1]); unknown nouns get the lowest score.
    Lets the whole naming path run on SimRoom, whose boxes have flat known colours."""

    name = "colour-lookup"

    def __init__(self, colours: dict[str, tuple[float, float, float]], scale: float = 40.0) -> None:
        self.colours = {k.lower(): np.asarray(v, dtype=np.float64) for k, v in colours.items()}
        self.scale = scale

    def scores(self, images: list[np.ndarray], prompts: list[str]) -> np.ndarray:
        out = np.full((len(images), len(prompts)), -self.scale, dtype=np.float32)
        for i, im in enumerate(images):
            px = im.reshape(-1, 3).astype(np.float64) / (255.0 if im.dtype == np.uint8 else 1.0)
            keep = ~np.all(np.abs(px - BACKGROUND_GREY / 255.0) < 1e-6, axis=1)  # the greyed-out background
            c = px[keep].mean(0) if keep.any() else px.mean(0)
            for j, p in enumerate(prompts):
                for noun, rgb in self.colours.items():
                    if noun in p.lower():
                        out[i, j] = float(-self.scale * np.linalg.norm(c - rgb))
                        break
        return out


BACKGROUND_GREY = 128  # mask-only crops: pixels outside the object's segment are set to this grey


@dataclass
class ObjectCrops:
    object_id: int
    crops: list[np.ndarray] = field(default_factory=list)  # uint8 (h, w, 3)
    views: list[str] = field(default_factory=list)
    boxes: list[list[int]] = field(default_factory=list)  # (u0, v0, u1, v1) per crop
    areas: list[int] = field(default_factory=list)
    fallback: bool = False  # bounding box of projected Gaussians (no mask found)
    n_mask_views: int = 0  # crops that come from a real segment (the rest are projected-Gaussian boxes)
    mask_only: bool = False  # background outside the segment greyed out
    crops_masked: list[np.ndarray] = field(default_factory=list)  # mode "both": the masked twin of every crop


def _to_u8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    return np.clip(np.nan_to_num(img) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _padded_box(u0: int, v0: int, u1: int, v1: int, w: int, h: int, margin: float, min_side: int) -> list[int]:
    cu, cv = (u0 + u1) / 2, (v0 + v1) / 2
    side = max(u1 - u0, v1 - v0, min_side) * (1.0 + 2.0 * margin)
    half = side / 2
    a0, b0 = int(max(0, np.floor(cu - half))), int(max(0, np.floor(cv - half)))
    a1, b1 = int(min(w, np.ceil(cu + half))), int(min(h, np.ceil(cv + half)))
    return [a0, b0, max(a1, a0 + 1), max(b1, b0 + 1)]


def object_crops(
    program: SceneProgram,
    means: np.ndarray,
    object_ids: np.ndarray,
    views: list[ViewMasks],
    cams: list[Camera],
    images: dict[str, np.ndarray],
    n_views: int = 5,
    margin: float = 0.15,
    min_hit_frac: float = 0.3,
    max_points: int = 3000,
    min_side: int = 24,
    seed: int = 0,
    mask_only: bool | str = False,
) -> dict[int, ObjectCrops]:
    """Mask crops per object from the views where its mask is largest (see the module docstring).
    ``means`` / ``object_ids`` are the proxy stage's Gaussians in the world frame of ``cams``. With
    ``mask_only`` True the pixels of a crop outside the object's segment are set to ``BACKGROUND_GREY``,
    so CLIP scores the object and not whatever dominates the padded box (the round table behind every
    garden object, ADR-015 outcome); ``"both"`` keeps the padded crop and adds its masked twin
    (``crops_masked``; the scorer averages the two, so context is kept without letting it decide);
    fallback crops (no segment) stay as they are."""
    rng = np.random.default_rng(seed)
    cam_by_name = {c.name: c for c in cams}
    label_shape = {vm.name: vm.labels.shape for vm in views}
    labels_by_name = {vm.name: vm.labels for vm in views}
    out: dict[int, ObjectCrops] = {}
    for obj in program.objects:
        sel = np.nonzero(object_ids == obj.id)[0]
        if sel.size > max_points:
            sel = rng.choice(sel, max_points, replace=False)
        pts = means[sel]
        candidates: list[tuple[int, str, list[int], bool, int]] = []  # (area, view, box, fallback, segment id)
        for vm in views:
            cam = cam_by_name.get(vm.name)
            if cam is None or vm.name not in images or pts.shape[0] == 0:
                continue
            uv, z = cam.project(pts)
            ok = (z > 0.05) & cam.in_image(uv)
            if ok.sum() < max(8, 0.1 * pts.shape[0]):
                continue
            lh, lw = vm.labels.shape
            side = min_side
            if (lw, lh) != (cam.w, cam.h):  # masks made at another image cap: rescale the projection
                uv = uv * np.array([lw / cam.w, lh / cam.h])
                side = max(1, int(round(min_side * lw / cam.w)))
            u = np.clip(uv[ok, 0].astype(int), 0, lw - 1)
            v = np.clip(uv[ok, 1].astype(int), 0, lh - 1)
            labels = vm.labels[v, u]
            fg = labels[labels >= 0]
            if fg.size:
                ids, counts = np.unique(fg, return_counts=True)
                best = int(np.argmax(counts))
                if counts[best] >= min_hit_frac * ok.sum():
                    mask = vm.labels == ids[best]
                    vs, us = np.nonzero(mask)
                    box = _padded_box(
                        int(us.min()),
                        int(vs.min()),
                        int(us.max()) + 1,
                        int(vs.max()) + 1,
                        lw,
                        lh,
                        margin,
                        side,
                    )
                    candidates.append((int(mask.sum()), vm.name, box, False, int(ids[best])))
                    continue
            # no mask: the projected points' box (ranked below every real mask)
            box = _padded_box(int(u.min()), int(v.min()), int(u.max()) + 1, int(v.max()) + 1, lw, lh, margin, side)
            candidates.append((-int(ok.sum()), vm.name, box, True, -1))
        candidates.sort(key=lambda c: -c[0])
        both = mask_only == "both"
        oc = ObjectCrops(obj.id, mask_only=bool(mask_only) and not both)
        for area, name, lbox, fb, seg in candidates[:n_views]:
            img = _to_u8(images[name])
            lh, lw = label_shape[name]
            ih, iw = img.shape[:2]
            box = list(lbox)
            if (iw, ih) != (lw, lh):  # boxes are in label-map pixels; the image may be at another size
                sx, sy = iw / lw, ih / lh
                box = [int(box[0] * sx), int(box[1] * sy), int(np.ceil(box[2] * sx)), int(np.ceil(box[3] * sy))]
            crop = img[box[1] : box[3], box[0] : box[2]]
            masked = crop
            if mask_only and not fb:
                masked = grey_outside_mask(crop, labels_by_name[name][lbox[1] : lbox[3], lbox[0] : lbox[2]] == seg)
            if both:
                oc.crops_masked.append(masked)
            else:
                crop = masked
            oc.crops.append(crop)
            oc.views.append(name)
            oc.boxes.append(box)
            oc.areas.append(abs(area))
            oc.fallback = oc.fallback or fb
            oc.n_mask_views += 0 if fb else 1
        out[obj.id] = oc
    return out


def grey_outside_mask(crop: np.ndarray, mask: np.ndarray, grey: int = BACKGROUND_GREY) -> np.ndarray:
    """``crop`` (h, w, 3) uint8 with every pixel outside ``mask`` (any size; nearest-resized to the crop)
    set to ``grey``."""
    import cv2

    h, w = crop.shape[:2]
    if mask.shape != (h, w):
        mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    out = crop.copy()
    out[~mask] = grey
    return out


def class_probabilities(logits: np.ndarray, prompt_classes: list[str]) -> tuple[list[str], np.ndarray]:
    """(n_images, n_prompts) logits → (classes, (n_images, n_classes) probabilities): softmax over
    all prompts, summed per class."""
    classes = list(dict.fromkeys(prompt_classes))
    idx = np.asarray([classes.index(c) for c in prompt_classes])
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    out = np.zeros((logits.shape[0], len(classes)), dtype=np.float64)
    for j in range(logits.shape[1]):
        out[:, idx[j]] += p[:, j]
    return classes, out


def name_objects(
    program: SceneProgram,
    crops: dict[int, ObjectCrops],
    scorer: ImageTextScorer,
    vocab: dict[str, list[str]] | None = None,
    min_confidence: float = 0.35,
    min_agreement: float = 0.5,
    apply_priors: bool = False,
    templates: tuple[str, ...] = TEMPLATES,
    size_prior: bool = False,
    size_priors: dict[str, tuple[float, float]] | None = None,
    min_views: int = 1,
) -> tuple[SceneProgram, list[dict[str, Any]]]:
    """Score every object's crops and write ``cls`` / ``name`` / ``cls_source`` / ``cls_confidence``
    into a copy of the program. Returns the program and one row per object. With ``size_prior`` the
    classes whose ``SIZE_PRIORS`` range excludes the box's longest side are dropped from the decision
    (their probability mass is not re-distributed, so the confidence stays comparable with the
    threshold); ``min_views`` is the number of real-segment crops an object needs to be named at all
    (fallback boxes of projected Gaussians do not count)."""
    vocab = vocab or VOCABULARY
    prompts, prompt_classes = prompts_for(vocab, templates)
    rows: list[dict[str, Any]] = []
    objects: list[SceneObject] = []
    for obj in program.objects:
        oc = crops.get(obj.id)
        extent = float(max(obj.bbox_size()))
        row: dict[str, Any] = {
            "id": obj.id,
            "old_cls": obj.cls,
            "n_views": 0 if oc is None else len(oc.crops),
            "n_mask_views": 0 if oc is None else int(oc.n_mask_views),
            "views": [] if oc is None else list(oc.views),
            "boxes": [] if oc is None else list(oc.boxes),
            "fallback_box": bool(oc.fallback) if oc is not None else False,
            "mask_only": ("both" if oc.crops_masked else bool(oc.mask_only)) if oc is not None else False,
            "size": [round(float(s), 3) for s in obj.bbox_size()],
        }
        if oc is None or not oc.crops:
            row.update({"cls": obj.cls, "named": False, "reason": "no view"})
            rows.append(row)
            objects.append(obj)
            continue
        classes, probs = class_probabilities(scorer.scores(oc.crops, prompts), prompt_classes)
        if oc.crops_masked:  # mode "both": the mean of the padded crop's and the masked crop's probabilities
            _c2, probs_m = class_probabilities(scorer.scores(oc.crops_masked, prompts), prompt_classes)
            probs = 0.5 * (probs + probs_m)
        excluded = [c for c in classes if size_prior and not size_compatible(c, extent, size_priors)]
        if excluded and len(excluded) < len(classes):
            probs = probs.copy()
            probs[:, [classes.index(c) for c in excluded]] = 0.0
        mean = probs.mean(0)
        order = np.argsort(-mean)
        top = classes[int(order[0])]
        conf = float(mean[order[0]])
        votes = [classes[int(i)] for i in probs.argmax(1)]
        agreement = float(sum(v == top for v in votes) / len(votes))
        enough_views = oc.n_mask_views >= min_views
        named = enough_views and conf >= min_confidence and agreement >= min_agreement and top != "other"
        if named:
            reason = "ok"
        elif not enough_views:
            reason = "too few mask views"
        elif top == "other":
            reason = "other"
        else:
            reason = "low confidence / agreement"
        row.update(
            {
                "cls": top if named else obj.cls,
                "top3": [(classes[int(i)], round(float(mean[i]), 3)) for i in order[:3]],
                "confidence": round(conf, 4),
                "agreement": round(agreement, 3),
                "votes": votes,
                "size_excluded": excluded,
                "named": bool(named),
                "reason": reason,
            }
        )
        rows.append(row)
        if not named:
            objects.append(obj.model_copy(update={"cls_confidence": conf}))
            continue
        update: dict[str, Any] = {
            "cls": top,
            "name": f"{top}_{obj.id}",
            "cls_source": "clip",
            "cls_confidence": conf,
        }
        if apply_priors:
            from world2.proxy.priors import PRIORS, prior_for

            if top in PRIORS:
                pr = prior_for(top)
                update["mass"] = float(pr.mass)
                update["friction"] = [float(pr.friction), obj.friction[1], obj.friction[2]]
        objects.append(obj.model_copy(update=update))
    return program.copy_with(objects=objects), rows


def naming_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    named = [r for r in rows if r.get("named")]
    counts: dict[str, int] = {}
    for r in named:
        counts[r["cls"]] = counts.get(r["cls"], 0) + 1
    return {
        "n_objects": len(rows),
        "n_named": len(named),
        "named_frac": round(len(named) / max(len(rows), 1), 3),
        "classes": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        "mean_confidence_named": round(float(np.mean([r["confidence"] for r in named])), 3) if named else None,
        "n_no_view": sum(1 for r in rows if r.get("reason") == "no view"),
        "n_fallback_box": sum(1 for r in rows if r.get("fallback_box")),
        "n_too_few_views": sum(1 for r in rows if r.get("reason") == "too few mask views"),
        "n_size_excluded": sum(1 for r in rows if r.get("size_excluded")),
    }


def write_crop_sheet(
    path: Path, crops: dict[int, ObjectCrops], rows: list[dict[str, Any]], tile: int = 128, max_views: int = 5
) -> Path:
    """One row per object: ``id cls conf`` label strip + its crops resized to ``tile`` px (the
    spot-check sheet)."""
    import cv2

    from world2.common.io import write_image

    by_id = {r["id"]: r for r in rows}
    lines: list[np.ndarray] = []
    for oid in sorted(crops):
        oc = crops[oid]
        r = by_id.get(oid, {})
        label = np.full((tile, 3 * tile, 3), 30, np.uint8)
        text = f"{oid}: {r.get('cls', '?')}"
        sub = (
            f"p={r.get('confidence', 0):.2f} agr={r.get('agreement', 0):.2f}"
            if r.get("confidence") is not None
            else "no view"
        )
        cv2.putText(
            label, text[:26], (6, tile // 2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
        )
        cv2.putText(label, sub, (6, tile // 2 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        tiles = [label]
        for c in oc.crops[:max_views]:
            h, w = c.shape[:2]
            s = tile / max(h, w)
            rs = cv2.resize(c, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
            canvas = np.zeros((tile, tile, 3), np.uint8)
            canvas[: rs.shape[0], : rs.shape[1]] = rs
            tiles.append(canvas)
        while len(tiles) < max_views + 1:
            tiles.append(np.zeros((tile, tile, 3), np.uint8))
        lines.append(np.concatenate(tiles, axis=1))
    sheet = np.concatenate(lines, axis=0) if lines else np.zeros((tile, (max_views + 3) * tile, 3), np.uint8)
    write_image(path, sheet)
    return path


def run_naming(
    program: SceneProgram,
    means: np.ndarray,
    object_ids: np.ndarray,
    views: list[ViewMasks],
    cams: list[Camera],
    images: dict[str, np.ndarray],
    cfg: dict[str, Any],
    out_dir: Path,
    device: str = "cpu",
) -> tuple[SceneProgram, dict[str, Any]]:
    """The whole pass for a stage: crops → scores → named program, ``naming.json`` (rows) and
    ``naming_sheet.png`` in ``out_dir``. Returns the program and the summary (``skipped`` when no
    scorer is available)."""
    import time

    from world2.common.io import save_json

    t0 = time.time()
    scorer = make_scorer(str(cfg.get("scorer", "auto")), cfg, device)
    if scorer is None:
        return program, {"status": "skipped: no scorer", "n_objects": len(program.objects), "n_named": 0}
    crops = object_crops(
        program,
        means,
        object_ids,
        views,
        cams,
        images,
        n_views=int(cfg.get("n_views", 5)),
        margin=float(cfg.get("margin", 0.15)),
        min_hit_frac=float(cfg.get("min_hit_frac", 0.3)),
        seed=int(cfg.get("seed", 0)),
        mask_only=_mask_mode(cfg.get("mask_only", False)),
    )
    t1 = time.time()
    vocab = cfg.get("vocabulary") or VOCABULARY
    priors = cfg.get("size_priors")
    named, rows = name_objects(
        program,
        crops,
        scorer,
        vocab=dict(vocab),
        min_confidence=float(cfg.get("min_confidence", 0.35)),
        min_agreement=float(cfg.get("min_agreement", 0.5)),
        apply_priors=bool(cfg.get("apply_priors", False)),
        size_prior=bool(cfg.get("size_prior", False)),
        size_priors={k: (float(v[0]), float(v[1])) for k, v in dict(priors).items()} if priors else None,
        min_views=int(cfg.get("min_views", 1)),
    )
    summary = naming_summary(rows)
    summary.update(
        {
            "status": "ok",
            "scorer": scorer.name,
            "vocabulary_size": len(vocab),
            "min_confidence": float(cfg.get("min_confidence", 0.35)),
            "min_agreement": float(cfg.get("min_agreement", 0.5)),
            "mask_only": _mask_mode(cfg.get("mask_only", False)),
            "size_prior": bool(cfg.get("size_prior", False)),
            "min_views": int(cfg.get("min_views", 1)),
            "crops_s": round(t1 - t0, 1),
            "score_s": round(time.time() - t1, 1),
            "names": {r["id"]: r["cls"] for r in rows if r.get("named")},
        }
    )
    save_json(out_dir / "naming.json", rows)
    write_crop_sheet(out_dir / "naming_sheet.png", crops, rows, max_views=int(cfg.get("n_views", 5)))
    for r in rows:
        log.info(
            "naming: object %d %s → %s (p %.2f, agreement %.2f, %d views%s)",
            r["id"],
            r["old_cls"],
            r["cls"],
            r.get("confidence", 0.0),
            r.get("agreement", 0.0),
            r["n_views"],
            ", fallback box" if r.get("fallback_box") else "",
        )
    return named, summary


def _mask_mode(v: Any) -> bool | str:
    """``mask_only`` config value: false | true | both."""
    if isinstance(v, str):
        if v.lower() == "both":
            return "both"
        return v.lower() in ("true", "1", "yes", "mask")
    return bool(v)


def make_scorer(kind: str, cfg: dict[str, Any], device: str = "cpu") -> ImageTextScorer | None:
    """``clip`` (needs transformers + the snapshot), ``colour`` (stand-in; ``colours`` from cfg) or
    ``auto`` (clip when it imports, else ``None`` → the stage reports ``skipped``)."""
    if kind == "colour":
        return ColourLookupScorer({k: tuple(v) for k, v in dict(cfg.get("colours", {})).items()})
    if kind in ("clip", "auto"):
        try:
            return ClipScorer(str(cfg.get("clip_model", "openai/clip-vit-base-patch32")), device=device)
        except Exception as e:
            if kind == "clip":
                raise
            log.warning("CLIP unavailable (%r): naming skipped", e)
            return None
    raise ValueError(f"scorer must be clip | colour | auto, got {kind!r}")
