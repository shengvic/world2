"""Proxy quality: 3D IoU of yaw boxes against ground truth, matching, and mask agreement."""

from __future__ import annotations

from typing import Any

import numpy as np

from world2.proxy.program import SceneObject, SceneProgram, box_corners


def _inside(p: np.ndarray, a: np.ndarray, edge: np.ndarray) -> bool:
    return float(edge[0] * (p[1] - a[1]) - edge[1] * (p[0] - a[0])) >= -1e-12


def _intersect(p: np.ndarray, q: np.ndarray, a: np.ndarray, edge: np.ndarray) -> np.ndarray:
    d = q - p
    denom = edge[0] * d[1] - edge[1] * d[0]
    if abs(denom) < 1e-12:
        return q
    t = (edge[0] * (a[1] - p[1]) - edge[1] * (a[0] - p[0])) / denom
    return p + t * d


def _clip_polygon(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Sutherland–Hodgman clipping of convex polygon ``subject`` by convex ``clip`` (both ccw)."""
    out = list(subject)
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        edge = b - a
        inp = out
        out = []
        if not inp:
            break
        s = inp[-1]
        for e in inp:
            if _inside(e, a, edge):
                if not _inside(s, a, edge):
                    out.append(_intersect(s, e, a, edge))
                out.append(e)
            elif _inside(s, a, edge):
                out.append(_intersect(s, e, a, edge))
            s = e
    return np.asarray(out) if out else np.zeros((0, 2))


def _area(poly: np.ndarray) -> float:
    if poly.shape[0] < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def _ccw(poly: np.ndarray) -> np.ndarray:
    x, y = poly[:, 0], poly[:, 1]
    return poly if 0.5 * (np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))) < 0 else poly[::-1]


def box_iou_3d(a: SceneObject, b: SceneObject) -> float:
    ca = box_corners(np.asarray(a.bbox_size()), np.asarray(a.pose.pos), np.asarray(a.pose.quat))
    cb = box_corners(np.asarray(b.bbox_size()), np.asarray(b.pose.pos), np.asarray(b.pose.quat))
    pa, pb = _ccw(ca[:4, :2]), _ccw(cb[:4, :2])
    inter_xy = _area(_clip_polygon(pa, pb))
    za = (ca[:, 2].min(), ca[:, 2].max())
    zb = (cb[:, 2].min(), cb[:, 2].max())
    inter_z = max(0.0, min(za[1], zb[1]) - max(za[0], zb[0]))
    inter = inter_xy * inter_z
    va = float(np.prod(a.bbox_size()))
    vb = float(np.prod(b.bbox_size()))
    union = va + vb - inter
    return float(inter / union) if union > 0 else 0.0


def match_objects(pred: SceneProgram, gt: SceneProgram, iou_thresh: float = 0.5) -> dict[str, Any]:
    """Greedy matching by 3D IoU. Returns per-GT results and summary rates."""
    pairs = []
    for g in gt.objects:
        for p in pred.objects:
            pairs.append((box_iou_3d(p, g), g.id, p.id))
    pairs.sort(reverse=True)
    used_p: set[int] = set()
    matched: dict[int, tuple[int, float]] = {}
    pid: int | None
    for iou, gid, pid in pairs:
        if gid in matched or pid in used_p or iou <= 0:
            continue
        matched[gid] = (pid, iou)
        used_p.add(pid)
    rows: list[dict[str, Any]] = []
    for g in gt.objects:
        hit = matched.get(g.id)
        pid, iou = (hit[0], hit[1]) if hit is not None else (None, 0.0)
        cls_ok = pred.object_by_id(pid).cls == g.cls if pid is not None else False
        rows.append({"gt_id": g.id, "gt_name": g.name, "pred_id": pid, "iou": iou, "class_match": cls_ok})
    geometry_recovered = sum(1 for r in rows if float(r["iou"]) >= iou_thresh)
    recovered = sum(1 for r in rows if float(r["iou"]) >= iou_thresh and r["class_match"])
    return {
        "n_gt": len(gt.objects),
        "n_pred": len(pred.objects),
        "geometry_recovered": geometry_recovered,
        "geometry_recovered_frac": geometry_recovered / max(len(gt.objects), 1),
        "recovered": recovered,
        "recovered_frac": recovered / max(len(gt.objects), 1),
        "mean_iou": float(np.mean([float(r["iou"]) for r in rows])) if rows else 0.0,
        "class_acc": float(np.mean([bool(r["class_match"]) for r in rows])) if rows else 0.0,
        "per_object": rows,
    }
