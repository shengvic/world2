"""Lift per-view 2D segments to per-Gaussian object ids.

1. Visibility per view from a z-buffer of projected Gaussian centres (no renderer needed).
2. Every (view, segment) is a set of visible Gaussians; sets that overlap across views are merged
   (union-find on Jaccard overlap) into candidate objects.
3. Gaussians are assigned by majority vote over views; background votes (label -1) count against.
4. Labels grow into unlabelled neighbours (occluded faces) that never received background votes.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from world2.common.camera import Camera
from world2.proxy.segment import ViewMasks
from world2.recon.gaussians import GaussianSet


@dataclass
class LiftedGroup:
    members: list[tuple[str, int]]  # (view name, segment id)
    n_gaussians: int
    names: Counter[str] = field(default_factory=Counter)

    @property
    def n_views(self) -> int:
        return len({v for v, _ in self.members})


@dataclass
class LiftResult:
    object_ids: np.ndarray  # (N,) int64, -1 = unassigned/background
    groups: list[LiftedGroup]

    def membership(self) -> dict[int, list[tuple[str, int]]]:
        return {gid: g.members for gid, g in enumerate(self.groups)}


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def visible_mask(
    cam: Camera,
    means: np.ndarray,
    uv: np.ndarray,
    z: np.ndarray,
    depth: np.ndarray | None,
    tol: float,
    spacing: float = 0.1,
) -> np.ndarray:
    """Front-most Gaussians per pixel. With a rendered depth map: ``z <= depth + tol``. Without one:
    a z-buffer of projected centres, min-filtered over the projected splat footprint so sparse
    centres still occlude what lies behind them."""
    from scipy.ndimage import minimum_filter

    ok = (z > 0.05) & cam.in_image(uv)
    u = np.clip(uv[:, 0].astype(int), 0, cam.w - 1)
    v = np.clip(uv[:, 1].astype(int), 0, cam.h - 1)
    if depth is not None:
        dz = depth[v, u]
        return ok & (dz > 0) & (z <= dz + tol)
    zbuf = np.full((cam.h, cam.w), np.inf)
    np.minimum.at(zbuf, (v[ok], u[ok]), z[ok])
    z_med = float(np.median(z[ok])) if ok.any() else 1.0
    k: int = int(np.ceil(1.5 * cam.fx * spacing / max(z_med, 0.3)))
    k = int(max(3, k | 1))
    zbuf = minimum_filter(zbuf, size=k, mode="nearest")
    return ok & (z <= zbuf[v, u] + tol)


def lift_masks(
    gs: GaussianSet,
    views: list[ViewMasks],
    cams: list[Camera],
    depths: dict[str, np.ndarray] | None = None,
    *,
    min_views: int = 2,
    min_gaussians: int = 10,
    merge_iou: float = 0.25,
    depth_tol: float = 0.15,
    min_opacity: float = 0.3,
    grow_radius: float | None = None,
    grow_rounds: int = 6,
    exclude: np.ndarray | None = None,
) -> LiftResult:
    """``exclude`` marks Gaussians that can never belong to an object (floor / wall surfaces)."""
    cam_by_name = {c.name: c for c in cams}
    spacing = float(gs.meta.get("spacing", 0.1) or 0.1)
    means = gs.means.detach().cpu().numpy().astype(np.float64)
    opac = gs.opacities.detach().cpu().numpy()
    n = means.shape[0]
    seg_index: dict[tuple[str, int], int] = {}
    seg_members: list[np.ndarray] = []
    seg_names: list[str | None] = []
    seg_view: list[str] = []
    per_gaussian: list[list[int]] = [[] for _ in range(n)]
    bg_votes = np.zeros(n, dtype=np.int32)
    for vm in views:
        cam = cam_by_name[vm.name]
        uv, z = cam.project(means)
        vis = visible_mask(cam, means, uv, z, None if depths is None else depths.get(vm.name), depth_tol, spacing) & (
            opac > min_opacity
        )
        u = np.clip(uv[:, 0].astype(int), 0, cam.w - 1)
        v = np.clip(uv[:, 1].astype(int), 0, cam.h - 1)
        labels = vm.labels[v, u]
        bg_votes += (vis & (labels < 0)).astype(np.int32)
        for seg_id in np.unique(labels[vis & (labels >= 0)]):
            idx = np.nonzero(vis & (labels == seg_id))[0]
            k = len(seg_members)
            seg_index[(vm.name, int(seg_id))] = k
            seg_members.append(idx)
            seg_names.append(vm.names.get(int(seg_id)))
            seg_view.append(vm.name)
            for gi in idx.tolist():
                per_gaussian[gi].append(k)
    s = len(seg_members)
    if s == 0:
        return LiftResult(np.full(n, -1, dtype=np.int64), [])
    co: Counter[tuple[int, int]] = Counter()
    for segs in per_gaussian:
        if len(segs) < 2:
            continue
        for a_i in range(len(segs)):
            for b_i in range(a_i + 1, len(segs)):
                a, b = segs[a_i], segs[b_i]
                if seg_view[a] != seg_view[b]:
                    co[(min(a, b), max(a, b))] += 1
    uf = _UnionFind(s)
    sizes = np.array([m.size for m in seg_members])
    for (a, b), c in co.items():
        if c / (sizes[a] + sizes[b] - c) >= merge_iou:
            uf.union(a, b)
    root_of = [uf.find(k) for k in range(s)]
    votes: list[dict[int, set[str]]] = [defaultdict(set) for _ in range(n)]
    for k, members in enumerate(seg_members):
        r = root_of[k]
        for gi in members.tolist():
            votes[gi][r].add(seg_view[k])
    assign = np.full(n, -1, dtype=np.int64)
    obj_votes = np.zeros(n, dtype=np.int32)
    excl = np.zeros(n, dtype=bool) if exclude is None else np.asarray(exclude, dtype=bool)
    for i in range(n):
        if not votes[i] or excl[i]:
            continue
        r, vs = max(votes[i].items(), key=lambda kv: (len(kv[1]), -kv[0]))
        obj_votes[i] = len(vs)
        if len(vs) >= min_views and len(vs) >= bg_votes[i]:
            assign[i] = r
    # grow each label into unlabelled Gaussians that never looked like background (occluded faces,
    # interiors), but only inside the seed bounding box inflated by the growth radius
    if grow_radius is None:
        grow_radius = 2.5 * float(gs.meta.get("spacing", 0.1)) if gs.meta.get("spacing") else 0.2
    growable = (assign < 0) & (bg_votes == 0) & ~excl
    if growable.any():
        for root in np.unique(assign[assign >= 0]):
            seeds = np.nonzero(assign == root)[0]
            lo = means[seeds].min(0) - (grow_radius + 0.05)
            hi = means[seeds].max(0) + (grow_radius + 0.05)
            inside = growable & (assign < 0) & np.all((means >= lo) & (means <= hi), axis=1)
            for _ in range(grow_rounds):
                cand = np.nonzero(inside & (assign < 0))[0]
                if cand.size == 0:
                    break
                labelled = np.nonzero(assign == root)[0]
                d, _j = cKDTree(means[labelled]).query(means[cand], k=1)
                hit = d <= grow_radius
                if not hit.any():
                    break
                assign[cand[hit]] = root
    roots, counts = np.unique(assign[assign >= 0], return_counts=True)
    order = np.argsort(-counts)
    groups: list[LiftedGroup] = []
    object_ids = np.full(n, -1, dtype=np.int64)
    for j in order:
        r, c = int(roots[j]), int(counts[j])
        if c < min_gaussians:
            continue
        seg_list = [(v, sid) for (v, sid), k in seg_index.items() if root_of[k] == r]
        names: Counter[str] = Counter(nm for (v, sid) in seg_list if (nm := seg_names[seg_index[(v, sid)]]) is not None)
        object_ids[assign == r] = len(groups)
        groups.append(LiftedGroup(seg_list, c, names))
    return LiftResult(object_ids, groups)
