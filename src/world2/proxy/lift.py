"""Lift per-view 2D segments to per-Gaussian object ids.

1. Visibility per view from a z-buffer of projected Gaussian centres (no renderer needed).
2. Every (view, segment) is a set of visible Gaussians; sets that overlap across views are merged
   (union-find on Jaccard overlap) into candidate objects.
3. Gaussians are assigned by majority vote over views; background votes (label -1) count against.
4. Labels grow into unlabelled neighbours (occluded faces) that never received background votes.
"""

from __future__ import annotations

from collections import Counter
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
    *,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    """Front-most Gaussians per pixel. With a rendered depth map: ``z <= depth + tol``. Without one:
    a z-buffer of projected centres, min-filtered over the projected splat footprint so sparse
    centres still occlude what lies behind them."""
    from scipy.ndimage import minimum_filter

    ok = (z > 0.05) & cam.in_image(uv)
    u = np.clip(uv[:, 0].astype(int), 0, cam.w - 1)
    v = np.clip(uv[:, 1].astype(int), 0, cam.h - 1)
    if valid is not None:
        ok &= valid[v, u]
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
    from scipy.sparse import coo_matrix

    cam_by_name = {c.name: c for c in cams}
    spacing = float(gs.meta.get("spacing", 0.1) or 0.1)
    means = gs.means.detach().cpu().numpy().astype(np.float64)
    opac = gs.opacities.detach().cpu().numpy()
    n = means.shape[0]
    seg_index: dict[tuple[str, int], int] = {}
    seg_members: list[np.ndarray] = []
    seg_names: list[str | None] = []
    seg_view: list[str] = []
    seg_view_idx: list[int] = []
    rows: list[np.ndarray] = []  # Gaussian index of every (Gaussian, segment) incidence
    cols: list[np.ndarray] = []  # segment index of the same incidence
    bg_votes = np.zeros(n, dtype=np.int32)
    for vi, vm in enumerate(views):
        cam = cam_by_name[vm.name]
        uv, z = cam.project(means)
        vis = visible_mask(
            cam, means, uv, z, None if depths is None else depths.get(vm.name), depth_tol, spacing, valid=vm.valid
        ) & (opac > min_opacity)
        u = np.clip(uv[:, 0].astype(int), 0, cam.w - 1)
        v = np.clip(uv[:, 1].astype(int), 0, cam.h - 1)
        labels = vm.labels[v, u]
        bg_votes += (vis & (labels < 0)).astype(np.int32)
        hit = np.nonzero(vis & (labels >= 0))[0]
        if hit.size == 0:
            continue
        lab = labels[hit]
        order = np.argsort(lab, kind="stable")
        hit, lab = hit[order], lab[order]
        seg_ids, starts = np.unique(lab, return_index=True)
        base = len(seg_members)
        for j, (seg_id, idx) in enumerate(zip(seg_ids, np.split(hit, starts[1:]), strict=True)):
            seg_index[(vm.name, int(seg_id))] = base + j
            seg_members.append(idx)
            seg_names.append(vm.names.get(int(seg_id)))
            seg_view.append(vm.name)
            seg_view_idx.append(vi)
        rows.append(hit)
        cols.append(base + np.searchsorted(seg_ids, lab))
    s = len(seg_members)
    if s == 0:
        return LiftResult(np.full(n, -1, dtype=np.int64), [])
    # incidence matrix M (Gaussians × segments); M^T M counts shared Gaussians between segments
    r_all, c_all = np.concatenate(rows), np.concatenate(cols)
    m_inc = coo_matrix((np.ones(r_all.size, dtype=np.int32), (r_all, c_all)), shape=(n, s)).tocsr()
    co = (m_inc.T @ m_inc).tocoo()
    view_of = np.asarray(seg_view_idx)
    sizes = np.array([m.size for m in seg_members])
    a, b, c = co.row, co.col, co.data
    pair = (a < b) & (view_of[a] != view_of[b])
    a, b, c = a[pair], b[pair], c[pair]
    uf = _UnionFind(s)
    merge = c / (sizes[a] + sizes[b] - c) >= merge_iou
    for ai, bi in zip(a[merge].tolist(), b[merge].tolist(), strict=True):
        uf.union(ai, bi)
    root_of = [uf.find(k) for k in range(s)]
    # votes: a Gaussian sits in at most one segment per view, so the number of segments of a root
    # it belongs to equals the number of views voting for that root
    roots_u, root_idx = np.unique(np.asarray(root_of), return_inverse=True)
    n_roots = int(roots_u.size)
    seg_to_root = coo_matrix((np.ones(s, dtype=np.int32), (np.arange(s), root_idx)), shape=(s, n_roots))
    votes = (m_inc @ seg_to_root).tocoo()
    # best root per Gaussian: most views, ties → smallest root id (encoded in one sortable key)
    key = votes.data.astype(np.int64) * (n_roots + 1) + (n_roots - votes.col.astype(np.int64))
    best = np.zeros(n, dtype=np.int64)
    np.maximum.at(best, votes.row, key)
    n_votes = best // (n_roots + 1)
    best_root = roots_u[np.minimum(n_roots - best % (n_roots + 1), n_roots - 1)]
    excl = np.zeros(n, dtype=bool) if exclude is None else np.asarray(exclude, dtype=bool)
    ok = (best > 0) & ~excl & (n_votes >= min_views) & (n_votes >= bg_votes)
    assign = np.where(ok, best_root, -1).astype(np.int64)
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
    # np.unique returns roots in ascending order. Preserve that tie break for
    # equal-size groups so object IDs do not depend on the platform's sort.
    order = np.argsort(-counts, kind="stable")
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
