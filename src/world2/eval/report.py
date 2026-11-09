"""Collect per-stage metrics.json files into one report (json + markdown).

The eval kernel mounts every upstream kernel of a scene's chain and calls :func:`write_report`; the same
``report.json`` rendered with :func:`to_markdown` is the per-scene results page (``docs/results/<scene>.md``):
a header block, where each stage came from (kernel, version, commit), the M1–M6 scoreboard, the planning
protocol with its ablation columns (ADR-014), the refiner LPIPS table, then every stage's flattened metrics.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from world2.common.io import load_json, save_json

STAGES = (
    "recon",
    "proxy",
    "name_objects",
    "rollouts",
    "jepa_features",
    "jepa_train",
    "jepa_plan_eval",
    "refiner_probe",
    "refiner_train",
    "refiner_eval",
)

# plan-eval protocol columns: metrics key → column title (ADR-014: the headline is `planning`)
PLANNING_PROTOCOLS = (
    ("planning", "headline"),
    ("planning_noreloc", "no re-localisation"),
    ("planning_head", "pose-head heading"),
    ("planning_gt", "true pose"),
)


def find_metrics(artifacts: Path, stage: str, scene: str) -> Path | None:
    """``metrics.json`` of a stage: under ``<artifacts>/<stage>/<scene>/`` (a workspace), under the
    layout ``kaggle kernels output`` pulls (``<root>/<stage>/<scene>/artifacts/<stage>/<scene>/``),
    or through ``find_input`` (mounted upstream kernel outputs inside the eval kernel)."""
    candidates = [
        artifacts / stage / scene / "metrics.json",
        artifacts / stage / scene / "artifacts" / stage / scene / "metrics.json",
    ]
    for p in candidates:
        if p.exists():
            return p
    from world2.common.paths import Workspace
    from world2.kaggle.artifacts import find_input

    d = find_input(stage, scene, Workspace(artifacts.parent))
    if d is not None and (d / "metrics.json").exists():
        return d / "metrics.json"
    return None


def kernel_of(path: Path | str) -> str | None:
    """The Kaggle kernel (or dataset) a mounted file belongs to: ``<user>/<slug>`` from
    ``/kaggle/input/notebooks/<user>/<slug>/…`` or ``/kaggle/input/datasets/<user>/<slug>/…``."""
    parts = Path(path).parts
    for key in ("notebooks", "datasets"):
        if key in parts:
            i = parts.index(key)
            if len(parts) > i + 2:
                return f"{parts[i + 1]}/{parts[i + 2]}"
    return None


def collect(artifacts: Path, scene: str, versions: dict[str, Any] | None = None) -> dict[str, Any]:
    """Every stage's ``metrics.json`` plus where it came from (``sources[stage]``: path, kernel slug, the
    stage's commit / status / finish time from its manifest, and the kernel version when ``versions``
    names it — Kaggle mounts the latest version of a kernel source, so the version is passed in by the
    push: ``-o kernel_versions.<stage>=<N>``)."""
    from world2.kaggle.artifacts import git_commit, read_manifest

    report: dict[str, Any] = {
        "scene": scene,
        "generated": {"commit": git_commit(), "when": datetime.now(UTC).isoformat(timespec="seconds")},
        "stages": {},
        "sources": {},
    }
    versions = {str(k): v for k, v in (versions or {}).items()}
    for stage in STAGES:
        p = find_metrics(Path(artifacts), stage, scene)
        if p is None:
            continue
        report["stages"][stage] = load_json(p)
        m = read_manifest(p.parent) or {}
        src: dict[str, Any] = {
            "path": str(p),
            "kernel": kernel_of(p),
            "commit": m.get("commit"),
            "status": m.get("status"),
            "finished": m.get("finished"),
        }
        if stage in versions:
            src["version"] = versions[stage]
        report["sources"][stage] = src
    return report


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, list):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return str(v)


def flatten(m: dict[str, Any], prefix: str = "", depth: int = 2, max_list: int = 8) -> list[tuple[str, Any]]:
    """Scalars, short lists of scalars, and nested dicts up to ``depth`` levels as ``a.b.c`` rows."""
    rows: list[tuple[str, Any]] = []
    for k, v in m.items():
        key = f"{prefix}{k}"
        if isinstance(v, (int, float, str, bool)) or (
            isinstance(v, list) and 0 < len(v) <= max_list and all(isinstance(x, (int, float, bool)) for x in v)
        ):
            rows.append((key, v))
        elif isinstance(v, dict) and depth > 0:
            rows.extend(flatten(v, key + ".", depth - 1, max_list))
    return rows


# ---- summary tables -----------------------------------------------------------------------------------


def _get(m: dict[str, Any] | None, *keys: str, default: Any = None) -> Any:
    """``_get(m, "a", "b")`` → ``m["a"]["b"]`` or ``default``."""
    cur: Any = m
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def _num(v: Any, fmt: str = "{:.3g}", default: str = "—") -> str:
    if v is None or isinstance(v, bool):
        return default
    try:
        return fmt.format(float(v))
    except (TypeError, ValueError):
        return str(v)


def _pct(v: Any) -> str:
    return "—" if v is None else f"{-100 * float(v):+.0f} %"


def _yes(v: Any) -> str:
    return "—" if v is None else ("yes" if v else "no")


def _count(rate: Any, n: Any) -> str:
    if rate is None or n is None:
        return "—"
    return f"{round(float(rate) * int(n))} / {int(n)}"


def _success(p: dict[str, Any]) -> str:
    """``k / n`` plus the Wilson 95 % interval when the run carries one (pooled seeds, Part H)."""
    s = _count(p.get("success_rate"), p.get("n_goals"))
    ci = p.get("wilson95")
    if isinstance(ci, list) and len(ci) == 2 and s != "—":
        s += f" (95 % {100 * float(ci[0]):.0f}–{100 * float(ci[1]):.0f} %)"
    return s


def _per_seed(p: dict[str, Any]) -> str:
    seeds = p.get("per_seed")
    if not isinstance(seeds, list) or not seeds:
        return "—"
    return " · ".join(f"s{s.get('seed')}: {_count(s.get('success_rate'), s.get('n_goals'))}" for s in seeds)


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    out.append("")
    return out


def _source(report: dict[str, Any], stage: str) -> dict[str, Any]:
    s = report.get("sources", {}).get(stage)
    return s if isinstance(s, dict) else ({"path": s} if s else {})


def _stage_label(report: dict[str, Any], stage: str) -> str:
    """``kernel vN`` when known, else the stage name."""
    s = _source(report, stage)
    k = s.get("kernel")
    if not k:
        return stage
    name = str(k).split("/")[-1]
    return f"`{name}` v{s['version']}" if s.get("version") is not None else f"`{name}`"


def sources_table(report: dict[str, Any]) -> list[str]:
    rows = []
    for stage in report.get("stages", {}):
        s = _source(report, stage)
        commit = str(s.get("commit") or "—")
        rows.append(
            [
                stage,
                f"`{s['kernel']}`" if s.get("kernel") else "—",
                str(s["version"]) if s.get("version") is not None else "—",
                commit[:12] if commit != "—" else commit,
                str(s.get("status") or "—"),
                str(s.get("finished") or "—")[:19].replace("T", " "),
            ]
        )
    return _table(["stage", "kernel", "version", "commit", "status", "finished (UTC)"], rows)


def _mm(v: Any) -> str:
    """metres → millimetres with two decimals."""
    return "—" if v is None else _num(1e3 * float(v), "{:.2f}")


def _f0(v: Any) -> str:
    return _num(v, "{:,.0f}")


def _f2(v: Any) -> str:
    return _num(v, "{:.2f}")


def scoreboard(report: dict[str, Any]) -> list[list[str]]:
    """``[milestone, stage, metric, value]`` rows for the stages present in the report."""
    st = report.get("stages", {})
    rows: list[list[str]] = []

    def add(m: str, stage: str, metric: str, value: str) -> None:
        if stage in st:
            rows.append([m, stage, metric, value])

    r = st.get("recon")
    if r:
        add("M1", "recon", "PSNR / SSIM (held-out views)", f"{_f2(r.get('psnr'))} / {_num(r.get('ssim'))}")
        gauss, steps, views = _f0(r.get("n_gaussians")), _f0(r.get("steps")), _f0(r.get("n_views"))
        add("M1", "recon", "Gaussians · steps · views scored", f"{gauss} · {steps} · {views}")
    p = st.get("proxy")
    if p:
        objs, dyn, layout = _f0(p.get("n_objects")), _f0(p.get("n_dynamic")), p.get("layout", "room")
        add("M2", "proxy", "objects (dynamic) · layout", f"{objs} ({dyn}) · {layout}")
        med, before, after = (
            _num(p.get("mask_agreement_median")),
            _num(p.get("mask_agreement_before")),
            _num(p.get("mask_agreement")),
        )
        add("M2", "proxy", "median mask IoU (mean before → after refinement)", f"{med} ({before} → {after})")
        ss = _get(p, "sim_sanity", default={}) or {}
        pen, speed = _mm(ss.get("max_penetration")), _mm(ss.get("max_speed"))
        add("M2", "proxy", "settles (max penetration mm, speed mm/s)", f"{_yes(ss.get('ok'))} ({pen}, {speed})")
    n = st.get("name_objects")
    if n:
        classes = _get(n, "classes", default={}) or {}
        top = ", ".join(f"{k} {v}" for k, v in list(classes.items())[:6])
        value = f"{_f0(n.get('n_named'))} of {_f0(n.get('n_objects'))}" + (f" ({top})" if top else "")
        add("M2", "name_objects", "named objects (CLIP, ADR-015)", value)
    ro = st.get("rollouts")
    if ro:
        a = _get(ro, "actions", default={}) or {}
        n_ro = int(ro.get("n_rollouts") or 0)
        per = _f0(int(a["n_frames"]) // n_ro) if a.get("n_frames") and n_ro else "—"
        add("M3", "rollouts", "rollouts × frames", f"{_f0(ro.get('n_rollouts'))} × {per}")
        ss = _get(ro, "sim_sanity", default={}) or {}
        det, ok, pen = _yes(ss.get("deterministic")), _yes(ss.get("ok")), _mm(ss.get("max_penetration"))
        add("M3", "rollouts", "deterministic · settles · max penetration (mm)", f"{det} · {ok} · {pen}")
        if a:
            turn = _num(100 * a.get("turning_frac", 0), "{:.0f}")
            stop = _num(100 * a.get("stopped_frac", 0), "{:.0f}")
            blocked = _num(100 * a.get("blocked_frac", 0), "{:.1f}")
            add("M3", "rollouts", "turning · stopped · blocked frames", f"{turn} % · {stop} % · {blocked} %")
    f = st.get("jepa_features")
    if f:
        enc, dim, fin = _f0(f.get("n_rollouts")), _f0(f.get("latent_dim")), _yes(f.get("finite"))
        add("M4", "jepa_features", "rollouts encoded · latent dim · finite", f"{enc} · {dim} · {fin}")
    t = st.get("jepa_train")
    if t:
        detail = f"{_f0(t.get('steps'))} steps, {_f0(t.get('n_val_windows'))} held-out windows"
        add(
            "M4",
            "jepa_train",
            "held-out latent error vs copy-last at h = 4 (gate ≥ 30 % better)",
            f"{_pct(t.get('improvement_at_h4'))} ({detail})",
        )
        if _get(t, "pose", "available"):
            pose = f"{_num(t.get('pose_err_m'))} / {_num(t.get('pose_err_deg'), '{:.1f}')}"
            add("M4", "jepa_train", "pose head at the horizon (m / °; gate < 0.3 m)", pose)
        if _get(t, "blocked", "available"):
            prec, rec = _f2(_get(t, "blocked", "precision")), _f2(_get(t, "blocked", "recall"))
            value = f"{_num(t.get('blocked_auroc'))} (precision {prec}, recall {rec})"
            add("M4", "jepa_train", "blocked-step head AUROC held-out (gate ≥ 0.8)", value)
    pe = st.get("jepa_plan_eval")
    if pe:
        c = _get(pe, "critic", default={}) or {}
        parts = " / ".join(_f2(c.get(k)) for k in ("auroc_shuffle", "auroc_reverse", "auroc_wrong_actions"))
        add(
            "M4",
            "jepa_plan_eval",
            "critic AUROC (gate ≥ 0.8; shuffle / reverse / wrong actions)",
            f"{_num(c.get('auroc_mean'))} ({parts})",
        )
        ho = _get(pe, "held_out", default={}) or {}
        if ho:
            both = f"{_pct(_get(ho, 'window', 'improvement_at_h4'))} / {_pct(_get(ho, 'rollout', 'improvement_at_h4'))}"
            note = (
                " (trained with the window split: both splits saw every rollout)"
                if ho.get("trained_split") == "window"
                else ""
            )
            add("M4", "jepa_plan_eval", "held-out improvement at h = 4 by window / by rollout", both + note)
        pl = _get(pe, "planning", default={}) or {}
        proto = pl or (_get(pe, "protocol", default={}) or {})
        label = f" ({protocol_label(proto)})" if proto else ""
        seeds = f" over {int(pl['n_seeds'])} seeds" if pl.get("n_seeds") else ""
        add(
            "M4",
            "jepa_plan_eval",
            "planning success, headline protocol (gate ≥ 50 %)",
            f"**{_success(pl)}** dead-reckoned{seeds}{label}",
        )
        gt = _get(pe, "planning_gt", default={}) or {}
        if gt.get("success_rate") is not None:
            astar = _count(pl.get("astar_success_rate"), pl.get("n_goals"))
            value = f"{_success(gt)} · {astar}"
            add("M4", "jepa_plan_eval", "planning success, true-pose ablation · A*", value)
        if _get(pl, "blocked_head", "auroc") is not None:
            rule = "in the dead-reckoning rule" if pl.get("blocked_head_rule", True) else "diagnostic only"
            au = _num(_get(pl, "blocked_head", "auroc"))
            add("M4", "jepa_plan_eval", f"blocked-step head closed-loop AUROC ({rule})", au)
        c2 = _get(pe, "critic", default={}) or {}
        if c2.get("clips") == "held_out":
            clips = f"{_f0(c2.get('n_clips'))} held-out rollouts (never trained on)"
            add("M4", "jepa_plan_eval", "critic clips", clips)
    pr = st.get("refiner_probe")
    if pr:
        value = f"{_f2(pr.get('peak_gb'))} · {_f2(pr.get('s_per_step'))}"
        add("M5", "refiner_probe", "peak GB · s/step (gate < 14 GB, < 8 s)", value)
    rt = st.get("refiner_train")
    if rt:
        steps = f"{_f0(rt.get('step'))} / {_f0(rt.get('steps_requested', rt.get('steps')))}"
        loss = f"{_num(rt.get('val_start'))} → {_num(rt.get('val_end'))}"
        value = f"{steps} · {_f2(rt.get('s_per_step'))} · {_f2(rt.get('peak_gb'))} · {loss}"
        add("M5", "refiner_train", "LoRA steps · s/step · peak GB · held-out velocity loss", value)
    re_ = st.get("refiner_eval")
    if re_:
        wins = f"{_f0(re_.get('wins'))} / {_f0(re_.get('n_clips'))} clips"
        lp = f"**{_num(re_.get('lpips_refined'))} vs {_num(re_.get('lpips_proxy'))}**"
        value = f"{lp} ({wins}; VAE round trip {_num(re_.get('lpips_vae_roundtrip'))})"
        add("M5", "refiner_eval", "LPIPS refined vs proxy (gate: refined < proxy)", value)
        refined = f"{_num(re_.get('psnr_refined'), '{:.1f}')} / {_f2(re_.get('ssim_refined'))}"
        proxy = f"{_num(re_.get('psnr_proxy'), '{:.1f}')} / {_f2(re_.get('ssim_proxy'))}"
        speed = f"{_num(re_.get('infer_s_per_clip'), '{:.1f}')} · {_f2(re_.get('peak_gb'))}"
        add(
            "M5",
            "refiner_eval",
            "PSNR / SSIM refined vs proxy · s per clip · peak GB",
            f"{refined} vs {proxy} · {speed}",
        )
    return rows


def protocol_label(p: dict[str, Any]) -> str:
    """``dead-reckoned · heading from the commanded rotation · re-localisation every 5 steps · …``."""
    bits = []
    loc = p.get("localization")
    if loc:
        bits.append("dead-reckoned" if loc == "deadreckon" else str(loc))
    if p.get("yaw_source"):
        src = "the commanded rotation" if p["yaw_source"] == "command" else "the pose head"
        bits.append(f"heading from {src}")
    every = _get(p, "reloc", "every", default=p.get("reloc_every"))
    if every:
        bits.append(f"re-localisation every {int(every)} steps")
    elif loc == "deadreckon":
        bits.append("no re-localisation")
    if p.get("backoff_after"):
        bits.append(f"back-off after {int(p['backoff_after'])} blocked steps")
    if p.get("blocked_head_rule") is False:
        bits.append("blocked head diagnostic only")
    if p.get("n_seeds"):
        bits.append(f"{int(p['n_seeds'])} seeds × {int(p['n_goals']) // int(p['n_seeds'])} goals")
    img = p.get("image")
    if isinstance(img, list) and len(img) == 2:
        bits.append(f"{int(img[0])} × {int(img[1])} observations")
    return " · ".join(bits)


def _drift_reloc(p: dict[str, Any]) -> str:
    if p.get("mean_drift_before_reloc_m") is None:
        return "—"
    return f"{_num(p.get('mean_drift_before_reloc_m'))} → {_num(p.get('mean_drift_after_reloc_m'))}"


def _counts(p: dict[str, Any]) -> str:
    return " · ".join(_f0(p.get(k)) for k in ("total_relocs", "total_backoffs", "total_replans"))


def planning_table(pe: dict[str, Any]) -> list[str]:
    """One column per protocol the plan-eval kernel ran (headline + ablations), one row per statistic."""
    cols = [(k, title) for k, title in PLANNING_PROTOCOLS if isinstance(pe.get(k), dict)]
    for k in pe:  # ablations with names outside the fixed list
        if k.startswith("planning_") and isinstance(pe[k], dict) and all(k != c for c, _ in cols):
            cols.append((k, k[len("planning_") :]))
    if not cols:
        return []
    specs: list[tuple[str, Callable[[dict[str, Any]], str]]] = [
        ("success (Wilson 95 %)", _success),
        ("per seed", _per_seed),
        ("localisation", lambda p: str(p.get("localization", "—"))),
        ("heading source", lambda p: str(p.get("yaw_source", "—"))),
        ("re-localisation every (steps)", lambda p: _f0(_get(p, "reloc", "every"))),
        (
            "mean closest approach (m) from mean start",
            lambda p: f"{_num(p.get('mean_closest'))} from {_num(p.get('mean_start_dist'))}",
        ),
        (
            "estimate drift at the end (m / °)",
            lambda p: f"{_num(p.get('mean_drift_m'))} / {_num(p.get('mean_drift_deg'), '{:.1f}')}",
        ),
        ("drift before → after a correction (m)", _drift_reloc),
        ("corrections · back-offs · re-plans", _counts),
        ("blocked moves", lambda p: _f0(p.get("total_blocked_moves"))),
        ("one-step pose error (m)", lambda p: _num(p.get("mean_pose_err_1step_m"))),
        ("blocked head closed-loop AUROC", lambda p: _num(_get(p, "blocked_head", "auroc"))),
        (
            "blocked head on refused steps: mean p · best CEM sample",
            lambda p: (
                f"{_num(_get(p, 'blocked_head_diag', 'p_refused_mean'))} · "
                f"{_num(_get(p, 'blocked_head_diag', 'p_max_refused_mean'))}"
                if _get(p, "blocked_head_diag", "available")
                else "—"
            ),
        ),
        ("A* baseline", lambda p: _count(p.get("astar_success_rate"), p.get("n_goals"))),
    ]
    rows = [[name, *[fn(pe[k]) for k, _ in cols]] for name, fn in specs]
    rows = [r for r in rows if any(v != "—" for v in r[1:])]
    return _table(["", *[title for _, title in cols]], rows)


def refiner_table(re_: dict[str, Any]) -> list[str]:
    variants = [k[len("lpips_refined_") :] for k in re_ if k.startswith("lpips_refined_")]
    cols: list[tuple[str, str | None]] = [("refined", "")]
    cols += [(f"refined ({v})", f"_{v}") for v in variants]
    cols += [("proxy", None), ("VAE round trip", None)]
    rows = []
    for metric in ("lpips", "psnr", "ssim"):
        row = [metric.upper()]
        for title, suf in cols:
            if suf is None:
                key = f"{metric}_proxy" if title == "proxy" else f"{metric}_vae_roundtrip"
            else:
                key = f"{metric}_refined{suf}"
            row.append(_num(re_.get(key), "{:.1f}" if metric == "psnr" else "{:.3f}"))
        rows.append(row)
    n = _f0(re_.get("n_clips"))
    wins = [f"{_f0(re_.get('wins'))} / {n}"] + [f"{_f0(re_.get(f'wins_{v}'))} / {n}" for v in variants]
    rows.append(["clips with LPIPS below the proxy", *wins, "—", "—"])
    return _table(["", *[t for t, _ in cols]], rows)


def to_markdown(report: dict[str, Any], title: str | None = None) -> str:
    # pipeline order, whatever order the JSON came back in (save_json sorts keys)
    st = dict(sorted(report.get("stages", {}).items(), key=lambda kv: STAGES.index(kv[0]) if kv[0] in STAGES else 99))
    report = {**report, "stages": st}
    gen = report.get("generated", {}) or {}
    when = str(gen.get("when") or datetime.now(UTC).isoformat())[:10]
    found = ", ".join(st) or "none"
    at = f" (eval at commit `{str(gen['commit'])[:12]}`)" if gen.get("commit") else ""
    lines = [f"# {title or 'Results — ' + str(report['scene'])}", ""]
    lines += [
        f"- **Status:** generated by `world2 report` from the eval kernel's `report.json` ({len(st)} stages found: "
        f"{found}); every number comes from a stage's `metrics.json`, nothing is typed by hand",
        f"- **Last updated:** {when}{at}",
        "- **Related:** `docs/03-eval-plan.md` (gates), `docs/results/README.md` (images and commentary), "
        "`docs/02-kaggle-orchestration.md` (kernel history), `memory/SESSION_LOG.md`",
        "",
    ]
    if report.get("sources"):
        lines += [
            "## Sources",
            "",
            "Which kernel output each stage of this page reflects (the chain the eval kernel mounted).",
            "",
        ]
        lines += sources_table(report)
    rows = scoreboard(report)
    if rows:
        lines += ["## Scoreboard", ""]
        lines += _table(["M", "stage", "metric", "value"], rows)
    pe = st.get("jepa_plan_eval")
    if isinstance(pe, dict) and isinstance(pe.get("planning"), dict):
        lines += ["## Planning protocol and ablations (M4)", ""]
        lines.append(
            f"Headline ({_stage_label(report, 'jepa_plan_eval')}): {protocol_label(pe['planning'])}. "
            "Success = the robot base within 0.5 m of the goal; dead reckoning never reads the simulator's pose "
            "(ADR-010 / ADR-014); the true-pose column is the ablation."
        )
        lines.append("")
        lines += planning_table(pe)
    re_ = st.get("refiner_eval")
    if isinstance(re_, dict) and re_.get("lpips_refined") is not None:
        lines += ["## Refiner (M5)", ""]
        size = f" at {_f0(re_.get('width'))} × {_f0(re_.get('height'))}" if re_.get("width") else ""
        clip = f"{_f0(re_.get('frames'))}-frame clip" if re_.get("frames") else "clip"
        lines.append(
            f"{_stage_label(report, 'refiner_eval')}: {re_.get('gate', '')} — "
            f"{_num(re_.get('infer_s_per_clip'), '{:.1f}')} s per {clip}{size}, peak {_f2(re_.get('peak_gb'))} GB."
        )
        lines.append("")
        lines += refiner_table(re_)
    lines += ["## All metrics per stage", ""]
    for stage, m in st.items():
        lines.append(f"### {stage}")
        lines.append("")
        lines.append("| metric | value |")
        lines.append("|---|---|")
        for k, v in flatten(m):
            lines.append(f"| {k} | {_fmt(v)} |")
        lines.append("")
    return "\n".join(lines)


def write_report(artifacts: Path, scene: str, out_dir: Path, versions: dict[str, Any] | None = None) -> dict[str, Any]:
    rep = collect(artifacts, scene, versions)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "report.json", rep)
    (out_dir / "report.md").write_text(to_markdown(rep), encoding="utf-8")
    return rep
