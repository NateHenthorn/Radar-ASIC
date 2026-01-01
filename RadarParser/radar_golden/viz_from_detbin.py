"""
Tracker-only visualization from a .detbin stream.

Produces:
- config.json
- summary.json
- det_scatter.png         (range vs velocity, colored by time)
- tracks_overlay.png      (confirmed tracks as lines)
- tracks.csv              (all track points)

Usage:
python -m radar_golden.viz_from_detbin out\\dets_mapped.detbin --base <recording_base> --out runs\\run1 ...
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt


# ----------------------------
# Utilities
# ----------------------------

def _mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")

def _safe_float(x: Any, default: float = float("nan")) -> float:
    try:
        return float(x)
    except Exception:
        return default


# ----------------------------
# Track point schema (simple)
# ----------------------------

@dataclass
class TrackPoint:
    frame: int
    t_sec: float
    track_id: int
    confirmed: bool
    r_m: float
    v_mps: float
    snr_db: float
    hits: int
    misses: int
    age: int


# ----------------------------
# Import your existing tracker runner
# ----------------------------
# This expects you already have radar_golden/track_from_detbin.py
# with a function we can call. If not, we’ll adapt at the bottom.
try:
    from radar_golden import track_from_detbin as tfd  # type: ignore
except Exception as e:
    tfd = None
    _IMPORT_ERR = e
else:
    _IMPORT_ERR = None


def _run_tracker_collect_points(args: argparse.Namespace) -> Tuple[List[TrackPoint], Dict[str, Any]]:
    """
    Runs your tracker over detbin and collects per-frame track states.

    Strategy:
    - Prefer calling an internal function if it exists (run_tracker / process_detbin / etc.)
    - Otherwise, fall back to parsing printed output (last resort)
    """
    if tfd is None:
        raise RuntimeError(f"Failed to import radar_golden.track_from_detbin: {_IMPORT_ERR}")

    # ---- Best case: your module exposes a callable "run" or "main-like" API.
    # We try a few common names. If none exist, we’ll parse stdout.
    candidate_fns = [
        "run_tracker", "run", "track_from_detbin", "process", "process_detbin",
        "run_from_detbin", "track"
    ]
    fn = None
    for name in candidate_fns:
        if hasattr(tfd, name):
            fn = getattr(tfd, name)
            break

    # Meta is optional; we’ll store at least timing if possible.
    meta: Dict[str, Any] = {}

    if fn is not None:
        # We expect (points, meta) OR (tracks_by_frame, meta) OR similar.
        # Because we don't know your exact signature, we pass args in the most flexible way:
        try:
            out = fn(
                detbin=str(args.detbin),
                base=args.base,
                warmup=args.warmup,
                confirmed_only=False,   # we want all points for plotting, filter later
                print_all=False,
                best=args.best,
                gate_r=args.gate_r,
                gate_v=args.gate_v,
                confirm_hits=args.confirm_hits,
                delete_misses=args.delete_misses,
                alpha=args.alpha,
                beta=args.beta,
                max_tracks=args.max_tracks,
                create_snr_db=args.create_snr_db,
                init_hits=args.init_hits,
                init_window=args.init_window,
                init_gate_r=args.init_gate_r,
                init_gate_v=args.init_gate_v,
            )
        except TypeError:
            # If signature mismatch, fall back to parsing stdout.
            out = None

        if out is not None:
            # Try to interpret common return shapes
            if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict):
                data, meta = out
            else:
                data = out

            points: List[TrackPoint] = []

            # Common: list[TrackPoint] already
            if data and isinstance(data, list) and hasattr(data[0], "__dict__"):
                # might be your own dataclass objects
                for p in data:
                    d = p.__dict__
                    points.append(
                        TrackPoint(
                            frame=int(d.get("frame", d.get("frame_idx", 0))),
                            t_sec=_safe_float(d.get("t_sec", d.get("time_sec", 0.0))),
                            track_id=int(d.get("id", d.get("track_id", 0))),
                            confirmed=bool(d.get("confirmed", d.get("is_confirmed", True))),
                            r_m=_safe_float(d.get("r_m", d.get("range_m", d.get("r", float("nan"))))),
                            v_mps=_safe_float(d.get("v_mps", d.get("vel_mps", d.get("v", float("nan"))))),
                            snr_db=_safe_float(d.get("snr_db", d.get("snr", float("nan")))),
                            hits=int(d.get("hits", 0)),
                            misses=int(d.get("miss", d.get("misses", 0))),
                            age=int(d.get("age", 0)),
                        )
                    )
                return points, meta

            # Common: dict[frame] -> list[tracks]
            if isinstance(data, dict):
                # try keys as frames
                for k, tracks in data.items():
                    frame = int(k)
                    if not isinstance(tracks, list):
                        continue
                    for tr in tracks:
                        d = tr if isinstance(tr, dict) else getattr(tr, "__dict__", {})
                        points.append(
                            TrackPoint(
                                frame=frame,
                                t_sec=_safe_float(d.get("t_sec", d.get("time_sec", frame * _safe_float(meta.get("frame_time_sec", 0.1), 0.1)))),
                                track_id=int(d.get("id", d.get("track_id", 0))),
                                confirmed=bool(d.get("confirmed", True)),
                                r_m=_safe_float(d.get("r_m", d.get("r", float("nan")))),
                                v_mps=_safe_float(d.get("v_mps", d.get("v", float("nan")))),
                                snr_db=_safe_float(d.get("snr_db", d.get("snr", float("nan")))),
                                hits=int(d.get("hits", 0)),
                                misses=int(d.get("miss", d.get("misses", 0))),
                                age=int(d.get("age", 0)),
                            )
                        )
                return points, meta

            # If we can't interpret, fall through to stdout parsing.
            # (We'll do it below.)
            pass

    # ---- Fallback: parse stdout by re-running the module's CLI, capturing output.
    # We avoid this if possible, but it works even if track_from_detbin only prints.
    import subprocess
    cmd = [
        "python", "-m", "radar_golden.track_from_detbin",
        str(args.detbin),
        "--base", args.base,
        "--warmup", str(args.warmup),
        "--print-all",
        # we want all tracks printed so we can parse them
        "--gate-r", str(args.gate_r),
        "--gate-v", str(args.gate_v),
        "--confirm-hits", str(args.confirm_hits),
        "--delete-misses", str(args.delete_misses),
        "--max-tracks", str(args.max_tracks),
    ]
    if args.create_snr_db is not None:
        cmd += ["--create-snr-db", str(args.create_snr_db)]
    if args.init_hits is not None:
        cmd += ["--init-hits", str(args.init_hits)]
    if args.init_window is not None:
        cmd += ["--init-window", str(args.init_window)]
    if args.init_gate_r is not None:
        cmd += ["--init-gate-r", str(args.init_gate_r)]
    if args.init_gate_v is not None:
        cmd += ["--init-gate-v", str(args.init_gate_v)]
    if args.alpha is not None:
        cmd += ["--alpha", str(args.alpha)]
    if args.beta is not None:
        cmd += ["--beta", str(args.beta)]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    text = proc.stdout.splitlines()

    # Parse lines like:
    # t=  14.40s frame= 144  CONF id=77 r= 4.97m v= -0.09m/s age=18 hits=9 miss=0
    import re
    pat = re.compile(
        r"t=\s*(?P<t>[-\d\.]+)s\s+frame=\s*(?P<frame>\d+)\s+"
        r"(?P<conf>CONF)\s+id=(?P<id>\d+)\s+r=\s*(?P<r>[-\d\.]+)m\s+"
        r"v=\s*(?P<v>[-\d\.]+)m/s\s+age=(?P<age>\d+)\s+hits=(?P<hits>\d+)\s+miss=(?P<miss>\d+)"
    )

    points: List[TrackPoint] = []
    for line in text:
        m = pat.search(line)
        if not m:
            continue
        points.append(
            TrackPoint(
                frame=int(m.group("frame")),
                t_sec=float(m.group("t")),
                track_id=int(m.group("id")),
                confirmed=True,
                r_m=float(m.group("r")),
                v_mps=float(m.group("v")),
                snr_db=float("nan"),
                hits=int(m.group("hits")),
                misses=int(m.group("miss")),
                age=int(m.group("age")),
            )
        )

    # best-effort meta
    meta["frame_time_sec"] = 0.1
    return points, meta


# ----------------------------
# Plotting
# ----------------------------

def _plot_det_scatter(points: List[TrackPoint], out_png: Path) -> None:
    # For detbin we don't have raw detections, only track states.
    # So this plot is "track-point scatter" colored by time.
    if not points:
        return

    t = [p.t_sec for p in points]
    r = [p.r_m for p in points]
    v = [p.v_mps for p in points]

    plt.figure()
    sc = plt.scatter(v, r, c=t, s=8)
    plt.colorbar(sc, label="time (s)")
    plt.xlabel("velocity (m/s)")
    plt.ylabel("range (m)")
    plt.title("Track points (all) in range–velocity space")
    plt.gca().invert_yaxis()  # optional: comment out if you hate it
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def _plot_tracks_overlay(points: List[TrackPoint], out_png: Path, confirmed_only: bool = True) -> None:
    if not points:
        return

    # group by track_id
    by_id: Dict[int, List[TrackPoint]] = {}
    for p in points:
        if confirmed_only and not p.confirmed:
            continue
        by_id.setdefault(p.track_id, []).append(p)

    if not by_id:
        return

    plt.figure()
    # also draw faint background points
    plt.scatter([p.v_mps for p in points], [p.r_m for p in points], s=6, alpha=0.15)

    for tid, pts in sorted(by_id.items(), key=lambda kv: len(kv[1]), reverse=True):
        pts = sorted(pts, key=lambda p: p.frame)
        plt.plot([p.v_mps for p in pts], [p.r_m for p in pts], linewidth=1.5, label=f"id={tid} (n={len(pts)})")

    plt.xlabel("velocity (m/s)")
    plt.ylabel("range (m)")
    plt.title("Confirmed tracks overlay (range–velocity)")
    plt.gca().invert_yaxis()
    if len(by_id) <= 12:
        plt.legend(fontsize=8, loc="best")
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def _write_tracks_csv(points: List[TrackPoint], out_csv: Path) -> None:
    import csv
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t_sec", "track_id", "confirmed", "r_m", "v_mps", "snr_db", "hits", "misses", "age"])
        for p in points:
            w.writerow([p.frame, p.t_sec, p.track_id, int(p.confirmed), p.r_m, p.v_mps, p.snr_db, p.hits, p.misses, p.age])


# ----------------------------
# Main
# ----------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Visualization from .detbin (tracker-only).")
    ap.add_argument("detbin", type=str, help="Path to .detbin file")
    ap.add_argument("--base", required=True, type=str, help="Recording base name (no extension)")
    ap.add_argument("--out", required=True, type=str, help="Output run folder")

    # Mirror your tracker args (subset)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--best", type=str, default="snr", choices=["age", "nearest", "snr"])

    ap.add_argument("--gate-r", type=float, default=0.5)
    ap.add_argument("--gate-v", type=float, default=1.0)
    ap.add_argument("--confirm-hits", type=int, default=2)
    ap.add_argument("--delete-misses", type=int, default=5)

    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--max-tracks", type=int, default=16)

    ap.add_argument("--create-snr-db", type=float, default=None)

    ap.add_argument("--init-hits", type=int, default=None)
    ap.add_argument("--init-window", type=int, default=None)
    ap.add_argument("--init-gate-r", type=float, default=None)
    ap.add_argument("--init-gate-v", type=float, default=None)

    return ap


def main() -> int:
    args = build_argparser().parse_args()
    out_dir = Path(args.out)
    _mkdir(out_dir)

    # Save config immediately
    _write_json(out_dir / "config.json", vars(args))

    points, meta = _run_tracker_collect_points(args)

    # Write artifacts
    _write_tracks_csv(points, out_dir / "tracks.csv")

    # Summary
    confirmed_pts = [p for p in points if p.confirmed]
    track_ids = sorted(set(p.track_id for p in confirmed_pts))
    longest = 0
    if track_ids:
        by_id: Dict[int, int] = {}
        for p in confirmed_pts:
            by_id[p.track_id] = by_id.get(p.track_id, 0) + 1
        longest = max(by_id.values())

    summary = {
        "num_points_all": len(points),
        "num_points_confirmed": len(confirmed_pts),
        "num_confirmed_track_ids": len(track_ids),
        "longest_confirmed_track_len": longest,
        "meta": meta,
    }
    _write_json(out_dir / "summary.json", summary)

    # Plots
    _plot_det_scatter(points, out_dir / "det_scatter.png")
    _plot_tracks_overlay(points, out_dir / "tracks_overlay.png", confirmed_only=True)

    print(f"[viz] wrote: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
