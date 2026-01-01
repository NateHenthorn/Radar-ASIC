# radar_golden/viz_run.py
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .session import RadarSession, DspConfig
from .track import TrackerConfig
from . import viz


def _pick_attr(obj, names: tuple[str, ...], *, required: bool = True):
    for n in names:
        if hasattr(obj, n):
            return getattr(obj, n)
    if required:
        avail = [a for a in dir(obj) if not a.startswith("_")]
        raise AttributeError(f"Missing required attribute. Tried {names}. Available: {avail}")
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Run full pipeline over a recording and write viz artifacts.")
    ap.add_argument("base", help="Base filename without extension (no .raw.bin)")
    ap.add_argument("--rx", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=0)

    # CFAR / DSP
    ap.add_argument("--cfar", type=str, default="os", choices=["ca", "os"])
    ap.add_argument("--pfa", type=float, default=1e-3)
    ap.add_argument("--os-rank", type=float, default=0.55)
    ap.add_argument("--guard-d", type=int, default=1)
    ap.add_argument("--guard-r", type=int, default=1)
    ap.add_argument("--train-d", type=int, default=4)
    ap.add_argument("--train-r", type=int, default=6)

    # Peak pruning / clustering / meas filter
    ap.add_argument("--peak-win-d", type=int, default=1)
    ap.add_argument("--peak-win-r", type=int, default=1)
    ap.add_argument("--min-cluster-cells", type=int, default=1)
    ap.add_argument("--snr-min-db", type=float, default=6.0)

    # Tracker
    ap.add_argument("--gate-r", type=float, default=0.75)
    ap.add_argument("--gate-v", type=float, default=1.5)
    ap.add_argument("--confirm-hits", type=int, default=3)
    ap.add_argument("--delete-misses", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--beta", type=float, default=0.2)
    ap.add_argument("--max-tracks", type=int, default=8)
    ap.add_argument("--create-snr-db", type=float, default=6.0)

    # Pending birth (M-of-N)
    ap.add_argument("--init-hits", type=int, default=2)
    ap.add_argument("--init-window", type=int, default=3)
    ap.add_argument("--init-gate-r", type=float, default=0.6)
    ap.add_argument("--init-gate-v", type=float, default=1.2)

    ap.add_argument("--out", required=True, help="Output directory for run artifacts")
    ap.add_argument("--save-every", type=int, default=10, help="Save RD/dets/clusters PNG every N frames (0 disables)")

    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    dsp = DspConfig(
        cfar_kind=args.cfar,
        pfa=args.pfa,
        os_rank=args.os_rank,
        guard_d=args.guard_d,
        guard_r=args.guard_r,
        train_d=args.train_d,
        train_r=args.train_r,
        peak_win_d=args.peak_win_d,
        peak_win_r=args.peak_win_r,
        min_cluster_cells=args.min_cluster_cells,
        snr_min_db=args.snr_min_db,
    )

    trk = TrackerConfig(
        gate_r_m=args.gate_r,
        gate_v_mps=args.gate_v,
        confirm_hits=args.confirm_hits,
        delete_misses=args.delete_misses,
        alpha=args.alpha,
        beta=args.beta,
        max_tracks=args.max_tracks,
        create_snr_db=args.create_snr_db,
        init_hits=args.init_hits,
        init_window=args.init_window,
        init_gate_r_m=args.init_gate_r,
        init_gate_v_mps=args.init_gate_v,
    )

    # Your RadarSession signature (from your printout):
    # RadarSession(base, rx=0, meta_overrides=None, dsp=None, tracker_cfg=None)
    session = RadarSession(args.base, rx=args.rx, dsp=dsp, tracker_cfg=trk)

    # Chirps-per-frame lives on the session in your codebase
    C = session.chirps

    # Warmup (build tracker history but don’t save images)
    for f in range(args.warmup):
        session.run_frame(f)

    history: list[tuple[int, list]] = []
    frames_processed = 0

    # Run remaining frames
    for frame in range(args.warmup, session.frames):
        out = session.run_frame(frame)
        frames_processed += 1

        # out.tracks_after is what view_frame expects; use it for history
        history.append((out.frame, out.tracks_after))

        # Save snapshots every N frames
        if args.save_every > 0 and (out.frame % args.save_every == 0):
            frame_dir = out_dir / "frames"
            frame_dir.mkdir(parents=True, exist_ok=True)

            # Try common names across versions
            P = out.rd_power
            det = out.det_mask
            clusters = out.clusters

            viz.save_rd_power(
                P,
                session.meta,
                C=session.chirps,
                path=frame_dir / f"rd_{out.frame:05d}.png",
                title=f"RD Power frame {out.frame}",
            )

            viz.save_detections(
                P,
                det,
                session.meta,
                C=session.chirps,
                path=frame_dir / f"dets_{out.frame:05d}.png",
                title=f"Detections frame {out.frame}",
            )

            viz.save_clusters(
                P,
                clusters,
                session.meta,
                C=session.chirps,
                path=frame_dir / f"clusters_{out.frame:05d}.png",
                title=f"Clusters frame {out.frame}",
            )

    # Run-level outputs
    viz.write_tracks_csv(history, out_dir / "tracks.csv")
    viz.save_tracks_over_time(history, out_dir=out_dir, title="Confirmed tracks")

    (out_dir / "summary.json").write_text(
        json.dumps(
            {
                "status": "ok",
                "frames_total": session.frames,
                "warmup": args.warmup,
                "frames_processed": frames_processed,
                "save_every": args.save_every,
                "out": str(out_dir),
            },
            indent=2,
        )
    )

    print(f"[viz_run] wrote: {out_dir}")


if __name__ == "__main__":
    main()
