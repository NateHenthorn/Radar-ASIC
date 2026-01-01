from __future__ import annotations

import argparse
from pathlib import Path

from .session import RadarSession, DspConfig
from .track import TrackerConfig
from . import viz


def _print_frame_summary(out, session: RadarSession, rx: int) -> None:
    print(f"[frame {out.frame}] peaks={int(out.det_peaks.sum())} clusters={len(out.clusters)} meas={len(out.measurements)}")
    print(
        f"[tracker] before={len(out.tracks_before)} after={len(out.tracks_after)} "
        f"confirmed={sum(t.confirmed for t in out.tracks_after)}"
    )

    if out.tracks_after:
        for t in out.tracks_after:
            print(
                f"  id={t.id} conf={int(t.confirmed)} r={t.range_m:.3f}m v={t.vel_mps:.3f}m/s "
                f"age={t.age} hits={t.hits} misses={t.misses}"
            )


def _print_associations(out) -> None:
    print("\n[measurements]")
    if not out.measurements:
        print("  (none)")
    else:
        for mi, m in enumerate(out.measurements):
            print(f"  m{mi}: r={m.range_m:6.2f} m  v={m.vel_mps:6.2f} m/s  snr={m.snr_db:5.1f} dB")

    print("\n[association decisions]")
    if not out.associations:
        print("  (none)")
        return

    for a in out.associations:
        # Some decisions may exist even when measurement list is empty, but normally they align
        if 0 <= a.meas_idx < len(out.measurements):
            m = out.measurements[a.meas_idx]
            head = f"  m{a.meas_idx}: r={m.range_m:6.2f} v={m.vel_mps:6.2f} snr={m.snr_db:5.1f} -> {a.decision}"
        else:
            head = f"  m{a.meas_idx}: -> {a.decision}"

        if a.track_id is not None:
            head += f"(track {a.track_id})"
        if a.reason:
            head += f"  [{a.reason}]"
        print(head)

        # Print top in-gate candidate costs (if provided)
        if a.ranked_costs:
            top = [c for c in a.ranked_costs if c.in_gate][:5]
            for c in top:
                print(
                    f"      cand: track {c.track_id}  dr={c.dr_m:.3f}m dv={c.dv_mps:.3f}m/s  cost={c.cost:.3f}"
                )


def main() -> None:
    ap = argparse.ArgumentParser(description="View a specific frame with overlays (RD/CFAR/peaks/clusters/tracks).")
    ap.add_argument("base", help="Base filename without extension (no .raw.bin)")
    ap.add_argument("--rx", type=int, default=0)
    ap.add_argument("--frame", type=int, default=0, help="Frame index to display")
    ap.add_argument("--warmup", type=int, default=0, help="Process N prior frames so tracker has history")
    ap.add_argument("--no-plots", action="store_true")

    # CFAR
    ap.add_argument("--cfar", type=str, default="os", choices=["ca", "os"])
    ap.add_argument("--pfa", type=float, default=1e-3)
    ap.add_argument("--os-rank", type=float, default=0.55)
    ap.add_argument("--guard-d", type=int, default=1)
    ap.add_argument("--guard-r", type=int, default=1)
    ap.add_argument("--train-d", type=int, default=2)
    ap.add_argument("--train-r", type=int, default=4)
    ap.add_argument("--zero-doppler-exclude", type=int, default=1)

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

    # Pending birth
    ap.add_argument("--init-hits", type=int, default=2)
    ap.add_argument("--init-window", type=int, default=3)
    ap.add_argument("--init-gate-r", type=float, default=0.6)
    ap.add_argument("--init-gate-v", type=float, default=1.2)

    args = ap.parse_args()
    base = Path(args.base)

    bin_path = base.with_suffix(".raw.bin")
    if not bin_path.exists():
        raise FileNotFoundError(f"Missing raw bin file: {bin_path}")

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

    tracker_cfg = TrackerConfig(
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

    # Override only the things you want to change from .tjsfdata
    meta_overrides = {"zero_doppler_exclude": args.zero_doppler_exclude}

    session = RadarSession(
        base=base,
        rx=args.rx,
        meta_overrides=meta_overrides,
        dsp=dsp,
        tracker_cfg=tracker_cfg,
    )

    if args.rx < 0 or args.rx >= session.rx_count:
        raise ValueError(f"rx must be in [0,{session.rx_count - 1}]")
    if args.frame < 0 or args.frame >= session.frames:
        raise ValueError(f"frame must be in [0,{session.frames - 1}]")

    print("[ifrb]", session.hdr)
    print("[iq] shape =", session.iq.shape)
    print(
        f"[meta] frame_time_sec={session.meta.frame_time_sec} "
        f"rmin_m={session.meta.rmin_m} rmax_m={session.meta.rmax_m} fc={session.meta.fc_hz}"
    )
    print(
        f"[freeze] N_range={session.meta.N_range} N_dopp={session.meta.N_dopp} "
        f"zero_doppler_exclude=±{session.meta.zero_doppler_exclude}"
    )
    print(
        f"[cfar] kind={args.cfar} pfa={args.pfa} os_rank={args.os_rank} "
        f"guard=({args.guard_d},{args.guard_r}) train=({args.train_d},{args.train_r}) "
        f"peak_win=({args.peak_win_d},{args.peak_win_r})"
    )

    # Warmup window: run only the last N frames before target to build tracker history
    start = max(0, args.frame - max(0, args.warmup))
    for f in range(start, args.frame):
        session.run_frame(f)

    out = session.run_frame(args.frame)

    _print_frame_summary(out, session, args.rx)
    _print_associations(out)

    if args.no_plots:
        return

    C = session.chirps
    viz.plot_rd_power(out.rd_power, session.meta, C=C, title=f"RD Power (Frame {out.frame}, RX {args.rx})")
    viz.plot_detections(out.rd_power, out.det_mask, session.meta, C=C, title=f"Detections (Frame {out.frame}, RX {args.rx})")
    viz.plot_detections(out.rd_power, out.det_peaks, session.meta, C=C, title=f"Peaks (Frame {out.frame}, RX {args.rx})")
    viz.plot_clusters(out.rd_power, out.clusters, session.meta, C=C, title=f"Clusters (Frame {out.frame}, RX {args.rx})")


if __name__ == "__main__":
    main()
