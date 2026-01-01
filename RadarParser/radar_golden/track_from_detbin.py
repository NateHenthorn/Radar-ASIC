from __future__ import annotations

import argparse
from pathlib import Path

from radar_golden.detections_io import read_detbin
from radar_golden.ingest import parse_ifrb_header
from radar_golden.meta import load_meta, range_axis_m, doppler_axis_mps
from radar_golden.measure import Measurement
from radar_golden.track import Tracker, TrackerConfig


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run tracker from a .detbin detections stream (no IQ processing)."
    )
    ap.add_argument("detbin", help="Path to .detbin file (from --emit-detections)")
    ap.add_argument("--warmup", type=int, default=0,
                    help="Process first N frames but don't print (build track history)")

    ap.add_argument(
        "--base",
        type=str,
        default=None,
        help="Recording base name (no extension), used to load .tjsfdata + .raw.bin header",
    )
    ap.add_argument("--confirmed-only", action="store_true",
                    help="Only print confirmed tracks")

    # Printing behavior
    ap.add_argument("--print-all", action="store_true",
                    help="Print all tracks each frame instead of best one")
    ap.add_argument("--best", choices=["age", "nearest", "snr"], default="age",
                    help="How to choose best track when not using --print-all")

    # Tracker parameters (match stream.py)
    ap.add_argument("--gate-r", type=float, default=0.75)
    ap.add_argument("--gate-v", type=float, default=1.5)
    ap.add_argument("--confirm-hits", type=int, default=3)
    ap.add_argument("--delete-misses", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--beta", type=float, default=0.2)
    ap.add_argument("--max-tracks", type=int, default=8)
    ap.add_argument("--create-snr-db", type=float, default=6.0)

    # Pending birth parameters
    ap.add_argument("--init-hits", type=int, default=2)
    ap.add_argument("--init-window", type=int, default=3)
    ap.add_argument("--init-gate-r", type=float, default=0.6)
    ap.add_argument("--init-gate-v", type=float, default=1.2)

    args = ap.parse_args()

    detbin_path = Path(args.detbin)
    if not detbin_path.exists():
        raise FileNotFoundError(detbin_path)

    # Infer base if not given
    base = Path(args.base) if args.base else detbin_path.with_suffix("")

    # Load metadata
    meta = load_meta(base)
    hdr = parse_ifrb_header(base.with_suffix(".raw.bin"))
    C = int(hdr["chirps_per_frame"])

    R = int(meta.N_range)
    D = int(meta.N_dopp)

    rng_axis = range_axis_m(R, meta)
    vel_axis = doppler_axis_mps(D, C, meta)
    dt = float(meta.frame_time_sec)

    # Tracker
    cfg = TrackerConfig(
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
    tracker = Tracker(cfg)

    print("[detbin]", detbin_path)
    print("[base]", base)
    print("[meta]", {
        "frame_time_sec": meta.frame_time_sec,
        "rmin_m": meta.rmin_m,
        "rmax_m": meta.rmax_m,
        "N_range": R,
        "N_dopp": D,
    })
    print("[ifrb]", hdr)

    frames_processed = 0

    with open(detbin_path, "rb") as fp:
        for fr in read_detbin(fp):
            frames_processed += 1

            measurements: list[Measurement] = []
            for d in fr.detections:
                r_bin = max(0, min(R - 1, int(d.r_bin)))
                v_bin = int(d.v_bin) % D

                measurements.append(
                    Measurement(
                        range_bin_hat=float(r_bin),
                        doppler_bin_hat=float(v_bin),
                        range_m=float(rng_axis[r_bin]),
                        vel_mps=float(vel_axis[v_bin]),
                        snr_db=float(d.snr_db),
                        peak_power=float(d.amp),
                        area=1,
                    )
                )

            # Always update tracker
            tracks = tracker.step(measurements, dt=dt)

            # Warmup
            if args.warmup and fr.frame_idx < args.warmup:
                continue

            # Filter for printing
            tracks_to_print = tracks
            if args.confirmed_only:
                tracks_to_print = [t for t in tracks_to_print if t.confirmed]

            sim_t = fr.frame_idx * dt

            if not tracks_to_print:
                if not args.confirmed_only:
                    print(f"t={sim_t:7.2f}s frame={fr.frame_idx:4d}  (no tracks)")
                elif fr.frame_idx % 10 == 0:
                    print(f"t={sim_t:7.2f}s frame={fr.frame_idx:4d}  (no confirmed tracks)")
                continue

            # Print all tracks
            if args.print_all:
                for t in tracks_to_print:
                    print(
                        f"t={sim_t:7.2f}s frame={fr.frame_idx:4d}  "
                        f"{'CONF' if t.confirmed else 'TRK '} id={t.id} "
                        f"r={t.range_m:5.2f}m v={t.vel_mps:6.2f}m/s "
                        f"age={t.age} hits={t.hits} miss={t.misses}"
                    )
                continue

            # Choose best track
            confirmed = [t for t in tracks_to_print if t.confirmed]
            candidates = confirmed if confirmed else tracks_to_print

            if args.best == "nearest":
                best = min(candidates, key=lambda t: t.range_m)
            elif args.best == "snr":
                best = max(candidates, key=lambda t: getattr(t, "snr_db", -999.0))
            else:  # age
                best = max(candidates, key=lambda t: (int(t.confirmed), t.age, -t.id))

            print(
                f"t={sim_t:7.2f}s frame={fr.frame_idx:4d}  "
                f"{'CONF' if best.confirmed else 'TRK '} id={best.id} "
                f"r={best.range_m:5.2f}m v={best.vel_mps:6.2f}m/s "
                f"age={best.age} hits={best.hits} miss={best.misses}"
            )

    print(f"[done] frames={frames_processed}")


if __name__ == "__main__":
    main()
