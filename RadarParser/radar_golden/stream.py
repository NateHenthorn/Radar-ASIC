from __future__ import annotations

import argparse
import time
from pathlib import Path

from .session import RadarSession, DspConfig
from .track import TrackerConfig

from radar_golden.detections_io import (
    Detection,
    FrameDetections,
    write_jsonl,
    write_detbin,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Real-time (paced) streaming playback of a recording.")
    ap.add_argument("base", help="Base filename without extension (no .raw.bin)")
    ap.add_argument("--rx", type=int, default=0)
    ap.add_argument("--confirmed-only", action="store_true", help="Only report confirmed tracks")
    ap.add_argument("--debug-detections", action="store_true")

    ap.add_argument(
        "--emit-detections",
        type=str,
        default=None,
        help="Output detections stream (writes .jsonl and .detbin)",
    )

    # Range of frames
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=-1, help="Number of frames to run (-1 = until end)")
    ap.add_argument("--warmup", type=int, default=0, help="Warmup frames processed as-fast-as-possible before pacing")

    # Pacing / behavior
    ap.add_argument("--realtime", action="store_true", help="Pace processing to frame_time_sec")
    ap.add_argument("--speed", type=float, default=1.0, help="Playback speed (2.0 = 2x faster, 0.5 = half speed)")
    ap.add_argument("--drop-late", action="store_true", help="If behind schedule, drop frames to catch up")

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

    # Open detections outputs (optional)
    json_fp = None
    bin_fp = None
    if args.emit_detections:
        out_base = Path(args.emit_detections)
        out_base.parent.mkdir(parents=True, exist_ok=True)
        json_fp = open(str(out_base) + ".jsonl", "w", encoding="utf-8")
        bin_fp = open(str(out_base) + ".detbin", "wb")

    try:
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

        meta_overrides = {"zero_doppler_exclude": args.zero_doppler_exclude}

        session = RadarSession(
            base=base,
            rx=args.rx,
            meta_overrides=meta_overrides,
            dsp=dsp,
            tracker_cfg=tracker_cfg,
        )

        if args.start < 0 or args.start >= session.frames:
            raise ValueError(f"--start must be in [0,{session.frames-1}]")
        if args.count == 0:
            return

        # Determine stop frame
        if args.count < 0:
            stop = session.frames
        else:
            stop = min(session.frames, args.start + args.count)

        dt_frame = session.meta.frame_time_sec
        if args.speed <= 0:
            raise ValueError("--speed must be > 0")

        paced_period = dt_frame / args.speed

        print("[ifrb]", session.hdr)
        print(
            f"[frames] total={session.frames} start={args.start} stop={stop} "
            f"dt={dt_frame}s speed={args.speed} realtime={args.realtime}"
        )

        # Warmup: run some frames fast to build track history, without pacing
        warm_start = max(0, args.start - max(0, args.warmup))
        if warm_start < args.start:
            print(f"[warmup] frames {warm_start}..{args.start-1} (unpaced)")
            for wf in range(warm_start, args.start):
                session.run_frame(wf)

        # Real-time loop
        t0 = time.perf_counter()
        next_deadline = t0
        f = args.start

        while f < stop:
            # If pacing enabled, wait until deadline
            if args.realtime:
                now = time.perf_counter()
                if now < next_deadline:
                    time.sleep(next_deadline - now)
                else:
                    # We're late
                    if args.drop_late:
                        # Skip frames to catch up
                        late = now - next_deadline
                        skip = int(late // paced_period)
                        if skip > 0:
                            f = min(stop, f + skip)
                            next_deadline += skip * paced_period

            tic = time.perf_counter()
            out = session.run_frame(f)
            det_src = None
            if args.debug_detections:
                det_src = None
                for name in ("detections", "dets", "peak_detections", "meas", "measurements"):
                    if hasattr(out, name):
                        det_src = getattr(out, name)
                        print("DET ATTR NAME:", name, "count=", len(det_src))
                        break
                if det_src:
                    d0 = det_src[0]
                    print("DET TYPE:", type(d0))
                    print("DET FIELDS:", [a for a in dir(d0) if not a.startswith("_")])

            toc = time.perf_counter()

            sim_t = f * dt_frame
            proc_ms = (toc - tic) * 1000.0

            # Emit detections if requested
            if json_fp is not None and bin_fp is not None:
                det_src = None
                for name in ("detections", "dets", "peak_detections", "meas", "measurements"):
                    if hasattr(out, name):
                        det_src = getattr(out, name)
                        break

                det_list = []
                if det_src:
                    # det_src is out.measurements, elements are radar_golden.measure.Measurement
                    for d in det_src:
                        # range bin estimate (already a bin index)
                        r_bin = int(round(d.range_bin_hat))

                        # doppler bin estimate: make it signed and centered around 0
                        # Example: if nd=64, bins [0..63] -> signed [-32..31]
                        v_bin = int(round(d.doppler_bin_hat))

                        # snr in dB (already provided)
                        snr_db = float(d.snr_db)

                        # amplitude/power proxy
                        amp = int(round(d.peak_power))

                        det_list.append(Detection(r_bin=r_bin, v_bin=v_bin, snr_db=snr_db, amp=amp))

                frame_dets = FrameDetections(frame_idx=f, rx=args.rx, detections=det_list)
                write_jsonl(json_fp, frame_dets)
                write_detbin(bin_fp, frame_dets)

            conf_tracks = [t for t in out.tracks_after if t.confirmed]
            best = None
            if conf_tracks:
                best = max(conf_tracks, key=lambda t: (t.age, -t.id))  # older first, then smaller id

            # Print only if requested and we actually have a confirmed track
            if (not args.confirmed_only) or best is not None:
                if best is None:
                    print(f"t={sim_t:7.2f}s frame={f:4d} proc={proc_ms:6.1f}ms  (no confirmed tracks)")
                else:
                    print(
                        f"t={sim_t:7.2f}s frame={f:4d} proc={proc_ms:6.1f}ms  "
                        f"CONF id={best.id} r={best.range_m:5.2f}m v={best.vel_mps:6.2f}m/s "
                        f"age={best.age} hits={best.hits} miss={best.misses}"
                    )

            # Advance frame + deadline
            f += 1
            next_deadline += paced_period

    finally:
        if json_fp:
            json_fp.close()
        if bin_fp:
            bin_fp.close()


if __name__ == "__main__":
    main()
