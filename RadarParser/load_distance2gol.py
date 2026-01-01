from __future__ import annotations

import argparse
from pathlib import Path

from ifrb import load_ifrb_iq
from tjsf import parse_tjsfdata_text, load_tjsfadvanceddata

from dsp import (
    plot_time_domain,
    plot_iq_constellation,
    plot_range_fft,
    plot_advanced_profile,
    compare_range_profile,
    plot_range_doppler,
    plot_range_doppler_cfar,
    strongest_detection_per_frame,
    plot_tracks,
    track_rd_centroid_per_frame,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base", help="Base filename without extension (no .raw.bin)")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--chirp", type=int, default=0)
    ap.add_argument("--rx", type=int, default=0)

    # CFAR knobs
    ap.add_argument("--cfar-threshold-db", type=float, default=12.0)
    ap.add_argument("--zero-doppler-exclude", type=int, default=1, help="exclude center Doppler row and +/-N rows")
    ap.add_argument("--csv", type=str, default="", help="write detections CSV for the selected frame")

    args = ap.parse_args()

    base = Path(args.base)
    bin_path = base.with_suffix(".raw.bin")
    adv_path = base.with_suffix(".tjsfadvanceddata")
    tjsf_path = base.with_suffix(".tjsfdata")

    if not bin_path.exists():
        raise FileNotFoundError(f"Missing raw bin file: {bin_path}")

    iq, hdr = load_ifrb_iq(bin_path)
    print("[ifrb]", hdr)
    print("[iq] shape =", iq.shape)

    # defaults (in case tjsf missing)
    frame_time_sec = 0.1
    rmin_m = 1.0
    rmax_m = 16.0

    if tjsf_path.exists():
        info = parse_tjsfdata_text(tjsf_path)
        print("[tjsfdata] keys:", list(info.keys())[:15])

        frame_time_sec = float(info.get("Frame_Time_Sec", frame_time_sec))
        rmin_m = float(info.get("Min_Distance_m", rmin_m))
        rmax_m = float(info.get("Max_Distance_m", rmax_m))

        print(f"[meta] frame_time_sec={frame_time_sec} rmin_m={rmin_m} rmax_m={rmax_m}")

    adv = None
    if adv_path.exists():
        adv = load_tjsfadvanceddata(adv_path)
        print("[adv] shape =", adv.shape)

    if adv is not None:
        compare_range_profile(iq, adv, frame=args.frame, rx=None)  # avg both RX
    else:
        print("[warn] No .tjsfadvanceddata found; skipping range profile comparison.")

    # CSV path (for single-frame CFAR export)
    if args.csv.strip():
        csv_path = Path(args.csv.strip())
    else:
        csv_path = base.with_name(base.name + "_detections.csv")

    if not args.no_plots:
        plot_time_domain(iq, args.frame, args.chirp, args.rx)
        plot_iq_constellation(iq, args.frame, args.chirp, args.rx)
        plot_range_fft(iq, args.frame, args.chirp, args.rx)

        plot_range_doppler(
            iq,
            frame=args.frame,
            rx=args.rx,
            frame_time_sec=frame_time_sec,
            rmin_m=rmin_m,
            rmax_m=rmax_m,
        )

        plot_range_doppler_cfar(
            iq,
            frame=args.frame,
            rx=args.rx,
            frame_time_sec=frame_time_sec,
            rmin_m=rmin_m,
            rmax_m=rmax_m,
            threshold_db=args.cfar_threshold_db,
            zero_doppler_exclude=args.zero_doppler_exclude,
            csv_path=csv_path,
        )

        if adv is not None:
            plot_advanced_profile(adv, min(args.frame, adv.shape[0] - 1))

    # Tracking runs regardless of plotting
    tracks = track_rd_centroid_per_frame(
        iq,
        frame_range=range(0, iq.shape[0]),
        rx=args.rx,
        frame_time_sec=frame_time_sec,
        rmin_m=rmin_m,
        rmax_m=rmax_m,
        threshold_db=args.cfar_threshold_db,  # reuse your knob
        zero_doppler_exclude=args.zero_doppler_exclude,
    )

    print(f"[track] frames with detections = {len(tracks)}")

    if not args.no_plots:
        plot_tracks(tracks)


if __name__ == "__main__":
    main()
