from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .ingest import load_ifrb_iq
from .meta import load_meta, RadarMeta
from radar_golden.rd import rd_power
from radar_golden.cfar import ca_cfar_2d, os_cfar_2d
from radar_golden.cluster import cluster_detections, prune_to_local_max
from radar_golden.measure import clusters_to_measurements
from radar_golden.track import Tracker, TrackerConfig
from . import viz


def run_pipeline(
    base: Path,
    *,
    rx: int,
    cfar_kind: str,
    os_rank: float,
    peak_win_d: int,
    peak_win_r: int,
    pfa: float,
    guard_d: int,
    guard_r: int,
    train_d: int,
    train_r: int,
    zero_doppler_exclude: int,
    min_cluster_cells: int,
    snr_min_db: float,
    tracker_cfg: TrackerConfig,
    no_plots: bool,
    export_csv: Path | None,
):
    bin_path = base.with_suffix(".raw.bin")
    if not bin_path.exists():
        raise FileNotFoundError(f"Missing raw bin file: {bin_path}")

    iq, hdr = load_ifrb_iq(bin_path)
    meta0 = load_meta(base)

    # Override clutter exclude in meta (keeps frozen defaults but allows CLI)
    meta = RadarMeta(
        frame_time_sec=meta0.frame_time_sec,
        rmin_m=meta0.rmin_m,
        rmax_m=meta0.rmax_m,
        fc_hz=meta0.fc_hz,
        N_range=meta0.N_range,
        N_dopp=meta0.N_dopp,
        zero_doppler_exclude=zero_doppler_exclude,
    )

    F, C, S, RX = iq.shape
    if rx < 0 or rx >= RX:
        raise ValueError(f"rx must be in [0,{RX-1}]")

    print("[ifrb]", hdr)
    print("[iq] shape =", iq.shape)
    print(f"[meta] frame_time_sec={meta.frame_time_sec} rmin_m={meta.rmin_m} rmax_m={meta.rmax_m} fc={meta.fc_hz}")
    print(f"[freeze] N_range={meta.N_range} N_dopp={meta.N_dopp} zero_doppler_exclude=±{meta.zero_doppler_exclude}")
    print(f"[cfar] kind={cfar_kind} pfa={pfa} os_rank={os_rank} peak_win=({peak_win_d},{peak_win_r})")

    tracker = Tracker(tracker_cfg)
    track_history: list[tuple[int, list]] = []

    # Optional CSV
    csv_f = None
    csv_w = None
    if export_csv is not None:
        csv_f = open(export_csv, "w", newline="")
        csv_w = csv.writer(csv_f)
        csv_w.writerow([
            "frame",
            "track_id",
            "confirmed",
            "range_m",
            "vel_mps",
            "snr_db",
            "age",
            "hits",
            "misses",
        ])

    try:
        meas_nonzero = 0
        meas_total = 0

        for f in range(F):
            P = rd_power(iq, frame=f, rx=rx, meta=meta)

            # CFAR selection
            if cfar_kind == "ca":
                det, snr_lin = ca_cfar_2d(
                    P,
                    guard=(guard_d, guard_r),
                    train=(train_d, train_r),
                    pfa=pfa,
                    zero_doppler_exclude=meta.zero_doppler_exclude,
                )
            else:
                det, snr_lin = os_cfar_2d(
                    P,
                    guard=(guard_d, guard_r),
                    train=(train_d, train_r),
                    pfa=pfa,
                    os_rank=os_rank,
                    zero_doppler_exclude=meta.zero_doppler_exclude,
                )

            # Peak pruning (post-CFAR)
            det_pk = prune_to_local_max(det, P, win_d=peak_win_d, win_r=peak_win_r)

            clusters = cluster_detections(det_pk, connectivity=8, min_cells=min_cluster_cells)
            meas = clusters_to_measurements(clusters, P, snr_lin, meta, C=C, snr_min_db=snr_min_db)

            meas_total += len(meas)
            if len(meas) > 0:
                meas_nonzero += 1

            tracks = tracker.step(meas, dt=meta.frame_time_sec)

            # Throttled logging (every 200 frames)
            if (f % 200) == 0:
                confirmed_now = sum(t.confirmed for t in tracks)
                print(f"[f={f}] meas={len(meas)} tracks={len(tracks)} confirmed={confirmed_now} pending={tracker.pending_count}")

                so_far = f + 1
                print(
                    f"[stats] frames_with_meas={meas_nonzero}/{so_far} ({100 * meas_nonzero / so_far:.2f}%) "
                    f"meas_total={meas_total} meas_per_frame={meas_total / so_far:.3f}"
                )

            track_history.append((f, tracks))

            if csv_w is not None:
                for t in tracks:
                    csv_w.writerow([
                        f,
                        t.id,
                        int(t.confirmed),
                        f"{t.range_m:.6f}",
                        f"{t.vel_mps:.6f}",
                        f"{t.last_snr_db:.3f}",
                        t.age,
                        t.hits,
                        t.misses,
                    ])

            # Plot ONLY frame 0 (or turn off with --no-plots)
            if (not no_plots) and (f == 0):
                viz.plot_rd_power(P, meta, C=C, title=f"RD Power (Frame {f}, RX {rx})")
                viz.plot_detections(P, det, meta, C=C, title=f"Detections (Frame {f}, RX {rx})")
                viz.plot_detections(P, det_pk, meta, C=C, title=f"Peaks (Frame {f}, RX {rx})")
                viz.plot_clusters(P, clusters, meta, C=C, title=f"Clusters (Frame {f}, RX {rx})")
                print(f"[frame 0] det={int(det.sum())} peaks={int(det_pk.sum())} clusters={len(clusters)} meas={len(meas)}")

        print(
            f"[stats-final] frames_with_meas={meas_nonzero}/{F} ({100 * meas_nonzero / F:.2f}%) "
            f"meas_total={meas_total} meas_per_frame={meas_total / F:.3f}"
        )

        if not no_plots:
            viz.plot_tracks_over_time(track_history, title="Confirmed tracks over time")

    finally:
        if csv_f is not None:
            csv_f.close()

    confirmed_count = sum(1 for _, trks in track_history for t in trks if t.confirmed)
    print(f"[done] frames={F} confirmed_track_points={confirmed_count}")
    if export_csv is not None:
        print(f"[csv] wrote tracks -> {export_csv}")


def main():
    ap = argparse.ArgumentParser(description="Radar golden pipeline (hard path): RD->CFAR->Peaks->Cluster->Measure->Track")
    ap.add_argument("base", help="Base filename without extension (no .raw.bin)")
    ap.add_argument("--rx", type=int, default=0)

    # CFAR selection + OS parameter
    ap.add_argument("--cfar", type=str, default="os", choices=["ca", "os"])
    ap.add_argument("--os-rank", type=float, default=0.75, help="OS-CFAR percentile (0..1), e.g. 0.75")

    # Peak pruning window
    ap.add_argument("--peak-win-d", type=int, default=1)
    ap.add_argument("--peak-win-r", type=int, default=1)

    # CFAR knobs
    ap.add_argument("--pfa", type=float, default=1e-3)
    ap.add_argument("--guard-d", type=int, default=1)
    ap.add_argument("--guard-r", type=int, default=1)
    ap.add_argument("--train-d", type=int, default=2)
    ap.add_argument("--train-r", type=int, default=4)
    ap.add_argument("--zero-doppler-exclude", type=int, default=1)

    # Clustering / measurement filters
    ap.add_argument("--min-cluster-cells", type=int, default=1)
    ap.add_argument("--snr-min-db", type=float, default=6.0)

    # Tracker knobs
    ap.add_argument("--gate-r", type=float, default=0.75)
    ap.add_argument("--gate-v", type=float, default=1.5)
    ap.add_argument("--confirm-hits", type=int, default=3)
    ap.add_argument("--delete-misses", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--beta", type=float, default=0.2)
    ap.add_argument("--max-tracks", type=int, default=8)
    ap.add_argument("--create-snr-db", type=float, default=6.0)

    # Pending-birth initiation knobs
    ap.add_argument("--init-hits", type=int, default=2)
    ap.add_argument("--init-window", type=int, default=3)
    ap.add_argument("--init-gate-r", type=float, default=0.6)
    ap.add_argument("--init-gate-v", type=float, default=1.2)

    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--export-csv", type=str, default="")

    args = ap.parse_args()
    base = Path(args.base)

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

    export_csv = Path(args.export_csv) if args.export_csv.strip() else None

    run_pipeline(
        base,
        rx=args.rx,
        cfar_kind=args.cfar,
        os_rank=args.os_rank,
        peak_win_d=args.peak_win_d,
        peak_win_r=args.peak_win_r,
        pfa=args.pfa,
        guard_d=args.guard_d,
        guard_r=args.guard_r,
        train_d=args.train_d,
        train_r=args.train_r,
        zero_doppler_exclude=args.zero_doppler_exclude,
        min_cluster_cells=args.min_cluster_cells,
        snr_min_db=args.snr_min_db,
        tracker_cfg=tracker_cfg,
        no_plots=args.no_plots,
        export_csv=export_csv,
    )


if __name__ == "__main__":
    main()
