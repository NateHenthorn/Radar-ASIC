from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


@dataclass
class TrackMetrics:
    track_id: int
    start_frame: int
    end_frame: int
    span_frames: int
    n_points: int
    n_confirmed_points: int
    confirmed_any: bool
    first_confirm_frame: int | None
    time_to_confirm: int | None

    # continuity / fragmentation
    n_segments: int
    total_gaps: int
    max_gap: int
    gap_frames_sum: int

    # misses as seen in tracker state
    max_misses_col: int
    mean_misses_col: float

    # kinematics (sanity)
    mean_range_m: float
    std_range_m: float
    mean_vel_mps: float
    std_vel_mps: float


def compute_segments_and_gaps(frames: np.ndarray) -> tuple[int, int, int, int]:
    """
    frames sorted ascending.
    segment breaks when frame jump > 1.
    Returns:
      n_segments,
      total_gaps (# of breaks),
      max_gap (max missing frames between consecutive points),
      gap_frames_sum (sum of missing frames across gaps)
    """
    if len(frames) <= 1:
        return 1 if len(frames) == 1 else 0, 0, 0, 0

    diffs = np.diff(frames)
    breaks = diffs > 1
    total_gaps = int(breaks.sum())
    # missing frames in each gap is (diff-1)
    gap_sizes = (diffs[breaks] - 1).astype(int)
    max_gap = int(gap_sizes.max()) if gap_sizes.size else 0
    gap_frames_sum = int(gap_sizes.sum()) if gap_sizes.size else 0
    n_segments = total_gaps + 1
    return n_segments, total_gaps, max_gap, gap_frames_sum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path", type=str, help="Path to tracks.csv")
    ap.add_argument("--out-metrics", type=str, default="track_metrics.csv", help="Write metrics CSV (empty to skip)")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--min-points", type=int, default=1, help="Filter: only tracks with >= this many points")
    ap.add_argument("--only-confirmed", action="store_true", help="Filter: only tracks that ever confirm")
    args = ap.parse_args()

    csv_path = Path(args.csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(csv_path)
    required = {"frame", "track_id", "confirmed", "range_m", "vel_mps", "snr_db", "age", "hits", "misses"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {sorted(missing)}")

    # types
    df["frame"] = df["frame"].astype(int)
    df["track_id"] = df["track_id"].astype(int)
    df["confirmed"] = df["confirmed"].astype(int)

    df = df.sort_values(["track_id", "frame"]).reset_index(drop=True)

    metrics: list[TrackMetrics] = []
    all_gap_sizes: list[int] = []
    ttc_list: list[int] = []

    for tid, g in df.groupby("track_id", sort=True):
        frames = g["frame"].to_numpy(dtype=int)
        conf = g["confirmed"].to_numpy(dtype=int)

        if len(frames) < args.min_points:
            continue

        confirmed_any = bool((conf == 1).any())
        if args.only_confirmed and not confirmed_any:
            continue

        start_frame = int(frames[0])
        end_frame = int(frames[-1])
        span_frames = end_frame - start_frame + 1

        # first confirm
        if confirmed_any:
            first_confirm_frame = int(g.loc[g["confirmed"] == 1, "frame"].iloc[0])
            time_to_confirm = first_confirm_frame - start_frame
            ttc_list.append(time_to_confirm)
        else:
            first_confirm_frame = None
            time_to_confirm = None

        n_segments, total_gaps, max_gap, gap_frames_sum = compute_segments_and_gaps(frames)

        # collect gap sizes for histogram
        if len(frames) > 1:
            diffs = np.diff(frames)
            gap_sizes = (diffs[diffs > 1] - 1).astype(int)
            all_gap_sizes.extend(gap_sizes.tolist())

        metrics.append(
            TrackMetrics(
                track_id=int(tid),
                start_frame=start_frame,
                end_frame=end_frame,
                span_frames=span_frames,
                n_points=int(len(g)),
                n_confirmed_points=int((conf == 1).sum()),
                confirmed_any=confirmed_any,
                first_confirm_frame=first_confirm_frame,
                time_to_confirm=time_to_confirm,

                n_segments=n_segments,
                total_gaps=total_gaps,
                max_gap=max_gap,
                gap_frames_sum=gap_frames_sum,

                max_misses_col=int(g["misses"].max()),
                mean_misses_col=float(g["misses"].mean()),

                mean_range_m=float(g["range_m"].mean()),
                std_range_m=float(g["range_m"].std(ddof=0)) if len(g) > 1 else 0.0,
                mean_vel_mps=float(g["vel_mps"].mean()),
                std_vel_mps=float(g["vel_mps"].std(ddof=0)) if len(g) > 1 else 0.0,
            )
        )

    if not metrics:
        print("No tracks after filtering.")
        return

    mdf = pd.DataFrame([m.__dict__ for m in metrics]).sort_values(
        ["confirmed_any", "n_points", "span_frames"], ascending=[False, False, False]
    )

    # ---- Print high-signal summaries ----
    n_tracks = len(mdf)
    n_conf_tracks = int(mdf["confirmed_any"].sum())
    print(f"\nTracks: {n_tracks} total, {n_conf_tracks} ever-confirmed\n")

    def pct(x: float) -> str:
        return f"{100.0 * x:.1f}%"

    # fragmentation summary
    frac_segmented = float((mdf["n_segments"] > 1).mean())
    frac_with_gaps = float((mdf["total_gaps"] > 0).mean())
    print(f"Fragmentation:")
    print(f"  tracks with >1 segments: {pct(frac_segmented)}")
    print(f"  tracks with any gaps:    {pct(frac_with_gaps)}")
    print(f"  median max_gap:          {int(mdf['max_gap'].median())} frames")
    print(f"  max max_gap:             {int(mdf['max_gap'].max())} frames")

    # length summary
    print("\nLength (points per track):")
    print(f"  median n_points:         {int(mdf['n_points'].median())}")
    print(f"  mean n_points:           {mdf['n_points'].mean():.2f}")
    print(f"  max n_points:            {int(mdf['n_points'].max())}")

    # confirmed-only
    conf_only = mdf[mdf["confirmed_any"]]
    if len(conf_only):
        print("\nConfirmed-only:")
        print(f"  confirmed tracks:        {len(conf_only)}")
        print(f"  median time_to_confirm:  {int(conf_only['time_to_confirm'].median())} frames")
        print(f"  mean time_to_confirm:    {conf_only['time_to_confirm'].mean():.2f} frames")
        print(f"  median confirmed points: {int(conf_only['n_confirmed_points'].median())}")
        print(f"  max confirmed points:    {int(conf_only['n_confirmed_points'].max())}")

    # top tracks view
    print("\nTop tracks (by confirmed_any, then n_points):")
    cols = [
        "track_id", "confirmed_any", "n_points", "span_frames", "n_segments",
        "total_gaps", "max_gap", "time_to_confirm", "mean_range_m", "mean_vel_mps"
    ]
    print(mdf[cols].head(12).to_string(index=False))

    # ---- Write metrics CSV ----
    out_path = args.out_metrics.strip()
    if out_path:
        out_path = str(Path(out_path))
        mdf.to_csv(out_path, index=False)
        print(f"\nWrote: {out_path}")

    if args.no_plots:
        return

    # ---- Plots ----
    # 1) track length hist
    plt.figure()
    plt.hist(mdf["n_points"].to_numpy(), bins=30)
    plt.title("Track length histogram (points per track)")
    plt.xlabel("n_points")
    plt.ylabel("count")
    plt.grid(True)

    # 2) confirmed length hist
    plt.figure()
    plt.hist(mdf["n_confirmed_points"].to_numpy(), bins=30)
    plt.title("Confirmed points histogram (per track)")
    plt.xlabel("n_confirmed_points")
    plt.ylabel("count")
    plt.grid(True)

    # 3) max gap hist
    plt.figure()
    plt.hist(mdf["max_gap"].to_numpy(), bins=30)
    plt.title("Max gap histogram (missing frames within a track)")
    plt.xlabel("max_gap (frames)")
    plt.ylabel("count")
    plt.grid(True)

    # 4) raw gap sizes hist (across all tracks)
    plt.figure()
    if len(all_gap_sizes):
        plt.hist(np.array(all_gap_sizes), bins=30)
    plt.title("Gap size histogram (all gaps across all tracks)")
    plt.xlabel("gap size (missing frames)")
    plt.ylabel("count")
    plt.grid(True)

    # 5) time-to-confirm hist
    plt.figure()
    if len(ttc_list):
        plt.hist(np.array(ttc_list), bins=20)
    plt.title("Time-to-confirm histogram (frames)")
    plt.xlabel("frames from first appearance to first confirmed=1")
    plt.ylabel("count")
    plt.grid(True)

    plt.show()


if __name__ == "__main__":
    main()
