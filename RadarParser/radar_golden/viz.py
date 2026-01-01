from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # important: headless + faster saving
import numpy as np
import matplotlib.pyplot as plt

from .meta import RadarMeta, range_axis_m, doppler_axis_mps
from .cluster import Cluster
from .track import Track


def _to_db(P: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return 10.0 * np.log10(P + eps)


# -----------------------------
# Interactive plotting helpers
# -----------------------------

def plot_rd_power(P: np.ndarray, meta: RadarMeta, *, C: int, title: str = "RD Power (dB)"):
    D, R = P.shape
    rng = range_axis_m(R, meta)
    vel = doppler_axis_mps(D, C, meta)

    plt.figure()
    plt.imshow(
        _to_db(P),
        aspect="auto",
        origin="lower",
        extent=[rng[0], rng[-1], vel[0], vel[-1]],
        interpolation="nearest",
    )
    plt.title(title)
    plt.xlabel("Range (m)")
    plt.ylabel("Velocity (m/s)")
    plt.colorbar(label="dB")
    plt.grid(False)
    plt.show()


def plot_detections(P: np.ndarray, det: np.ndarray, meta: RadarMeta, *, C: int, title: str = "Detections"):
    D, R = P.shape
    rng = range_axis_m(R, meta)
    vel = doppler_axis_mps(D, C, meta)

    ys, xs = np.where(det)

    plt.figure()
    plt.imshow(
        _to_db(P),
        aspect="auto",
        origin="lower",
        extent=[rng[0], rng[-1], vel[0], vel[-1]],
        interpolation="nearest",
    )
    if ys.size:
        plt.scatter(rng[xs], vel[ys], s=14, marker="o")
    plt.title(title)
    plt.xlabel("Range (m)")
    plt.ylabel("Velocity (m/s)")
    plt.colorbar(label="dB")
    plt.grid(False)
    plt.show()


def plot_clusters(P: np.ndarray, clusters: list[Cluster], meta: RadarMeta, *, C: int, title: str = "Clusters"):
    D, R = P.shape
    rng = range_axis_m(R, meta)
    vel = doppler_axis_mps(D, C, meta)

    plt.figure()
    plt.imshow(
        _to_db(P),
        aspect="auto",
        origin="lower",
        extent=[rng[0], rng[-1], vel[0], vel[-1]],
        interpolation="nearest",
    )
    for cl in clusters:
        ds = np.array([d for d, r in cl.cells], dtype=int)
        rs = np.array([r for d, r in cl.cells], dtype=int)
        plt.scatter(rng[rs], vel[ds], s=12, marker="o")
    plt.title(title)
    plt.xlabel("Range (m)")
    plt.ylabel("Velocity (m/s)")
    plt.colorbar(label="dB")
    plt.grid(False)
    plt.show()


def plot_tracks_over_time(history: list[tuple[int, list[Track]]], title: str = "Tracks over time"):
    frames = []
    ranges = []
    vels = []

    for f, trks in history:
        for t in trks:
            if not t.confirmed:
                continue
            frames.append(f)
            ranges.append(t.range_m)
            vels.append(t.vel_mps)

    if not frames:
        print("[viz] no confirmed tracks to plot")
        return

    frames = np.array(frames)
    ranges = np.array(ranges)
    vels = np.array(vels)

    plt.figure()
    plt.scatter(frames, ranges, s=16)
    plt.title(title + " (range)")
    plt.xlabel("Frame")
    plt.ylabel("Range (m)")
    plt.grid(True)
    plt.show()

    plt.figure()
    plt.scatter(frames, vels, s=16)
    plt.title(title + " (velocity)")
    plt.xlabel("Frame")
    plt.ylabel("Velocity (m/s)")
    plt.grid(True)
    plt.show()


# -----------------------------
# File-saving helpers (for viz_run)
# -----------------------------

def _savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # tight_layout() can hang on some Windows/font setups; avoid it.
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def save_rd_power(P: np.ndarray, meta: RadarMeta, *, C: int, path: str | Path, title: str = "RD Power (dB)"):
    D, R = P.shape
    rng = range_axis_m(R, meta)
    vel = doppler_axis_mps(D, C, meta)

    plt.figure()
    plt.imshow(
        _to_db(P),
        aspect="auto",
        origin="lower",
        extent=[rng[0], rng[-1], vel[0], vel[-1]],
        interpolation="nearest",
    )
    plt.title(title)
    plt.xlabel("Range (m)")
    plt.ylabel("Velocity (m/s)")
    plt.colorbar(label="dB")
    plt.grid(False)
    _savefig(Path(path))


def save_detections(P: np.ndarray, det: np.ndarray, meta: RadarMeta, *, C: int, path: str | Path, title: str = "Detections"):
    D, R = P.shape
    rng = range_axis_m(R, meta)
    vel = doppler_axis_mps(D, C, meta)
    ys, xs = np.where(det)

    plt.figure()
    plt.imshow(
        _to_db(P),
        aspect="auto",
        origin="lower",
        extent=[rng[0], rng[-1], vel[0], vel[-1]],
        interpolation="nearest",
    )
    if ys.size:
        plt.scatter(rng[xs], vel[ys], s=14, marker="o")
    plt.title(title)
    plt.xlabel("Range (m)")
    plt.ylabel("Velocity (m/s)")
    plt.colorbar(label="dB")
    plt.grid(False)
    _savefig(Path(path))


def save_clusters(P: np.ndarray, clusters: list[Cluster], meta: RadarMeta, *, C: int, path: str | Path, title: str = "Clusters"):
    D, R = P.shape
    rng = range_axis_m(R, meta)
    vel = doppler_axis_mps(D, C, meta)

    plt.figure()
    plt.imshow(_to_db(P), aspect="auto", origin="lower",
               extent=[rng[0], rng[-1], vel[0], vel[-1]],
               interpolation="nearest")

    # Gather all cluster cells -> ONE scatter (much faster)
    ds_all = []
    rs_all = []
    for cl in clusters:
        for d, r in cl.cells:
            ds_all.append(int(d))
            rs_all.append(int(r))

    if ds_all:
        ds_all = np.array(ds_all, dtype=int)
        rs_all = np.array(rs_all, dtype=int)

        # Optional safety: cap points so plots don't take forever
        MAX_PTS = 5000
        if ds_all.size > MAX_PTS:
            idx = np.random.choice(ds_all.size, size=MAX_PTS, replace=False)
            ds_all = ds_all[idx]
            rs_all = rs_all[idx]

        plt.scatter(rng[rs_all], vel[ds_all], s=12, marker="o")

    plt.title(title)
    plt.xlabel("Range (m)")
    plt.ylabel("Velocity (m/s)")
    plt.colorbar(label="dB")
    _savefig(Path(path))



def save_tracks_over_time(history: list[tuple[int, list[Track]]], *, out_dir: str | Path, title: str = "Tracks over time"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames, ranges, vels = [], [], []
    for f, trks in history:
        for t in trks:
            if not t.confirmed:
                continue
            frames.append(f)
            ranges.append(t.range_m)
            vels.append(t.vel_mps)

    if not frames:
        print("[viz] no confirmed tracks to plot")
        return

    frames = np.array(frames)
    ranges = np.array(ranges)
    vels = np.array(vels)

    plt.figure()
    plt.scatter(frames, ranges, s=16)
    plt.title(title + " (range)")
    plt.xlabel("Frame")
    plt.ylabel("Range (m)")
    plt.grid(True)
    _savefig(out_dir / "tracks_range.png")

    plt.figure()
    plt.scatter(frames, vels, s=16)
    plt.title(title + " (velocity)")
    plt.xlabel("Frame")
    plt.ylabel("Velocity (m/s)")
    plt.grid(True)
    _savefig(out_dir / "tracks_velocity.png")


def write_tracks_csv(history: list[tuple[int, list[Track]]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("frame,id,confirmed,range_m,vel_mps,age,hits,misses,last_snr_db\n")
        for fr, trks in history:
            for t in trks:
                f.write(
                    f"{fr},{t.id},{int(t.confirmed)},{t.range_m:.6f},{t.vel_mps:.6f},"
                    f"{t.age},{t.hits},{t.misses},{getattr(t,'last_snr_db',float('nan'))}\n"
                )
