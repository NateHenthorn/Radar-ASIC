from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def parse_tjsf(path: Path) -> dict[str, Any]:
    """
    Parses Infineon .tjsfdata comment style lines:
      # Key = Value
    """
    out: dict[str, Any] = {}
    txt = path.read_bytes().decode("utf-8", errors="replace")

    for line in txt.splitlines():
        line = line.strip()
        if not line.startswith("#"):
            continue
        m = re.match(r"#\s*([A-Za-z0-9_]+)\s*=\s*(.+)\s*$", line)
        if not m:
            continue
        k, v = m.group(1), m.group(2)
        try:
            if "." in v or "e" in v.lower():
                out[k] = float(v)
            else:
                out[k] = int(v)
        except Exception:
            out[k] = v
    return out


@dataclass(frozen=True)
class RadarMeta:
    frame_time_sec: float = 0.1
    rmin_m: float = 1.0
    rmax_m: float = 16.0
    fc_hz: float = 24e9

    # Frozen hardware-friendly FFT sizes
    N_range: int = 128
    N_dopp: int = 16

    # Clutter exclusion
    zero_doppler_exclude: int = 1


def load_meta(base: Path, *, fc_hz: float = 24e9) -> RadarMeta:
    """
    base: path without extension
    reads base.tjsfdata if present
    """
    tjsf_path = base.with_suffix(".tjsfdata")
    frame_time_sec = 0.1
    rmin_m = 1.0
    rmax_m = 16.0

    if tjsf_path.exists():
        info = parse_tjsf(tjsf_path)
        frame_time_sec = float(info.get("Frame_Time_Sec", frame_time_sec))
        rmin_m = float(info.get("Min_Distance_m", rmin_m))
        rmax_m = float(info.get("Max_Distance_m", rmax_m))

    return RadarMeta(
        frame_time_sec=frame_time_sec,
        rmin_m=rmin_m,
        rmax_m=rmax_m,
        fc_hz=float(fc_hz),
    )


def range_axis_m(R: int, meta: RadarMeta) -> np.ndarray:
    return np.linspace(meta.rmin_m, meta.rmax_m, R)


def doppler_axis_hz(D: int, C: int, meta: RadarMeta) -> np.ndarray:
    # PRF ~ chirps_per_frame / frame_time
    prf = float(C) / float(meta.frame_time_sec)
    return np.fft.fftshift(np.fft.fftfreq(D, d=1.0 / prf))


def doppler_axis_mps(D: int, C: int, meta: RadarMeta) -> np.ndarray:
    c = 299_792_458.0
    lam = c / float(meta.fc_hz)
    fd = doppler_axis_hz(D, C, meta)
    return 0.5 * lam * fd
