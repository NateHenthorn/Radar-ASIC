from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from radar_golden.cluster import Cluster
from radar_golden.meta import RadarMeta, range_axis_m, doppler_axis_mps


@dataclass
class Measurement:
    range_bin_hat: float
    doppler_bin_hat: float
    range_m: float
    vel_mps: float
    snr_db: float
    peak_power: float
    area: int


def clusters_to_measurements(
    clusters: List[Cluster],
    P: np.ndarray,
    SNR_lin: np.ndarray,
    meta: RadarMeta,
    *,
    C: int,
    snr_min_db: float = 0.0,
    eps: float = 1e-12,
) -> list[Measurement]:
    """
    For each cluster:
      - power-weighted centroid in (d,r)
      - convert to physical units
      - snr_db = max over cluster of 10log10(SNR_lin)
    """
    D, R = P.shape
    rng = range_axis_m(R, meta)
    vel = doppler_axis_mps(D, C, meta)

    out: list[Measurement] = []
    for cl in clusters:
        ds = np.array([d for d, r in cl.cells], dtype=np.int32)
        rs = np.array([r for d, r in cl.cells], dtype=np.int32)

        w = P[ds, rs].astype(np.float64)
        wsum = float(np.sum(w) + eps)

        r_hat = float(np.sum(w * rs) / wsum)
        d_hat = float(np.sum(w * ds) / wsum)

        # Convert centroid bins to units via linear interpolation on the axes
        r0 = int(np.clip(np.floor(r_hat), 0, R - 1))
        r1 = int(np.clip(r0 + 1, 0, R - 1))
        t = float(r_hat - r0)
        range_m = float((1.0 - t) * rng[r0] + t * rng[r1])

        d0 = int(np.clip(np.floor(d_hat), 0, D - 1))
        d1 = int(np.clip(d0 + 1, 0, D - 1))
        u = float(d_hat - d0)
        vel_mps = float((1.0 - u) * vel[d0] + u * vel[d1])

        peak_power = float(np.max(P[ds, rs]))

        # Use CFAR-provided SNR ratio; take max ratio in cluster for a conservative score
        snr_lin_peak = float(np.max(SNR_lin[ds, rs]) + eps)
        snr_db = 10.0 * np.log10(snr_lin_peak)

        if snr_db >= float(snr_min_db):
            out.append(
                Measurement(
                    range_bin_hat=r_hat,
                    doppler_bin_hat=d_hat,
                    range_m=range_m,
                    vel_mps=vel_mps,
                    snr_db=snr_db,
                    peak_power=peak_power,
                    area=cl.area,
                )
            )

    # Deterministic ordering: strongest SNR first, then nearer range
    out.sort(key=lambda m: (-m.snr_db, m.range_m, m.vel_mps))
    return out
