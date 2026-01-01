from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

from .ingest import load_ifrb_iq
from .meta import load_meta, RadarMeta
from .rd import rd_power
from .cfar import ca_cfar_2d, os_cfar_2d
from .cluster import cluster_detections, prune_to_local_max
from .measure import clusters_to_measurements, Measurement
from .track import Tracker, TrackerConfig
from .debug_types import MeasAssociation


@dataclass
class TrackSnapshot:
    id: int
    confirmed: bool
    range_m: float
    vel_mps: float
    age: int
    hits: int
    misses: int


@dataclass
class FrameOutput:
    frame: int
    rd_power: Any  # numpy array
    det_mask: Any  # numpy array bool
    snr_lin: Any   # numpy array float
    det_peaks: Any # numpy array bool
    clusters: Any  # list
    measurements: List[Measurement]
    associations: List[MeasAssociation]
    tracks_before: List[TrackSnapshot]
    tracks_after: List[TrackSnapshot]


@dataclass
class DspConfig:
    # CFAR
    cfar_kind: str = "os"  # "ca" or "os"
    pfa: float = 1e-3
    os_rank: float = 0.55
    guard_d: int = 1
    guard_r: int = 1
    train_d: int = 4
    train_r: int = 6

    # Peak pruning / clustering / meas filter
    peak_win_d: int = 1
    peak_win_r: int = 1
    min_cluster_cells: int = 1
    snr_min_db: float = 6.0


class RadarSession:
    """
    Single source of truth for:
      - IQ + metadata loading
      - DSP configuration
      - tracker configuration + state
    """

    def __init__(
        self,
        base: str | Path,
        rx: int = 0,
        meta_overrides: Optional[Dict[str, Any]] = None,
        dsp: Optional[DspConfig] = None,
        tracker_cfg: Optional[TrackerConfig] = None,
    ):
        self.base = Path(base)
        self.rx = rx
        self.dsp = dsp or DspConfig()
        self.tracker_cfg = tracker_cfg or TrackerConfig()

        # Load IQ + meta once
        self.iq, self.hdr = load_ifrb_iq(self.base.with_suffix(".raw.bin"))
        self.meta: RadarMeta = load_meta(self.base.with_suffix(".tjsfdata"))

        # RadarMeta is frozen, so we must create a new instance with overrides
        if meta_overrides:
            allowed = {k: v for k, v in meta_overrides.items() if hasattr(self.meta, k)}
            if allowed:
                self.meta = replace(self.meta, **allowed)

        F, C, S, RX = self.iq.shape
        if rx < 0 or rx >= RX:
            raise ValueError(f"rx must be in [0,{RX-1}] (got {rx})")
        self.frames = F
        self.chirps = C
        self.samples = S
        self.rx_count = RX

        self.tracker = Tracker(self.tracker_cfg)

    def snapshot_tracks(self) -> List[TrackSnapshot]:
        out: List[TrackSnapshot] = []
        for t in self.tracker.tracks:
            out.append(
                TrackSnapshot(
                    id=t.id,
                    confirmed=t.confirmed,
                    range_m=t.range_m,
                    vel_mps=t.vel_mps,
                    age=t.age,
                    hits=t.hits,
                    misses=t.misses,
                )
            )
        return out

    def run_frame(self, frame: int, dt: Optional[float] = None) -> FrameOutput:
        if frame < 0 or frame >= self.frames:
            raise ValueError(f"frame must be in [0,{self.frames-1}]")
        dt = self.meta.frame_time_sec if dt is None else dt

        P = rd_power(self.iq, frame=frame, rx=self.rx, meta=self.meta)

        if self.dsp.cfar_kind == "ca":
            det, snr_lin = ca_cfar_2d(
                P,
                guard=(self.dsp.guard_d, self.dsp.guard_r),
                train=(self.dsp.train_d, self.dsp.train_r),
                pfa=self.dsp.pfa,
                zero_doppler_exclude=self.meta.zero_doppler_exclude,
            )
        else:
            det, snr_lin = os_cfar_2d(
                P,
                guard=(self.dsp.guard_d, self.dsp.guard_r),
                train=(self.dsp.train_d, self.dsp.train_r),
                pfa=self.dsp.pfa,
                os_rank=self.dsp.os_rank,
                zero_doppler_exclude=self.meta.zero_doppler_exclude,
            )

        det_pk = prune_to_local_max(det, P, win_d=self.dsp.peak_win_d, win_r=self.dsp.peak_win_r)
        clusters = cluster_detections(det_pk, connectivity=8, min_cells=self.dsp.min_cluster_cells)
        measurements = clusters_to_measurements(
            clusters, P, snr_lin, self.meta, C=self.chirps, snr_min_db=self.dsp.snr_min_db
        )

        tracks_before = self.snapshot_tracks()
        tracks_after, assoc = self.tracker.step_debug(measurements, dt=dt)

        return FrameOutput(
            frame=frame,
            rd_power=P,
            det_mask=det,
            snr_lin=snr_lin,
            det_peaks=det_pk,
            clusters=clusters,
            measurements=measurements,
            associations=assoc,
            tracks_before=tracks_before,
            tracks_after=[
                TrackSnapshot(
                    id=t.id,
                    confirmed=t.confirmed,
                    range_m=t.range_m,
                    vel_mps=t.vel_mps,
                    age=t.age,
                    hits=t.hits,
                    misses=t.misses,
                )
                for t in tracks_after
            ],
        )
