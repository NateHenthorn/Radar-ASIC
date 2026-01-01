from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from .measure import Measurement
from .debug_types import AssocCost, MeasAssociation


@dataclass
class Track:
    id: int
    range_m: float
    vel_mps: float
    age: int = 0
    hits: int = 0
    misses: int = 0
    confirmed: bool = False
    last_snr_db: float = 0.0


@dataclass(frozen=True)
class TrackerConfig:
    gate_r_m: float = 0.75
    gate_v_mps: float = 1.5
    confirm_hits: int = 3
    delete_misses: int = 5
    alpha: float = 0.6
    beta: float = 0.2
    max_tracks: int = 8
    create_snr_db: float = 6.0

    # Pending-birth initiator (M-of-N)
    init_hits: int = 2
    init_window: int = 3
    init_gate_r_m: float = 0.6
    init_gate_v_mps: float = 1.2


@dataclass
class PendingBirth:
    range_m: float
    vel_mps: float
    last_snr_db: float
    age: int = 0
    hits: int = 1
    misses: int = 0


class Tracker:
    """
    Deterministic multi-target tracker:
      - constant-velocity prediction
      - gated nearest-neighbor association
      - alpha-beta-ish update (range + velocity blend)
      - lifecycle: confirm after N hits, delete after N misses
      - M-of-N pending-birth initiation (avoid 1-frame clutter births)
    """

    def __init__(self, cfg: TrackerConfig):
        self.cfg = cfg
        self._tracks: List[Track] = []
        self._pending: List[PendingBirth] = []
        self._next_id = 1

    @property
    def tracks(self) -> List[Track]:
        return list(self._tracks)

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def _predict(self, tr: Track, dt: float) -> Tuple[float, float]:
        return (tr.range_m + tr.vel_mps * dt, tr.vel_mps)

    def _gated_cost(self, pr: float, pv: float, m: Measurement) -> Optional[float]:
        dr = abs(m.range_m - pr)
        dv = abs(m.vel_mps - pv)
        if dr > self.cfg.gate_r_m or dv > self.cfg.gate_v_mps:
            return None
        # cost is normalized L1 (deterministic & simple)
        return (dr / self.cfg.gate_r_m) + (dv / self.cfg.gate_v_mps)

    def _init_gated_cost(self, pb: PendingBirth, m: Measurement) -> Optional[float]:
        dr = abs(m.range_m - pb.range_m)
        dv = abs(m.vel_mps - pb.vel_mps)
        if dr > self.cfg.init_gate_r_m or dv > self.cfg.init_gate_v_mps:
            return None
        return (dr / self.cfg.init_gate_r_m) + (dv / self.cfg.init_gate_v_mps)

    def step(self, measurements: List[Measurement], dt: float) -> List[Track]:
        """Backward-compatible step (no debug)."""
        tracks, _ = self.step_debug(measurements, dt=dt)
        return tracks

    def step_debug(self, measurements: List[Measurement], dt: float) -> Tuple[List[Track], List[MeasAssociation]]:
        """
        Step the tracker and also return per-measurement association explanations.

        Decisions:
          - "track"       : matched to an existing track
          - "pending"     : matched to an existing pending-birth
          - "new_pending" : created a new pending-birth from this measurement
          - "rejected"    : ignored (typically low SNR or out-of-gate)
          - "unassigned"  : should not remain after step (but included for safety)
        """
        # ---- 1) Predict all tracks ----
        preds = [self._predict(t, dt) for t in self._tracks]

        # ---- 1a) Build ranked costs (debug info) ----
        ranked_costs: List[List[AssocCost]] = [[] for _ in range(len(measurements))]
        for ti, (pr, pv) in enumerate(preds):
            tr_id = self._tracks[ti].id
            for mi, m in enumerate(measurements):
                dr = abs(m.range_m - pr)
                dv = abs(m.vel_mps - pv)
                in_gate = (dr <= self.cfg.gate_r_m) and (dv <= self.cfg.gate_v_mps)
                # Debug cost always finite, but flagged by in_gate
                dbg_cost = (dr / self.cfg.gate_r_m) + (dv / self.cfg.gate_v_mps)
                ranked_costs[mi].append(
                    AssocCost(
                        track_id=tr_id,
                        meas_idx=mi,
                        dr_m=dr,
                        dv_mps=dv,
                        cost=float(dbg_cost),
                        in_gate=in_gate,
                    )
                )
        for mi in range(len(measurements)):
            ranked_costs[mi].sort(key=lambda x: (not x.in_gate, x.cost, x.track_id))

        decisions: List[MeasAssociation] = [
            MeasAssociation(meas_idx=mi, decision="unassigned", ranked_costs=ranked_costs[mi]) for mi in range(len(measurements))
        ]

        # ---- 2) Associate tracks to measurements (greedy NN) ----
        candidates = []
        for ti, (pr, pv) in enumerate(preds):
            for mi, m in enumerate(measurements):
                c = self._gated_cost(pr, pv, m)
                if c is not None:
                    candidates.append((c, ti, mi))

        # Deterministic: lowest cost; tie-break by track id then meas index
        candidates.sort(key=lambda x: (x[0], self._tracks[x[1]].id, x[2]))

        assigned_track = set()
        assigned_meas = set()
        pairs: List[Tuple[int, int]] = []  # (ti, mi)
        for _, ti, mi in candidates:
            if ti in assigned_track or mi in assigned_meas:
                continue
            assigned_track.add(ti)
            assigned_meas.add(mi)
            pairs.append((ti, mi))

        # ---- 3) Update tracks ----
        new_tracks: List[Track] = []
        for ti, tr in enumerate(self._tracks):
            pr, pv = preds[ti]
            tr.age += 1

            mi = None
            for tix, mix in pairs:
                if tix == ti:
                    mi = mix
                    break

            if mi is not None:
                m = measurements[mi]

                # Range update toward measurement (alpha)
                r_err = m.range_m - pr
                tr.range_m = pr + self.cfg.alpha * r_err

                # Velocity update: blend predicted velocity toward measured velocity (beta)
                tr.vel_mps = pv + self.cfg.beta * (m.vel_mps - pv)

                tr.hits += 1
                tr.misses = 0
                tr.last_snr_db = m.snr_db
                if (not tr.confirmed) and (tr.hits >= self.cfg.confirm_hits):
                    tr.confirmed = True

                decisions[mi].decision = "track"
                decisions[mi].track_id = tr.id
                decisions[mi].reason = "matched gated NN track"
            else:
                # Miss: keep predicted state
                tr.range_m = pr
                tr.vel_mps = pv
                tr.misses += 1

            if tr.misses < self.cfg.delete_misses:
                new_tracks.append(tr)

        self._tracks = new_tracks

        # ---- 4) Pending births: update / create / promote ----
        # Only use measurements NOT assigned to existing tracks.
        unassigned = [mi for mi in range(len(measurements)) if mi not in assigned_meas]

        # Age pending births
        for pb in self._pending:
            pb.age += 1

        # Associate unassigned measurements to pending births
        pb_candidates = []
        for pbi, pb in enumerate(self._pending):
            for mi in unassigned:
                m = measurements[mi]
                if m.snr_db < self.cfg.create_snr_db:
                    continue
                c = self._init_gated_cost(pb, m)
                if c is not None:
                    pb_candidates.append((c, pbi, mi))

        pb_candidates.sort(key=lambda x: (x[0], x[1], x[2]))

        assigned_pb = set()
        assigned_un = set()
        pb_assign = {}  # pbi -> mi
        for _, pbi, mi in pb_candidates:
            if pbi in assigned_pb or mi in assigned_un:
                continue
            assigned_pb.add(pbi)
            assigned_un.add(mi)
            pb_assign[pbi] = mi

        new_pending: List[PendingBirth] = []
        promoted: List[PendingBirth] = []

        # Update existing pending births
        for pbi, pb in enumerate(self._pending):
            if pbi in pb_assign:
                mi = pb_assign[pbi]
                m = measurements[mi]
                pb.range_m = m.range_m
                pb.vel_mps = m.vel_mps
                pb.last_snr_db = m.snr_db
                pb.hits += 1
                pb.misses = 0

                # Mark decision if measurement wasn't already assigned to a track (it isn't)
                if decisions[mi].decision == "unassigned":
                    decisions[mi].decision = "pending"
                    decisions[mi].reason = "matched pending-birth gate"
            else:
                pb.misses += 1

            # Promote/drop logic: decide when the pending-birth record expires
            expired = (pb.age >= self.cfg.init_window) or (pb.misses >= 3)
            if expired:
                if pb.hits >= self.cfg.init_hits:
                    promoted.append(pb)
                # else drop silently
            else:
                new_pending.append(pb)

        self._pending = new_pending

        # Create new pending births from still-unassigned measurements
        for mi in unassigned:
            if mi in assigned_un:
                continue

            m = measurements[mi]
            if m.snr_db < self.cfg.create_snr_db:
                # Reject low-SNR unassigned measurements
                if decisions[mi].decision == "unassigned":
                    decisions[mi].decision = "rejected"
                    decisions[mi].reason = f"snr {m.snr_db:.1f} < create_snr_db {self.cfg.create_snr_db:.1f}"
                continue

            # Create a new pending birth
            self._pending.append(PendingBirth(range_m=m.range_m, vel_mps=m.vel_mps, last_snr_db=m.snr_db))
            if decisions[mi].decision == "unassigned":
                decisions[mi].decision = "new_pending"
                decisions[mi].reason = "created new pending-birth"

        # Promote to real tracks if capacity
        if promoted and (len(self._tracks) < self.cfg.max_tracks):
            # Determinism: promote high SNR first
            promoted.sort(key=lambda pb: (-pb.last_snr_db, pb.range_m, pb.vel_mps))
            for pb in promoted:
                if len(self._tracks) >= self.cfg.max_tracks:
                    break
                self._tracks.append(
                    Track(
                        id=self._next_id,
                        range_m=pb.range_m,
                        vel_mps=pb.vel_mps,
                        age=1,
                        hits=1,
                        misses=0,
                        confirmed=False,
                        last_snr_db=pb.last_snr_db,
                    )
                )
                self._next_id += 1

        # Any remaining "unassigned" should become rejected (rare, but safe)
        for mi in range(len(measurements)):
            if decisions[mi].decision == "unassigned":
                decisions[mi].decision = "rejected"
                decisions[mi].reason = "unassigned after association (out of gate / capacity limits)"

        # Deterministic ordering
        self._tracks.sort(key=lambda t: t.id)
        return list(self._tracks), decisions
