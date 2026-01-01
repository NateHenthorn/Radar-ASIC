from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class AssocCost:
    track_id: int
    meas_idx: int
    dr_m: float
    dv_mps: float
    cost: float
    in_gate: bool


@dataclass
class MeasAssociation:
    meas_idx: int
    decision: str  # "track", "pending", "new_pending", "rejected", "unassigned"
    track_id: Optional[int] = None
    reason: str = ""
    ranked_costs: Optional[List[AssocCost]] = None
