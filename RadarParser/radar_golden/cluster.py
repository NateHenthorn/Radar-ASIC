from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class Cluster:
    cells: List[Tuple[int, int]]          # [(d,r), ...]
    bbox: Tuple[int, int, int, int]       # (dmin, dmax, rmin, rmax) inclusive
    area: int

def prune_to_local_max(
    det: np.ndarray,
    P: np.ndarray,
    *,
    win_d: int = 1,
    win_r: int = 1,
) -> np.ndarray:
    """
    Keep only detections that are a local maximum among *detected* cells
    inside a neighborhood (2*win_d+1) x (2*win_r+1).

    Deterministic tie-break: if multiple detected cells share the same max
    power in the neighborhood, keep the lexicographically smallest (d,r).
    """
    D, R = det.shape
    det2 = np.zeros_like(det, dtype=bool)

    ys, xs = np.where(det)
    for d, r in zip(ys.tolist(), xs.tolist()):
        d0 = max(0, d - win_d)
        d1 = min(D, d + win_d + 1)
        r0 = max(0, r - win_r)
        r1 = min(R, r + win_r + 1)

        sub_det = det[d0:d1, r0:r1]
        if not np.any(sub_det):
            continue

        sub_P = P[d0:d1, r0:r1]
        # Only consider powers where det is True
        mx = float(np.max(sub_P[sub_det]))
        cut = float(P[d, r])
        if cut < mx:
            continue

        # Tie-break among detected cells with power == mx
        locs = np.argwhere((sub_det) & (sub_P == mx))  # relative (dd,rr)
        dd_min, rr_min = locs[np.lexsort((locs[:, 1], locs[:, 0]))][0]
        keep_d = d0 + int(dd_min)
        keep_r = r0 + int(rr_min)

        if d == keep_d and r == keep_r:
            det2[d, r] = True

    return det2


def cluster_detections(
    det: np.ndarray,
    *,
    connectivity: int = 8,
    min_cells: int = 2,
) -> list[Cluster]:
    """
    Connected components clustering on DET[D,R].

    connectivity: 4 or 8
    Returns list of Cluster objects.
    """
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")

    D, R = det.shape
    visited = np.zeros_like(det, dtype=bool)
    clusters: list[Cluster] = []

    if connectivity == 4:
        nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    else:
        nbrs = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1),
        ]

    for d in range(D):
        for r in range(R):
            if not det[d, r] or visited[d, r]:
                continue

            # BFS/DFS
            stack = [(d, r)]
            visited[d, r] = True
            cells: list[tuple[int, int]] = []

            dmin = dmax = d
            rmin = rmax = r

            while stack:
                cd, cr = stack.pop()
                cells.append((cd, cr))
                dmin = min(dmin, cd)
                dmax = max(dmax, cd)
                rmin = min(rmin, cr)
                rmax = max(rmax, cr)

                for dd, dr in nbrs:
                    nd = cd + dd
                    nr = cr + dr
                    if 0 <= nd < D and 0 <= nr < R and det[nd, nr] and not visited[nd, nr]:
                        visited[nd, nr] = True
                        stack.append((nd, nr))

            if len(cells) >= int(min_cells):
                clusters.append(Cluster(cells=cells, bbox=(dmin, dmax, rmin, rmax), area=len(cells)))

    # Deterministic ordering: sort by (peak-ish location) then area
    # (Useful for repeatability)
    clusters.sort(key=lambda c: (c.bbox[2], c.bbox[0], -c.area))
    return clusters
