from __future__ import annotations

import numpy as np


def ca_cfar_alpha(pfa: float, n_training: int) -> float:
    """
    CA-CFAR scaling for exponential noise (power) model.
    alpha = N * (Pfa^(-1/N) - 1)
    """
    if n_training <= 0:
        raise ValueError("n_training must be > 0")
    if not (0.0 < pfa < 1.0):
        raise ValueError("pfa must be in (0,1)")
    return float(n_training) * (float(pfa) ** (-1.0 / float(n_training)) - 1.0)


def _training_mask(td: int, tr: int, gd: int, gr: int) -> np.ndarray:
    win_h = 2 * (td + gd) + 1
    win_w = 2 * (tr + gr) + 1
    guard_h = 2 * gd + 1
    guard_w = 2 * gr + 1

    mask = np.ones((win_h, win_w), dtype=bool)
    mask[td : td + guard_h, tr : tr + guard_w] = False  # remove guard + CUT region
    return mask


def ca_cfar_2d(
    P: np.ndarray,
    *,
    guard: tuple[int, int] = (1, 1),
    train: tuple[int, int] = (2, 4),
    pfa: float = 1e-4,
    zero_doppler_exclude: int = 1,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """
    2D CA-CFAR on linear power map.

    Returns:
      DET: [D,R] bool
      SNR: [D,R] float32 (linear ratio P/noise where DET True else 0)
    """
    D, R = P.shape
    gd, gr = guard
    td, tr = train

    det = np.zeros((D, R), dtype=bool)
    snr = np.zeros((D, R), dtype=np.float32)

    d0 = td + gd
    r0 = tr + gr

    zero = D // 2  # after fftshift

    mask = _training_mask(td, tr, gd, gr)
    n_training = int(mask.sum())
    alpha = ca_cfar_alpha(pfa, n_training)

    for d in range(d0, D - d0):
        if abs(d - zero) <= int(zero_doppler_exclude):
            continue

        for r in range(r0, R - r0):
            d_lo = d - (td + gd)
            d_hi = d + (td + gd) + 1
            r_lo = r - (tr + gr)
            r_hi = r + (tr + gr) + 1

            win = P[d_lo:d_hi, r_lo:r_hi]
            noise = float(np.mean(win[mask]) + eps)
            cut = float(P[d, r])

            if cut > alpha * noise:
                det[d, r] = True
                snr[d, r] = np.float32(cut / noise)

    return det, snr


def os_cfar_2d(
    P: np.ndarray,
    *,
    guard: tuple[int, int] = (1, 1),
    train: tuple[int, int] = (2, 4),
    pfa: float = 1e-3,
    os_rank: float = 0.75,
    zero_doppler_exclude: int = 1,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    """
    2D OS-CFAR (Ordered Statistic CFAR) on linear power.

    Key idea:
      - Build training cell list
      - Sort
      - Choose k-th order statistic as noise estimate
        (os_rank=0.75 uses the 75th percentile)

    Threshold:
      cut > alpha * noise

    Notes:
      - The *exact* alpha for OS-CFAR depends on assumptions and is often tuned.
      - We keep alpha derived from CA-CFAR as a good starting point, but OS noise estimate
        is much more robust to interference/clutter edges, so in practice you can run
        higher sensitivity (higher Pfa) without exploding false alarms.

    Returns:
      DET, SNR_lin = cut/noise
    """
    D, R = P.shape
    gd, gr = guard
    td, tr = train

    det = np.zeros((D, R), dtype=bool)
    snr = np.zeros((D, R), dtype=np.float32)

    d0 = td + gd
    r0 = tr + gr

    zero = D // 2

    mask = _training_mask(td, tr, gd, gr)
    n_training = int(mask.sum())

    # Starting-point alpha (treat like CA-CFAR scaling)
    alpha = ca_cfar_alpha(pfa, n_training)

    # rank -> index
    os_rank = float(os_rank)
    if not (0.0 < os_rank < 1.0):
        raise ValueError("os_rank must be in (0,1)")
    k_idx = int(np.clip(np.floor(os_rank * (n_training - 1)), 0, n_training - 1))

    for d in range(d0, D - d0):
        if abs(d - zero) <= int(zero_doppler_exclude):
            continue

        for r in range(r0, R - r0):
            d_lo = d - (td + gd)
            d_hi = d + (td + gd) + 1
            r_lo = r - (tr + gr)
            r_hi = r + (tr + gr) + 1

            win = P[d_lo:d_hi, r_lo:r_hi]
            train_cells = win[mask].astype(np.float64)
            train_cells.sort()

            noise = float(train_cells[k_idx] + eps)
            cut = float(P[d, r])

            if cut > alpha * noise:
                det[d, r] = True
                snr[d, r] = np.float32(cut / noise)

    return det, snr
