from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt


# ===============================
# Small helpers (axes)
# ===============================

def doppler_axis_hz(num_chirps: int, frame_time_sec: float) -> np.ndarray:
    prf = num_chirps / frame_time_sec
    return np.fft.fftshift(np.fft.fftfreq(num_chirps, d=1.0 / prf))


def doppler_axis_ms(num_chirps: int, frame_time_sec: float, fc_hz: float = 24e9) -> np.ndarray:
    c = 299_792_458.0
    lam = c / fc_hz
    fd = doppler_axis_hz(num_chirps, frame_time_sec)
    return 0.5 * lam * fd


def range_axis_m(num_range_bins: int, rmin_m: float, rmax_m: float) -> np.ndarray:
    return np.linspace(rmin_m, rmax_m, num_range_bins)


def compute_range_doppler_db(iq: np.ndarray, frame=0, rx=0, notch_db: float = 0.0) -> np.ndarray:
    """
    Returns RD map in dB, shape [doppler_bins, range_bins]
    """
    x = iq[frame, :, :, rx]  # [chirps, samples]
    x = x - np.mean(x, axis=1, keepdims=True)

    C, S = x.shape
    w_range = np.hanning(S).astype(np.float32)
    w_dopp  = np.hanning(C).astype(np.float32)

    # Range FFT -> keep positive half
    Xr = np.fft.fft(x * w_range, axis=1)[:, : (S // 2 + 1)]  # [C, R]

    # Doppler FFT across chirps
    Xrd = np.fft.fft(Xr * w_dopp[:, None], axis=0)  # [C, R]
    Xrd = np.fft.fftshift(Xrd, axes=0)

    rd_db = 20.0 * np.log10(np.abs(Xrd) + 1e-6)

    # Optional notch applied in dB (visual / clutter suppression)
    if notch_db > 0:
        zero = rd_db.shape[0] // 2
        rd_db[zero - 1: zero + 2, :] -= notch_db

    return rd_db


def track_rd_centroid_per_frame(
    iq: np.ndarray,
    frame_range,
    rx: int,
    frame_time_sec: float,
    rmin_m: float,
    rmax_m: float,
    threshold_db: float = 6.0,
    zero_doppler_exclude: int = 1,
    fc_hz: float = 24e9,
):
    """
    Best “quick win” tracker:
      - Build RD map (dB)
      - Convert to linear power
      - Exclude zero-Doppler bins (clutter)
      - Choose range bin by max power over Doppler
      - Estimate velocity by Doppler centroid at that range bin
      - Compute a simple SNR-ish metric vs median noise at that range

    Returns: list[dict] with frame, range_bin, range_m, vel_ms, snr_db
    """
    tracks = []

    for f in frame_range:
        rd_db = compute_range_doppler_db(iq, frame=f, rx=rx, notch_db=0.0)

        D, R = rd_db.shape
        rd_pow = 10.0 ** (rd_db / 10.0)  # linear power

        # exclude zero-Doppler clutter bins
        z = D // 2
        dmask = np.ones(D, dtype=bool)
        lo = max(0, z - zero_doppler_exclude)
        hi = min(D, z + zero_doppler_exclude + 1)
        dmask[lo:hi] = False

        rd_pow_use = rd_pow[dmask, :]  # [(D-removed), R]

        # Range score = max power over Doppler (after exclusion)
        range_score = np.max(rd_pow_use, axis=0)  # [R]
        rbin = int(np.argmax(range_score))
        peak_pow = float(range_score[rbin])

        # Estimate noise at that range bin using median of Doppler powers
        noise_pow = float(np.median(rd_pow_use[:, rbin]) + 1e-12)
        snr_db = 10.0 * np.log10(peak_pow / noise_pow + 1e-12)

        # Apply threshold
        if snr_db < threshold_db:
            continue

        # Doppler centroid at chosen range bin (power-weighted)
        # Build the doppler axis that matches rd_db (fftshifted)
        vel_axis = doppler_axis_ms(D, frame_time_sec, fc_hz=fc_hz)
        pow_d = rd_pow_use[:, rbin]
        vel_ms = float(np.sum(vel_axis[dmask] * pow_d) / (np.sum(pow_d) + 1e-12))

        rng_m = range_axis_m(R, rmin_m, rmax_m)
        range_m = float(rng_m[rbin])

        tracks.append(
            dict(
                frame=int(f),
                range_bin=rbin,
                range_m=range_m,
                vel_ms=vel_ms,
                snr_db=float(snr_db),
            )
        )

    return tracks


def plot_tracks(tracks):
    if not tracks:
        print("[track] no detections to plot")
        return

    frames = np.array([t["frame"] for t in tracks])
    ranges = np.array([t["range_m"] for t in tracks])
    vels   = np.array([t["vel_ms"] for t in tracks])
    snrs   = np.array([t["snr_db"] for t in tracks])

    plt.figure()
    plt.plot(frames, ranges, ".", markersize=4)
    plt.title("Track (RD range peak) range vs frame")
    plt.xlabel("Frame")
    plt.ylabel("Range (m)")
    plt.grid(True)
    plt.show()

    plt.figure()
    plt.plot(frames, vels, ".", markersize=4)
    plt.title("Track (Doppler centroid) velocity vs frame")
    plt.xlabel("Frame")
    plt.ylabel("Velocity (m/s)")
    plt.grid(True)
    plt.show()

    plt.figure()
    plt.plot(frames, snrs, ".", markersize=4)
    plt.title("Track SNR vs frame")
    plt.xlabel("Frame")
    plt.ylabel("SNR (dB)")
    plt.grid(True)
    plt.show()

def range_axis_m(num_range_bins: int, rmin_m: float, rmax_m: float) -> np.ndarray:
    return np.linspace(rmin_m, rmax_m, num_range_bins)


def doppler_axis_hz(num_chirps: int, frame_time_sec: float) -> np.ndarray:
    # PRF (pulses/chirps per second) ~ chirps_per_frame / frame_time
    prf = num_chirps / frame_time_sec
    return np.fft.fftshift(np.fft.fftfreq(num_chirps, d=1.0 / prf))


def doppler_axis_ms(num_chirps: int, frame_time_sec: float, fc_hz: float = 24e9) -> np.ndarray:
    c = 299_792_458.0
    lam = c / fc_hz
    fd = doppler_axis_hz(num_chirps, frame_time_sec)
    # monostatic radar: v = (lambda/2) * fd
    return 0.5 * lam * fd


# ===============================
# Time / IQ sanity plots
# ===============================

def plot_time_domain(iq: np.ndarray, frame=0, chirp=0, rx=0):
    s = iq[frame, chirp, :, rx]
    plt.figure()
    plt.plot(s.real - s.real.mean())
    plt.title(f"Time-domain I (mean-removed) f={frame} c={chirp} rx={rx}")
    plt.xlabel("Sample")
    plt.ylabel("ADC")
    plt.grid(True)
    plt.show()


def plot_iq_constellation(iq: np.ndarray, frame=0, chirp=0, rx=0):
    s = iq[frame, chirp, :, rx]
    I = s.real
    Q = s.imag

    limI = np.quantile(np.abs(I), 0.99)
    limQ = np.quantile(np.abs(Q), 0.99)
    lim = float(max(limI, limQ, 1.0))

    plt.figure()
    plt.plot(I, Q, ".", markersize=4)
    plt.title(f"IQ constellation f={frame} c={chirp} rx={rx}")
    plt.xlabel("I")
    plt.ylabel("Q")
    plt.xlim(-lim, lim)
    plt.ylim(-lim, lim)
    plt.axis("equal")
    plt.grid(True)
    plt.show()


# ===============================
# Range FFT
# ===============================

def plot_range_fft(iq: np.ndarray, frame=0, chirp=0, rx=0):
    s = iq[frame, chirp, :, rx]
    s = s - np.mean(s)

    n = len(s)
    w = np.hanning(n).astype(np.float32)

    S = np.fft.fft(s * w)
    mag = np.abs(S[: (n // 2 + 1)])

    plt.figure()
    plt.plot(mag)
    plt.title(f"Range FFT magnitude f={frame} c={chirp} rx={rx}")
    plt.xlabel("FFT bin (0..N/2)")
    plt.ylabel("|FFT|")
    plt.grid(True)
    plt.show()


def plot_advanced_profile(adv: np.ndarray, frame=0):
    plt.figure()
    plt.plot(adv[frame])
    plt.title(f"Advanced range profile frame={frame}")
    plt.xlabel("Bin")
    plt.ylabel("Value")
    plt.grid(True)
    plt.show()


# ===============================
# Range profile comparison vs advanceddata
# ===============================

def compare_range_profile(iq: np.ndarray, adv: np.ndarray, frame: int = 0, rx: int | None = None):
    if rx is None:
        x = np.mean(iq[frame], axis=2)  # [chirps, samples]
        rx_label = "avg"
    else:
        x = iq[frame, :, :, rx]
        rx_label = str(rx)

    # DC removal per chirp
    x = x - np.mean(x, axis=1, keepdims=True)

    n = x.shape[1]
    w = np.hanning(n).astype(np.float32)

    X = np.fft.fft(x * w, axis=1)
    mag = np.abs(X[:, : (n // 2 + 1)])
    prof = np.mean(mag, axis=0)

    adv_bins = adv.shape[1]
    src_bins = prof.size

    prof_104 = np.interp(
        np.linspace(0.0, 1.0, adv_bins),
        np.linspace(0.0, 1.0, src_bins),
        prof,
    )

    def norm01(v):
        v = v - np.min(v)
        mx = np.max(v)
        return v / mx if mx > 0 else v

    pN = norm01(prof_104.astype(np.float64))
    aN = norm01(adv[frame].astype(np.float64))

    peak_p = int(np.argmax(pN))
    peak_a = int(np.argmax(aN))
    corr = float(np.corrcoef(pN, aN)[0, 1])

    print(f"[compare] frame={frame} rx={rx_label} peak(parser)={peak_p} peak(adv)={peak_a} corr={corr:.3f}")

    plt.figure()
    plt.plot(pN, label="Parser FFT → interp")
    plt.plot(aN, label="Advanceddata")
    plt.title("Range profile comparison")
    plt.xlabel("Bin (0..103)")
    plt.ylabel("Normalized magnitude")
    plt.grid(True)
    plt.legend()
    plt.show()


# ===============================
# Range–Doppler (this is the function you were missing)
# ===============================

def compute_range_doppler_db(
    iq: np.ndarray,
    frame: int = 0,
    rx: int = 0,
    notch_db: float = 15.0,
) -> np.ndarray:
    """
    Returns RD map in dB with shape [doppler_bins, range_bins]
    iq shape: [frames, chirps, samples, rx]
    """
    x = iq[frame, :, :, rx]  # [chirps, samples]

    # DC remove per chirp
    x = x - np.mean(x, axis=1, keepdims=True)

    C, S = x.shape
    w_range = np.hanning(S).astype(np.float32)
    w_dopp  = np.hanning(C).astype(np.float32)

    # Range FFT
    Xr = np.fft.fft(x * w_range, axis=1)[:, : (S // 2 + 1)]  # [C, R]

    # Doppler FFT across chirps
    Xrd = np.fft.fft(Xr * w_dopp[:, None], axis=0)           # [C, R]
    Xrd = np.fft.fftshift(Xrd, axes=0)

    rd_db = 20.0 * np.log10(np.abs(Xrd) + 1e-6)

    # Optional zero-Doppler notch (after fftshift)
    if notch_db and notch_db > 0:
        zero = rd_db.shape[0] // 2
        rd_db[zero - 1 : zero + 2, :] -= float(notch_db)

    return rd_db


def plot_range_doppler(
    iq: np.ndarray,
    frame: int = 0,
    rx: int = 0,
    frame_time_sec: float = 0.1,
    rmin_m: float = 1.0,
    rmax_m: float = 16.0,
):
    rd_db = compute_range_doppler_db(iq, frame=frame, rx=rx, notch_db=15.0)

    D, R = rd_db.shape
    rng_m = range_axis_m(R, rmin_m, rmax_m)
    vel_ms = doppler_axis_ms(D, frame_time_sec)

    extent = [rng_m[0], rng_m[-1], vel_ms[0], vel_ms[-1]]

    print(f"[rd] max_db={float(np.max(rd_db)):.2f} min_db={float(np.min(rd_db)):.2f}")

    plt.figure()
    plt.imshow(rd_db, aspect="auto", origin="lower", interpolation="nearest", extent=extent)
    plt.title(f"Range–Doppler (frame={frame}, rx={rx})")
    plt.xlabel("Range (m)")
    plt.ylabel("Radial velocity (m/s)")
    plt.colorbar(label="dB")
    plt.show()


# ===============================
# CA-CFAR on RD map (dB domain)
# ===============================

def cfar_2d_ca(
    rd_db: np.ndarray,
    guard_r: int = 1,
    guard_d: int = 1,
    train_r: int = 4,
    train_d: int = 2,
    threshold_db: float = 12.0,
    zero_doppler_exclude: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      det: boolean mask [D, R]
      snr_db: per-cell "CUT - mean(training)" (only meaningful where det==True)
    """
    D, R = rd_db.shape
    det = np.zeros((D, R), dtype=bool)
    snr_db = np.zeros((D, R), dtype=np.float32)

    d0 = train_d + guard_d
    r0 = train_r + guard_r

    zero = D // 2  # after fftshift

    for d in range(d0, D - d0):
        # exclude zero-Doppler clutter band (center row +/- N)
        if abs(d - zero) <= int(zero_doppler_exclude):
            continue

        for r in range(r0, R - r0):
            d_lo = d - (train_d + guard_d)
            d_hi = d + (train_d + guard_d) + 1
            r_lo = r - (train_r + guard_r)
            r_hi = r + (train_r + guard_r) + 1

            win = rd_db[d_lo:d_hi, r_lo:r_hi]

            # mask out guard + CUT
            mask = np.ones_like(win, dtype=bool)
            mask[
                train_d : train_d + 2 * guard_d + 1,
                train_r : train_r + 2 * guard_r + 1,
            ] = False

            noise = float(np.mean(win[mask]))
            cut = float(rd_db[d, r])
            snr = cut - noise

            if snr > float(threshold_db):
                det[d, r] = True
                snr_db[d, r] = snr

    return det, snr_db


def plot_range_doppler_cfar(
    iq: np.ndarray,
    frame: int = 0,
    rx: int = 0,
    frame_time_sec: float = 0.1,
    rmin_m: float = 1.0,
    rmax_m: float = 16.0,
    threshold_db: float = 12.0,
    zero_doppler_exclude: int = 1,
    csv_path: Path | None = None,
):
    rd_db = compute_range_doppler_db(iq, frame=frame, rx=rx, notch_db=0.0)  # raw RD
    det, snr_db = cfar_2d_ca(
        rd_db,
        threshold_db=threshold_db,
        zero_doppler_exclude=zero_doppler_exclude,
    )

    D, R = rd_db.shape
    rng_m = range_axis_m(R, rmin_m, rmax_m)
    vel_ms = doppler_axis_ms(D, frame_time_sec)
    extent = [rng_m[0], rng_m[-1], vel_ms[0], vel_ms[-1]]

    # optional CSV for this frame only
    if csv_path is not None:
        ys, xs = np.where(det)
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "rx", "range_bin", "doppler_bin", "range_m", "vel_mps", "snr_db"])
            for d, r in zip(ys.tolist(), xs.tolist()):
                w.writerow([frame, rx, r, d, float(rng_m[r]), float(vel_ms[d]), float(snr_db[d, r])])
        print(f"[csv] wrote {int(det.sum())} detections -> {csv_path}")

    print(f"[cfar] detections = {int(det.sum())}  (threshold_db={threshold_db:.1f}, zero_doppler_exclude=±{int(zero_doppler_exclude)})")

    plt.figure()
    plt.imshow(rd_db, aspect="auto", origin="lower", interpolation="nearest", extent=extent)
    ys, xs = np.where(det)
    if ys.size:
        plt.scatter(rng_m[xs], vel_ms[ys], s=14, marker="o")
    plt.title(f"Range–Doppler + CA-CFAR (frame={frame}, rx={rx})")
    plt.xlabel("Range (m)")
    plt.ylabel("Radial velocity (m/s)")
    plt.colorbar(label="dB")
    plt.show()

    return det, snr_db


# ===============================
# Tracking utilities
# ===============================

@dataclass
class TrackPoint:
    frame: int
    range_m: float
    vel_mps: float
    snr_db: float


def strongest_detection_per_frame(
    iq: np.ndarray,
    frame_range,
    rx: int,
    frame_time_sec: float,
    rmin_m: float,
    rmax_m: float,
    threshold_db: float,
    zero_doppler_exclude: int = 1,
) -> list[TrackPoint]:
    tracks: list[TrackPoint] = []

    # axis sizing from data
    C = iq.shape[1]
    S = iq.shape[2]
    R = (S // 2 + 1)
    rng_m = range_axis_m(R, rmin_m, rmax_m)
    vel_ms = doppler_axis_ms(C, frame_time_sec)

    for f in frame_range:
        rd_db = compute_range_doppler_db(iq, frame=f, rx=rx, notch_db=0.0)
        det, snr_map = cfar_2d_ca(
            rd_db,
            threshold_db=threshold_db,
            zero_doppler_exclude=zero_doppler_exclude,
        )

        if not np.any(det):
            continue

        ys, xs = np.where(det)
        # pick max SNR detection
        idx = int(np.argmax(snr_map[ys, xs]))
        d = int(ys[idx])
        r = int(xs[idx])

        tracks.append(
            TrackPoint(
                frame=f,
                range_m=float(rng_m[r]),
                vel_mps=float(vel_ms[d]),
                snr_db=float(snr_map[d, r]),
            )
        )

    return tracks


def plot_tracks(tracks: list[TrackPoint]):
    if not tracks:
        print("[track] no detections to plot")
        return

    frames = np.array([t.frame for t in tracks])
    ranges = np.array([t.range_m for t in tracks])
    vels = np.array([t.vel_mps for t in tracks])
    snrs = np.array([t.snr_db for t in tracks])

    plt.figure()
    plt.plot(frames, ranges, ".", markersize=4)
    plt.title("Strongest detection range vs frame")
    plt.xlabel("Frame")
    plt.ylabel("Range (m)")
    plt.grid(True)
    plt.show()

    plt.figure()
    plt.plot(frames, vels, ".", markersize=4)
    plt.title("Strongest detection velocity vs frame")
    plt.xlabel("Frame")
    plt.ylabel("Velocity (m/s)")
    plt.grid(True)
    plt.show()

    plt.figure()
    plt.plot(frames, snrs, ".", markersize=4)
    plt.title("Strongest detection SNR vs frame")
    plt.xlabel("Frame")
    plt.ylabel("SNR (dB)")
    plt.grid(True)
    plt.show()


def strongest_range_after_doppler_notch(
    iq: np.ndarray,
    frame_range,
    rx: int,
    frame_time_sec: float,
    rmin_m: float,
    rmax_m: float,
    notch_bins: int = 1,
) -> list[tuple[int, float]]:
    """
    For each frame:
      - compute RD (no notch)
      - hard-exclude Doppler bins around zero (fftshifted center +/- notch_bins)
      - take the strongest remaining cell and report its RANGE only
    Returns list of (frame, range_m)
    """
    C = iq.shape[1]
    S = iq.shape[2]
    R = (S // 2 + 1)
    rng_m = range_axis_m(R, rmin_m, rmax_m)

    out: list[tuple[int, float]] = []

    for f in frame_range:
        rd_db = compute_range_doppler_db(iq, frame=f, rx=rx, notch_db=0.0)
        D, _ = rd_db.shape
        zero = D // 2

        rd2 = rd_db.copy()
        rd2[max(0, zero - notch_bins) : min(D, zero + notch_bins + 1), :] = -1e9

        d, r = np.unravel_index(int(np.argmax(rd2)), rd2.shape)
        out.append((f, float(rng_m[int(r)])))

    return out


def plot_range_track(range_track: list[tuple[int, float]]):
    if not range_track:
        print("[range_track] empty")
        return
    frames = np.array([f for f, _ in range_track])
    ranges = np.array([r for _, r in range_track])

    plt.figure()
    plt.plot(frames, ranges, ".", markersize=4)
    plt.title("Strongest range after Doppler-notch vs frame")
    plt.xlabel("Frame")
    plt.ylabel("Range (m)")
    plt.grid(True)
    plt.show()
