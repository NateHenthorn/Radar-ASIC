# Frozen Math Spec (Golden → Hardware Contract)

This is the exact math the hardware must reproduce (within fixed-point limits).
Source of truth is `radar_golden/` in this repo.

## Inputs
- IQ tensor: complex samples per frame
- Shape per frame: C chirps x S samples x RX channels
- Current recording: C=10, S=64, RX=2
- IQ format from file: int16 interleaved I/Q (software converts to complex)

## RD Power Map (rd_power)
File: radar_golden/rd.py : rd_power()

Per frame, per RX:
1. x = iq[frame, :, :, rx]  -> shape [C,S]
2. DC remove per chirp:
   x[c, :] = x[c, :] - mean(x[c, :])
3. Apply Hann windows:
   - range window length S (64)
   - doppler window length C (10)
4. Range FFT:
   - zero-pad to N_range=128
   - FFT across samples axis
   - keep positive half only: R = N_range/2 + 1 = 65
5. Doppler FFT:
   - across chirps axis
   - zero-pad to N_dopp=16
   - FFTSHIFT across doppler axis
6. Power:
   P = Re(X)^2 + Im(X)^2
Output:
- P shape [D,R] where D=16, R=65
- Type in Python: float32 linear power

## CFAR
File: radar_golden/cfar.py
- Supports CA-CFAR and OS-CFAR
- Operates on linear power P[D,R]
- Excludes bins near zero-doppler after fftshift

Outputs:
- det_mask bool [D,R]
- snr_lin float [D,R] (cut/noise where detected else 0)

## Peak pruning
File: radar_golden/session.py : prune_to_local_max()
Keep only local maxima among detected cells with deterministic tie-break.

## Clustering
File: radar_golden/cluster.py : cluster_detections()
Connected components on det_peaks, 8-connectivity.
Outputs clusters with cell list + bbox + area.

## Measurements
File: radar_golden/measure.py : clusters_to_measurements()
For each cluster:
- power-weighted centroid in (d,r)
- convert to range_m and vel_mps using axis mapping
- snr_db = max over cluster of 10log10(snr_lin)

## Tracking
File: radar_golden/track.py : Tracker.step_debug()
Deterministic gated NN association + alpha/beta update.
Track confirm/delete logic + pending-birth M-of-N logic.
