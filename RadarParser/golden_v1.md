
Result: parser reads the IFRB header, reshapes to `(2236, 10, 64, 2)` complex IQ, and also loads the advanceddata range profile. Next:
- range FFT sanity check
- range–Doppler (2D FFT)
- CFAR
- then using the same math as the reference for FPGA/ASIC acceleration


## Step 3: Validate my raw IQ parser against Infineon “advanceddata”
Now that I can load the raw IQ (`.raw.bin`) and also load `.tjsfadvanceddata`, the next goal is to sanity-check that my range FFT matches what the GUI is internally producing.

What I did:
- compute range FFT magnitude from raw IQ
- average across chirps (and optionally across both RX)
- compare against the `.tjsfadvanceddata` range profile for the same frame

Important detail:
- my FFT from 64 samples only gives 33 positive-frequency bins, but Infineon advanceddata has 104 bins.
- so the GUI is doing extra processing (different FFT size / zero-padding / smoothing / mapping).
- for now I interpolate my profile to 104 bins so I can compare peak location and overall shape.

Success criteria:
- peaks show up in the same general bin region
- similar profile shape after normalization
- not expecting identical scaling


## Step 4: Lock the “golden” Python pipeline (range-only)
Once the comparison looks consistent, I’m freezing the parser + range FFT as my golden reference:
- stable IQ tensor shape: `(frames, chirps, samples, rx)`
- stable range FFT implementation (windowing + mean removal)


## Step 5: Move to range–Doppler and detection
After range is validated:
- 2D FFT (range–Doppler)
- CFAR detection
- basic visualization (RD heatmap + detections)

### Step 5 (continued): Range–Doppler sanity check
I computed a basic range–Doppler map (FFT over samples, then FFT over chirps).
With only 10 chirps, Doppler resolution is coarse, but the expected structure appears:
- strong zero-Doppler clutter band
- energy spread across range bins

This confirms the 2D FFT pipeline is correct. Next step is CFAR to suppress clutter and extract detections.

Implemented a basic 2D CA-CFAR on the range–Doppler map.
Initial detections include clutter due to strong zero-Doppler energy and limited chirp count (10).
This is expected. Next steps are zero-Doppler suppression and threshold tuning.

### Step 5 (continued): Clean up bin scaling
Using `Frame_Time_Sec` and `Chirps_Per_Frame`, I can map Doppler bins to Doppler frequency (Hz) and also velocity (m/s).
Using `Min_Distance_m` and `Max_Distance_m`, I can map range bins to meters for plotting.


## Step 6: Hardware direction
Once the full Python pipeline is correct:
- pick blocks to accelerate (range FFT first, then 2D FFT / CFAR)
- match Python math in fixed-point
- implement FPGA version → then ASIC-ready version


## Step 7: Tracking + validation loop
Now that detections are coming out of CFAR, the next step is to turn noisy detections into something stable and meaningful over time.

What I implemented:
- simple deterministic tracker (no Kalman yet)
- range + velocity gating
- hit / miss counting
- track confirmation and deletion logic

Each frame:
- take CFAR detections
- prune to peaks
- cluster them
- convert clusters into measurements (range, velocity, SNR)
- associate measurements to existing tracks
- update track state
- spawn new tracks if needed

Tracks are only considered confirmed after multiple hits across frames.
This prevents single-frame clutter from becoming real tracks.

I also added a pending-birth stage (M-of-N logic):
- measurements must repeat across several frames before becoming a real track
- this dramatically reduces false tracks from clutter

At this point the pipeline is:
**raw IQ → RD power → CFAR → peak prune → clusters → measurements → tracks**

### Step 7 (continued): Tracking sanity checks
To verify the tracker is behaving correctly, I exported all tracks to CSV and wrote a separate analysis script.

What I looked at:
- track length (points per track)
- number of confirmed points per track
- time-to-confirm
- gaps inside tracks
- fragmentation (tracks splitting into multiple segments)

Results so far:
- very low fragmentation
- almost no gaps inside tracks
- confirmation happens quickly (2–3 frames)
- most tracks are short, which is expected given sparse detections
- one long, stable, confirmed track appears consistently

This tells me the tracker logic itself is stable and deterministic.

### Step 7 (continued): What this means
At this point, the Python pipeline is no longer just “working” — it is validated:
- raw IQ parsing is correct
- FFT math is correct
- CFAR is doing what it should (even with limited chirps)
- tracking logic is stable and explainable
- outputs are analyzable offline (CSV + plots)
- visualization pipeline works (viz_from_detbin + viz_run; had to wire to `RadarSession.run_frame` + fix field names)

This is now suitable as a golden reference for hardware.

### Step 7 (continued): What this is not yet
- not optimized for performance
- not fixed-point
- not hardware-accurate

That is intentional.
The goal here is correctness first, then controlled migration to hardware.

### Step 7 (final): Ready for hardware
From here, the path is clear:
- freeze the Python math
- choose fixed-point formats
- implement range FFT in hardware
- then Doppler FFT
- then CFAR
- then minimal tracking state machine

At this point, Distance2GoL is no longer a black box — it’s fully understood end-to-end.


---

# Golden Math Spec (Frozen v1)

This section is the “do-not-change” reference behavior for hardware.

## A) RD Power (2D FFT) — FULLY FROZEN
Function: `rd_power(iq, frame, rx, meta) -> P`

Inputs:
- `iq`: `[F,C,S,RX] complex64`
- `frame`: int
- `rx`: int
- `meta.N_range` (default 128)
- `meta.N_dopp` (default 16)

Frozen FFT sizes / output:
- Range FFT: `S=64 -> N_range` (zero-pad)
- Doppler FFT: `C=10 -> N_dopp` (zero-pad)
- Output `P`: `[D,R] float32`, where:
  - `D = meta.N_dopp`
  - `R = meta.N_range//2 + 1` (keep positive half)
- Doppler axis is `fftshift`’d.

Exact math:
1) Extract one frame + RX:
- `x = iq[frame, :, :, rx]` shape `[C,S]`

2) Checks:
- `meta.N_range >= S`
- `meta.N_dopp >= C`

3) DC remove per chirp:
- `x = x - mean(x, axis=1, keepdims=True)`

4) Windows (native lengths):
- `w_range = hann(S)`  (length 64)
- `w_dopp  = hann(C)`  (length 10)

5) Range FFT (zero-pad to `N_range`):
- `xw = x * w_range[None, :]`
- `Xr_full = fft(xw, n=meta.N_range, axis=1)`  shape `[C, N_range]`
- `Xr = Xr_full[:, :R]` where `R = meta.N_range//2 + 1`  shape `[C,R]`

6) Doppler FFT (zero-pad to `N_dopp`, then fftshift):
- `Xr_w = Xr * w_dopp[:, None]`
- `Xrd = fft(Xr_w, n=meta.N_dopp, axis=0)` shape `[D,R]`
- `Xrd = fftshift(Xrd, axes=0)`

7) Power (linear):
- `P = (real(Xrd)^2 + imag(Xrd)^2).astype(float32)`

## B) CFAR (2D) on RD power (linear)
### CA-CFAR
- Input: `P[D,R]` linear power
- training mask excludes CUT+guard, includes train ring
- noise estimate:
  - `noise = mean(training_cells) + eps`
- alpha scaling (exponential power model):
  - `alpha = N * (Pfa^(-1/N) - 1)`
- detection:
  - `det = (cut > alpha * noise)`
- snr output:
  - `snr_lin = cut/noise` where det true else 0

### OS-CFAR
- Input: `P[D,R]` linear power
- training cells are gathered and sorted
- pick ordered-statistic:
  - `k = floor(os_rank*(N-1))` clipped to `[0, N-1]`
  - `noise = training_sorted[k] + eps`
- **alpha is still CA-derived**:
  - `alpha = ca_cfar_alpha(pfa, N)`
- detection + snr output same as CA:
  - `cut > alpha*noise`
  - `snr_lin = cut/noise`

### Zero-Doppler exclusion (frozen)
- Let `zero = D//2` (after fftshift)
- skip rows where:
  - `abs(d - zero) <= zero_doppler_exclude`

## C) Peak pruning (post-CFAR) — FULLY FROZEN
We prune CFAR detections down to only local maxima *among detected cells*.

Function: `prune_to_local_max(det, P, win_d, win_r)`

Behavior:
- For each detected cell `(d,r)`:
  - look at neighborhood:
    - `d0..d1 = [d-win_d, d+win_d]` clipped to map bounds
    - `r0..r1 = [r-win_r, r+win_r]` clipped to map bounds
  - consider **only cells in that neighborhood where `det==True`**
  - compute:
    - `mx = max(P[sub_det_true])`
    - `cut = P[d,r]`
  - if `cut < mx`: discard
  - if `cut == mx`: tie-break deterministically:
    - among all detected cells in neighborhood with `P==mx`,
      keep the lexicographically smallest `(d,r)` (smallest d, then smallest r)
- Output: boolean `det_peaks` same shape

## D) Clustering — FULLY FROZEN
Connected components on `det_peaks[D,R]`
- connectivity: 8-connected neighbors
- cluster accept if `len(cells) >= min_cells`
- cluster stores:
  - `cells`, `bbox(dmin,dmax,rmin,rmax)`, `area`
- deterministic ordering:
  - sort by `(rmin, dmin, -area)`

## E) Measurements — FULLY FROZEN
Function: `clusters_to_measurements(clusters, P, SNR_lin, meta, C, snr_min_db)`

For each cluster:
1) Extract cell indices:
- `ds = [d for (d,r) in cl.cells]`
- `rs = [r for (d,r) in cl.cells]`

2) Power-weighted centroid in bin space:
- `w = P[ds, rs]`
- `wsum = sum(w) + eps`
- `r_hat = sum(w*rs)/wsum`
- `d_hat = sum(w*ds)/wsum`

3) Convert centroid to physical units via **linear interpolation** on precomputed axes:
- `rng = range_axis_m(R, meta)`
- `vel = doppler_axis_mps(D, C, meta)`

Range:
- `r0=floor(r_hat)`, `r1=r0+1` clipped
- `t = r_hat - r0`
- `range_m = (1-t)*rng[r0] + t*rng[r1]`

Velocity:
- `d0=floor(d_hat)`, `d1=d0+1` clipped
- `u = d_hat - d0`
- `vel_mps = (1-u)*vel[d0] + u*vel[d1]`

4) Peak power:
- `peak_power = max(P[ds, rs])`

5) SNR:
- `snr_lin_peak = max(SNR_lin[ds, rs]) + eps`
- `snr_db = 10*log10(snr_lin_peak)`

6) Threshold:
- Only keep if `snr_db >= snr_min_db`

7) Output Measurement fields:
- `range_bin_hat = r_hat`
- `doppler_bin_hat = d_hat`
- `range_m, vel_mps, snr_db, peak_power, area`

8) Deterministic ordering of measurements:
- sort by `(-snr_db, range_m, vel_mps)`

## F) Tracker — FULLY FROZEN
Deterministic multi-target tracker:
- constant-velocity prediction: `r_pred = r + v*dt`, `v_pred = v`
- gating:
  - `|dr| <= gate_r_m` AND `|dv| <= gate_v_mps`
- cost:
  - `(dr/gate_r_m) + (dv/gate_v_mps)`
- association:
  - greedy NN over all candidate pairs
  - sort by `(cost, track_id, meas_idx)`
- update:
  - range: `r = r_pred + alpha*(m.r - r_pred)`
  - velocity: `v = v_pred + beta*(m.v - v_pred)`
- lifecycle:
  - confirm when hits >= `confirm_hits`
  - delete when misses >= `delete_misses` (kept if misses < delete_misses)
- pending birth (M-of-N):
  - uses init gates (`init_gate_r_m`, `init_gate_v_mps`)
  - rejects low-SNR measurements for birth if `m.snr_db < create_snr_db`
  - expires pending if `(age >= init_window) OR (misses >= 3)`
  - promotes if `hits >= init_hits`
  - promotion order: highest SNR first (`-last_snr_db`, then range, then vel)
  - new track starts `age=1, hits=1, confirmed=False`

## G) Visualization tooling (now working)
- `viz_from_detbin` works and writes run artifacts
- `viz_run` works after wiring to actual session API (`run_frame`) and fixing field names (`rd_power`, `det_mask`, etc.)
- `save_every` works (50 was stable; 10 previously hit a matplotlib tight_layout hang)

---

# Next To-Do (fixed-point / RTL planning)
Now that RD power + measurement math is fully frozen, the next step is hardware planning:
- pick fixed-point formats for:
  - IQ input (int16 I/Q)
  - window coeffs (hann)
  - FFT internal growth (range + doppler)
  - power accumulation (re^2 + im^2)
  - CFAR noise + alpha scaling
  - snr_lin + log10 approximation strategy (or defer db conversion to CPU)
  - centroid (weighted sums / division)
- decide block boundaries for FPGA/ASIC:
  - range FFT block
  - doppler FFT block
  - power + CFAR block
  - peak prune + cluster (maybe CPU first)
  - measurement + tracker (likely CPU first, then migrate)

