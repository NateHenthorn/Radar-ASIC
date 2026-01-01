# live_visual.py (hardened)
import sys, re, time, traceback
import numpy as np
import matplotlib.pyplot as plt

line_re = re.compile(
    r"^\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([0-9eE\+\-\.]+)\s*$"
)

# ---- knobs ----
RX_PICK = 1
SAMPLES_PER_CHIRP = 64
N_RANGE = 128
SHOW_WATERFALL = True
WATERFALL_FRAMES = 150

# Buffers keyed by (chirp, sample) for I/Q for one frame+rx
I_buf = {}
Q_buf = {}
cur_frame = None

# Waterfall storage: rows are frames, cols are range bins
wf = []

def hann(n: int) -> np.ndarray:
    if n <= 1:
        return np.ones(n, dtype=np.float32)
    k = np.arange(n, dtype=np.float32)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * k / (n - 1))

w_range = hann(SAMPLES_PER_CHIRP)

# ---- Matplotlib setup ----
plt.ion()
fig, ax = plt.subplots()
im = None
cbar = None

ax.set_title("Live Range Waterfall (waiting for data...)")
ax.set_xlabel("Range bin")
ax.set_ylabel("Frame history (newest at bottom)")

plt.show(block=False)
plt.pause(0.2)  # ensure window actually appears

print("[live_visual] started; backend =", plt.get_backend(), file=sys.stderr, flush=True)

def draw_waterfall(img: np.ndarray, title: str):
    global im, cbar
    if im is None:
        im = ax.imshow(img, aspect="auto", origin="upper", interpolation="nearest", vmin=-60, vmax=0)
        cbar = fig.colorbar(im, ax=ax, label="dB")
    else:
        im.set_data(img)
        im.set_extent((0, img.shape[1] - 1, img.shape[0] - 1, 0))

    ax.set_title(title)
    fig.canvas.draw_idle()
    plt.pause(0.001)

def draw_profile(prof: np.ndarray, title: str):
    ax.cla()
    ax.plot(prof)
    ax.grid(True)
    ax.set_title(title)
    ax.set_xlabel("Range bin")
    ax.set_ylabel("Magnitude (a.u.)")
    fig.canvas.draw_idle()
    plt.pause(0.001)

def reset_buffers():
    I_buf.clear()
    Q_buf.clear()

def finalize_frame(frame_id: int):
    global wf

    chirps = sorted({c for (c, s) in I_buf.keys()})
    if not chirps:
        return

    C = max(chirps) + 1
    S = SAMPLES_PER_CHIRP

    I = np.zeros((C, S), dtype=np.float32)
    Q = np.zeros((C, S), dtype=np.float32)

    for (c, s), v in I_buf.items():
        if 0 <= c < C and 0 <= s < S:
            I[c, s] = v
    for (c, s), v in Q_buf.items():
        if 0 <= c < C and 0 <= s < S:
            Q[c, s] = v

    iq = ((I.astype(np.float32) + 1j * Q.astype(np.float32)) * w_range[None, :]).astype(np.complex64)

    # full complex FFT (range FFT)
    rng = np.fft.fft(iq, n=N_RANGE, axis=1)
    prof = np.mean(np.abs(rng), axis=0).astype(np.float32)

    # optional: only show positive range bins (like rfft would)
    prof = prof[: (N_RANGE // 2)]

    eps = 1e-6
    prof_db = 20.0 * np.log10(np.maximum(prof, eps))
    prof_db = np.clip(prof_db, -60, 0)

    if SHOW_WATERFALL:
        wf.append(prof_db)
        if len(wf) > WATERFALL_FRAMES:
            wf = wf[-WATERFALL_FRAMES:]
        img = np.vstack(wf)
        draw_waterfall(img, f"Live Range Waterfall — frame {frame_id}")
    else:
        draw_profile(prof, f"Live Range Profile — frame {frame_id}")

def main():
    global cur_frame

    last_gui_pump = time.time()
    last_status = time.time()
    lines_seen = 0
    frames_done = 0

    # Read bytes to avoid decode crashes; ignore garbage bytes safely
    for raw in sys.stdin.buffer:
        # Pump GUI even if we aren't finalizing frames yet
        now = time.time()
        if now - last_gui_pump > 0.05:
            plt.pause(0.001)
            last_gui_pump = now

        try:
            line = raw.decode("utf-8", errors="ignore").strip()
        except Exception:
            continue

        if not line:
            continue

        m = line_re.match(line)
        if not m:
            continue

        lines_seen += 1
        frame = int(m.group(1))
        chirp = int(m.group(2))
        rx    = int(m.group(3))
        adc   = int(m.group(4))
        sample= int(m.group(5))
        val   = float(m.group(6))
        if not np.isfinite(val):
            continue

        # Optional RX filter
        if RX_PICK is not None and rx != RX_PICK:
            continue

        if cur_frame is None:
            cur_frame = frame

        if frame != cur_frame:
            finalize_frame(cur_frame)
            frames_done += 1
            reset_buffers()
            cur_frame = frame

        key = (chirp, sample)
        if adc == 0:
            I_buf[key] = val
        elif adc == 1:
            Q_buf[key] = val

        if now - last_status > 1.0:
            print(f"[live_visual] lines={lines_seen} frames={frames_done} cur_frame={cur_frame}",
                  file=sys.stderr, flush=True)
            last_status = now

    # Flush last partial frame if stream ends
    if cur_frame is not None:
        finalize_frame(cur_frame)

    # ---- keep window open until user closes it ----
    print("[live_visual] stream ended; close the plot window to exit.", file=sys.stderr, flush=True)
    plt.ioff()
    plt.show()   # blocks until you close the window


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n[live_visual] CRASH:\n", file=sys.stderr)
        traceback.print_exc()
        raise
