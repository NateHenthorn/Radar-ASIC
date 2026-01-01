# ifx_record_fmcw.py
import time
import json
import argparse
import numpy as np

from ifxradarsdk.fmcw import DeviceFmcw


def _call_if_exists(obj, name, *args, **kwargs):
    if hasattr(obj, name):
        fn = getattr(obj, name)
        if callable(fn):
            return fn(*args, **kwargs)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ifx_capture.npz", help="output .npz filename")
    ap.add_argument("--seconds", type=float, default=0.0, help="0 = run until Ctrl+C")
    ap.add_argument("--print-every", type=int, default=50, help="status print period in frames")
    args = ap.parse_args()

    print("[open] creating DeviceFmcw() ...")
    dev = DeviceFmcw()

    # Dump useful info (varies by SDK version)
    print("\n[device] type:", type(dev))
    print("[device] methods (filtered):")
    for k in sorted(dir(dev)):
        if any(x in k.lower() for x in ["config", "frame", "acq", "info", "sensor", "start", "stop", "get"]):
            print(" ", k)

    info = _call_if_exists(dev, "get_sensor_information") or _call_if_exists(dev, "get_sensor_info")
    if info is not None:
        print("\n[sensor_information]")
        try:
            # many SDK objects print nicely
            print(info)
        except Exception:
            print(repr(info))

    # Get config if possible (optional)
    cfg = _call_if_exists(dev, "get_config")
    if cfg is not None:
        print("\n[config] current:")
        try:
            print(cfg)
        except Exception:
            print(repr(cfg))
    else:
        print("\n[config] get_config() not found (ok).")

    # Some versions need explicit start
    started = False
    if hasattr(dev, "start_acquisition"):
        _call_if_exists(dev, "start_acquisition")
        started = True
    elif hasattr(dev, "start"):
        _call_if_exists(dev, "start")
        started = True

    if started:
        print("\n[acq] started acquisition")
    else:
        print("\n[acq] no explicit start required (or method not present)")

    frames = []
    t_rel = []
    t0 = time.perf_counter()

    print(f"\n[record] writing to {args.out}")
    if args.seconds > 0:
        print(f"[record] duration: {args.seconds}s")
    else:
        print("[record] duration: until Ctrl+C")

    n = 0
    last_print = time.perf_counter()

    try:
        while True:
            if args.seconds > 0 and (time.perf_counter() - t0) >= args.seconds:
                break

            # Typical method name in Infineon Python API:
            fr = _call_if_exists(dev, "get_next_frame")
            if fr is None:
                # fallback name (just in case)
                fr = _call_if_exists(dev, "get_frame")

            if fr is None:
                raise RuntimeError("Could not read frame: no get_next_frame()/get_frame() method worked.")

            # ensure numpy array (some SDK returns list/array-like)
            fr_np = np.asarray(fr)
            frames.append(fr_np)
            t_rel.append(time.perf_counter() - t0)
            n += 1

            if n % args.print_every == 0:
                now = time.perf_counter()
                dt = now - last_print
                last_print = now
                fps = args.print_every / dt if dt > 0 else float("inf")
                print(f"[status] frames={n} last_shape={fr_np.shape} ~{fps:.1f} fps")

    except KeyboardInterrupt:
        print("\n[record] Ctrl+C received, stopping...")

    finally:
        # Stop acquisition if API has it
        if hasattr(dev, "stop_acquisition"):
            _call_if_exists(dev, "stop_acquisition")
            print("[acq] stopped acquisition")
        elif hasattr(dev, "stop"):
            _call_if_exists(dev, "stop")
            print("[acq] stopped")

        # Close if supported
        if hasattr(dev, "close"):
            _call_if_exists(dev, "close")
        elif hasattr(dev, "__del__"):
            pass

    # Save
    meta = {
        "sdk": "ifxradarsdk.fmcw",
        "device_class": "DeviceFmcw",
        "seconds_requested": args.seconds,
        "frames_captured": len(frames),
        "first_frame_shape": None if not frames else tuple(frames[0].shape),
        "last_frame_shape": None if not frames else tuple(frames[-1].shape),
    }

    # Save as object array if frames vary in shape; otherwise stack
    same_shape = len(frames) > 0 and all(f.shape == frames[0].shape for f in frames)
    if same_shape:
        frames_out = np.stack(frames, axis=0)
    else:
        frames_out = np.array(frames, dtype=object)

    np.savez_compressed(
        args.out,
        frames=frames_out,
        t=np.array(t_rel, dtype=np.float64),
        meta=json.dumps(meta),
    )
    print(f"[done] saved {len(frames)} frames to {args.out}")
    print("[meta]", meta)


if __name__ == "__main__":
    main()
