# check_radar.py
import sys

print("python:", sys.version)

# Try common Infineon radar sdk module names (one of these will match your kit)
CANDIDATES = [
    "ifxradarsdk",
    "ifxRadarSDK",
    "ifx_avian",
    "ifx_radar",
]

for name in CANDIDATES:
    try:
        m = __import__(name)
        print(f"[OK] imported {name} -> {m.__file__}")
        break
    except Exception as e:
        print(f"[no] {name}: {e}")
else:
    print("\nCouldn't import any known radar SDK modules.")
    print("If your kit has a requirements.txt, install it with:")
    print("  python -m pip install -r requirements.txt")
