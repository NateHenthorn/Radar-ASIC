# ifx_pkg_dump.py
import pkgutil
import ifxradarsdk
import importlib

print("ifxradarsdk file:", ifxradarsdk.__file__)
print("ifxradarsdk path:", list(ifxradarsdk.__path__))

mods = []
for m in pkgutil.iter_modules(ifxradarsdk.__path__, ifxradarsdk.__name__ + "."):
    mods.append(m.name)

mods = sorted(mods)
print("\nSubmodules:")
for name in mods:
    print(" ", name)

# Try importing likely submodules and print key symbols
LIKELY = [
    "ifxradarsdk.device",
    "ifxradarsdk.fmcw",
    "ifxradarsdk.avian",
    "ifxradarsdk.radar_device",
    "ifxradarsdk.api",
]

print("\nProbe likely imports:")
for name in LIKELY:
    try:
        mod = importlib.import_module(name)
        keys = [k for k in dir(mod) if ("Device" in k or "device" in k or "Fmcw" in k or "fmcw" in k)]
        print(f"[OK] {name}  keys={keys[:40]}")
    except Exception as e:
        print(f"[no] {name}: {e}")
