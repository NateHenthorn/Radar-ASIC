# ifx_find_device.py
import pkgutil, importlib, inspect
import ifxradarsdk

hits = []

for m in pkgutil.walk_packages(ifxradarsdk.__path__, ifxradarsdk.__name__ + "."):
    name = m.name
    try:
        mod = importlib.import_module(name)
    except Exception:
        continue

    # Look for classes or callables with likely names
    for sym in ["Device", "DeviceFmcw", "RadarDevice", "open", "connect", "get_next_frame"]:
        if hasattr(mod, sym):
            obj = getattr(mod, sym)
            hits.append((name, sym, type(obj).__name__))

print("Hits:")
for h in hits[:200]:
    print(" ", h)
print(f"\nTotal hits: {len(hits)}")
