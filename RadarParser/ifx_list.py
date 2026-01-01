# ifx_list.py
import ifxradarsdk as sdk

print("ifxradarsdk:", sdk.__file__)

# Most installs expose a Device/DeviceFmcw entry point
# We'll try a few common APIs depending on SDK version.
candidates = []

for attr in ["DeviceFmcw", "Device", "RadarDevice"]:
    if hasattr(sdk, attr):
        candidates.append(attr)

print("top-level device classes:", candidates)

# Try to enumerate or open default device if enumeration exists
for fn in ["get_available_devices", "get_device_list", "enumerate_devices", "available_devices"]:
    if hasattr(sdk, fn):
        print("found:", fn, "->", getattr(sdk, fn))
        try:
            devs = getattr(sdk, fn)()
            print("devices:", devs)
        except Exception as e:
            print("calling", fn, "failed:", e)
