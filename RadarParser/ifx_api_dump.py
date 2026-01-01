import ifxradarsdk as sdk
print("module:", sdk.__file__)
print("\n".join([n for n in dir(sdk) if "Device" in n or "device" in n or "Fmcw" in n or "fmcw" in n]))
