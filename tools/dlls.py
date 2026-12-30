"""Import this before torch. Maya brings its own, older libiomp5md.dll in its bin folder, and Windows would hand that one to
torch: 'The specified procedure could not be found'. So torch's own libraries are loaded first, by their full path."""
import glob, os, sys

# Threads that wait must not keep the processor busy: next to another program, one look of a network took 15 seconds instead of 0.4.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")  # the same, for the threads of Intel in torch on Windows

if os.name == "nt":
    import ctypes
    from ctypes import wintypes
    for folder in (os.path.join(p, "torch", "lib") for p in sys.path):
        if os.path.isdir(folder):
            load = ctypes.WinDLL("kernel32").LoadLibraryExW
            load.restype, load.argtypes = ctypes.c_void_p, (wintypes.LPCWSTR, ctypes.c_void_p, wintypes.DWORD)
            files = sorted(glob.glob(os.path.join(folder, "*.dll")), key=lambda f: "iomp" not in f)
            for file in files:
                load(os.path.abspath(file), None, 0x1100)  # its neighbours come from its own folder, not from Maya's
            break
