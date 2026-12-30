"""API keys of the image services. They stay on this computer: encrypted by Windows for this user, never logged."""
import ctypes
import os

import maya.cmds as cmds

NAMES = dict(google=("GEMINI_API_KEY", "GOOGLE_API_KEY"), openai=("OPENAI_API_KEY",))
_session = {}


def _path(service):
    return os.path.join(cmds.internalVar(userAppDir=True), "izanagi", "key_%s.bin" % service)


def _windows(data, protect):
    """Windows' own encryption (DPAPI): only this user of this computer can read it back."""
    class Blob(ctypes.Structure):
        _fields_ = [("size", ctypes.c_ulong), ("data", ctypes.POINTER(ctypes.c_char))]
    buffer = ctypes.create_string_buffer(data, len(data))
    here, there = Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char))), Blob()
    crypt = ctypes.windll.crypt32
    call = crypt.CryptProtectData if protect else crypt.CryptUnprotectData
    if not call(ctypes.byref(here), None, None, None, None, 1, ctypes.byref(there)):
        raise RuntimeError("Windows could not %s the key." % ("store" if protect else "read"))
    out = ctypes.string_at(there.data, there.size)
    ctypes.windll.kernel32.LocalFree(ctypes.cast(there.data, ctypes.c_void_p))
    return out


def save(service, key):
    """Empty: forget it."""
    _session[service] = key
    if os.path.isfile(_path(service)):
        os.remove(_path(service))
    if key and os.name == "nt":
        os.makedirs(os.path.dirname(_path(service)), exist_ok=True)
        with open(_path(service), "wb") as f:
            f.write(_windows(key.encode(), True))


def load(service):
    if _session.get(service):
        return _session[service]
    if os.name == "nt" and os.path.isfile(_path(service)):
        with open(_path(service), "rb") as f:
            return _windows(f.read(), False).decode()
    return next((os.environ[n] for n in NAMES[service] if os.environ.get(n)), "")


def ask(service, title):
    """A field that shows dots. Returns False when cancelled."""
    try:
        from PySide6 import QtWidgets
    except ImportError:
        from PySide2 import QtWidgets
    dots = getattr(QtWidgets.QLineEdit, "Password", None) or QtWidgets.QLineEdit.EchoMode.Password
    parent = next((w for w in QtWidgets.QApplication.topLevelWidgets() if w.objectName() == "MayaWindow"), None)
    key, ok = QtWidgets.QInputDialog.getText(parent, "IZANAGI", "%s API key. It stays on this computer%s.\nLeave it empty to forget the stored one." % (
        title, ", encrypted" if os.name == "nt" else " until Maya closes"), dots, "")
    if ok:
        save(service, key.strip())
    return bool(ok)
