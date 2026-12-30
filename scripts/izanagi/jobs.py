"""Processes started by Maya: ActionMesh V2, and the solver on Maya's own Python."""
import collections
import os
import subprocess
import sys
import threading

import maya.cmds as cmds
import maya.utils

SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def python():
    """mayapy of the running Maya."""
    folder = os.path.join(os.environ.get("MAYA_LOCATION", os.path.dirname(os.path.dirname(sys.executable))), "bin")
    return os.path.join(folder, "mayapy.exe" if os.name == "nt" else "mayapy")


def libraries():
    """numpy and scipy for the solver, apart from Maya's own packages, one folder per version."""
    return os.path.join(cmds.internalVar(userAppDir=True), "izanagi", "python%d%d" % sys.version_info[:2])


def ready():
    return all(os.path.isdir(os.path.join(libraries(), p)) for p in ("numpy", "scipy"))


def solver_command(*args):
    return [python(), "-u", "-m", "izanagi.solver"] + list(args)


def install_command():
    return [python(), "-m", "pip", "install", "--upgrade", "--only-binary=:all:", "--target", libraries(), "numpy", "scipy"]


def footage_libraries():
    """opencv, onnxruntime and torch for tools/footage.py, apart from the solver's: they are large."""
    return libraries() + "_footage"


def _missing():
    """What tools/ needs and is not there yet. On Windows the onnxruntime that uses the graphics card, any make of it."""
    has = lambda *p: os.path.exists(os.path.join(footage_libraries(), *p))
    card = has("onnxruntime", "capi", "DirectML.dll") if os.name == "nt" else has("onnxruntime")
    return [name for name, there in (("opencv-python-headless", has("cv2")), ("torch", has("torch")), ("numpy", has("numpy")), ("scipy", has("scipy")),
                                     ("onnxruntime-directml" if os.name == "nt" else "onnxruntime", card)) if not there]


def footage_ready():
    return not _missing()


def install_footage_command():
    todo = _missing()
    alone = ["--no-deps"] if len(todo) == 1 and os.path.isdir(os.path.join(footage_libraries(), "onnxruntime")) else []  # the rest is there
    return [python(), "-m", "pip", "install", "--upgrade", "--only-binary=:all:", "--target", footage_libraries()] + alone + todo


def models():
    """The networks for the pins: tools/models.py downloads them."""
    return os.path.join(os.path.dirname(libraries()), "models")


def model(name):
    file = {"track": "tapnextpp.pt", "depth": "depth_anything_v2_vits_dynamic.onnx", "animal": "superanimal_quadruped_hrnet_w32.pt"}[name]
    return os.path.isfile(os.path.join(models(), file))


def paint_ready():
    """The texture tools need opencv only, not the large part."""
    return os.path.isdir(os.path.join(footage_libraries(), "cv2"))


def install_paint_command():
    return [python(), "-m", "pip", "install", "--upgrade", "--only-binary=:all:", "--target", footage_libraries(), "opencv-python-headless", "numpy", "scipy"]


def footage_command(*args):
    tool = args[0]
    return [python(), "-u", os.path.join(os.path.dirname(SCRIPTS), "tools", tool)] + list(args[1:])


def bodies():
    """The good bodies: the ones that came with IZANAGI, and the ones that a person kept."""
    return [os.path.join(os.path.dirname(SCRIPTS), "bodies"), os.path.join(os.path.dirname(libraries()), "bodies")]


def shelf():
    """[(kind, name, file, picture)] of every good body."""
    out = []
    for folder in bodies():
        for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else ():
            if name.endswith(".body.npz") and "_" in name:
                kind, word = name[:-9].split("_", 1)
                out.append((kind, word.replace("-", " "), os.path.join(folder, name), os.path.join(folder, name[:-9] + ".jpg")))
    return out


def footage_environment():
    env = solver_environment()
    env["IZANAGI_BODIES"] = bodies()[1]
    env["PYTHONPATH"] = os.pathsep.join([footage_libraries(), SCRIPTS])
    env["IZANAGI_MODELS"] = models()
    return env


def solver_environment():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([libraries(), SCRIPTS])
    env["PYTHONIOENCODING"] = "utf-8"
    env["IZANAGI_LESSONS"] = os.path.join(os.path.dirname(libraries()), "lessons")  # what it learned from approved rigs
    env.setdefault("OPENBLAS_NUM_THREADS", "2")  # many small sums: more threads only wait for each other
    return env


def show(path):
    """A picture or a folder, in the program that this computer opens it with."""
    if os.name == "nt":
        os.startfile(os.path.normpath(path))
    else:
        import webbrowser
        webbrowser.open("file://" + path)


def clean_environment():
    """For another Python (ActionMesh's): nothing of Maya's."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "MAYA", "QT_")) and k != "LD_LIBRARY_PATH"}
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _full_speed(process):
    """Windows 11 moves a process without a window to the slow cores. Not this one: the solver is three times as fast without that."""
    if os.name != "nt":
        return
    import ctypes

    class State(ctypes.Structure):
        _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]
    try:
        state = State(1, 1, 0)  # execution speed: in our hands, and not throttled
        ctypes.windll.kernel32.SetProcessInformation(ctypes.c_void_p(int(process._handle)), 4, ctypes.byref(state), ctypes.sizeof(state))
    except (AttributeError, OSError):  # an older Windows does not have it, nor the slow cores
        pass


class Job:
    """A process whose output goes to `log` and whose end calls `done(ok)`, both on Maya's
    main thread."""

    def __init__(self, command, env, log, done, cwd=None):
        self.log, self.done, self.stopped, self.waiting = log, done, False, collections.deque()
        flags = dict(creationflags=0x08000000) if os.name == "nt" else {}  # no console window
        self.process = subprocess.Popen(command, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, **flags)
        _full_speed(self.process)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.process.stdout:
            text = line.decode("utf-8", "replace").rstrip().split("\r")[-1]
            if text:
                self._say(self.log, text)
        self._say(self.done, self.process.wait() == 0 and not self.stopped)

    def _say(self, method, what):
        """In this order, whatever Maya does with the calls that wait."""
        self.waiting.append((method, what))
        maya.utils.executeDeferred(self._next)

    def _next(self):
        method, what = self.waiting.popleft()
        method(what)

    def stop(self):
        self.stopped = True
        self.process.terminate()
