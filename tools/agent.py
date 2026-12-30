"""One command for an AI agent that works with IZANAGI. AGENTS.md explains what to use it for. Any Python will do.

python agent.py                              what is installed, what is missing, and whether Maya is listening
python agent.py look VIDEO                   one picture of the whole video, and its numbers
python agent.py footage cut VIDEO FOLDER     runs tools/footage.py, or any other tool, with the right Python and folders
python agent.py solver match --project P     the same for python -m izanagi.solver
python agent.py run mine.py ...              the same for a program of your own
python agent.py doctor --project PROJECT     what is wrong with the motion, where, and how to repair it, with pictures and a film
python agent.py show FILE                    opens a picture or a film on the person's screen
python agent.py maya                         opens a Maya that listens, so that nobody has to press anything
python agent.py build PROJECT [--name dog] [--quads 10000] [--no-texture]     the rig in Maya, with pictures of it
python agent.py build PROJECT --shapes       puts what 'roto shapes' found on the rig that is open in Maya
python agent.py wait                         goes on reading what is still running. A tool runs on by itself when this ends
python agent.py stop                         stops it"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WINDOWS = os.name == "nt"
PATIENCE = float(os.environ.get("IZANAGI_PATIENCE", 90))  # seconds: an agent's own command must end before its time is over
PRESS = "Open one yourself: the command 'maya'. Or the person presses 'Work with an AI agent' at the bottom of the IZANAGI window, in the Maya that is open."


# ------------------------------------------------------------------ where everything is

def maya_folders():
    """The folders that Maya keeps for this person, the one that knows IZANAGI first."""
    home = os.path.expanduser("~")
    some = [os.environ.get("MAYA_APP_DIR", "")] + [os.path.join(home, *p) for p in (("Documents", "maya"), ("OneDrive", "Documents", "maya"), ("maya",))]
    some += glob.glob(os.path.join(home, "OneDrive*", "*", "maya"))
    some = [p for p in dict.fromkeys(some) if p and os.path.isdir(p)]
    return sorted(some, key=lambda p: not os.path.isdir(os.path.join(p, "izanagi")))


def _registered():
    """The Mayas that Windows knows, wherever they are installed."""
    if not WINDOWS:
        return []
    import winreg
    out, root = [], r"SOFTWARE\Autodesk\Maya"
    for year in range(2023, 2032):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"%s\%d\Setup\InstallPath" % (root, year)) as key:
                out.append(os.path.join(winreg.QueryValueEx(key, "MAYA_INSTALL_LOCATION")[0], "bin", "mayapy.exe"))
        except OSError:
            pass
    return [p for p in out if os.path.isfile(p)]


def mayapys():
    """[(name of the Maya, its Python, "311")], the newest first."""
    where = [os.path.join(os.environ.get("ProgramFiles", "C:/Program Files"), "Autodesk", "Maya*", "bin", "mayapy.exe")] if WINDOWS else ["/usr/autodesk/maya*/bin/mayapy", "/Applications/Autodesk/maya*/Maya.app/Contents/bin/mayapy"]
    if os.environ.get("MAYA_LOCATION"):
        where.append(os.path.join(os.environ["MAYA_LOCATION"], "bin", "mayapy" + (".exe" if WINDOWS else "")))
    where += [p for p in [sys.executable] + _registered() if os.path.basename(p).lower().startswith("mayapy")]  # Maya on another drive
    out = {}
    for path in sorted({os.path.normpath(p) for w in where for p in glob.glob(w)}, reverse=True):
        try:
            says = subprocess.run([path, "-c", "import sys; print('python%d%d' % sys.version_info[:2])"], capture_output=True, text=True, timeout=60).stdout
        except (OSError, subprocess.TimeoutExpired):
            continue
        found = re.search(r"python(\d+)", says)
        if found:
            out[path] = (os.path.basename(os.path.dirname(os.path.dirname(path))), path, found.group(1))
    return list(out.values())


class Place:
    def __init__(self):
        folders = maya_folders()
        self.home = os.path.join(folders[0], "izanagi") if folders else ""
        self.mayas = mayapys()
        full = [m for m in self.mayas if os.path.isdir(os.path.join(self.home, "python%s_footage" % m[2], "torch"))]
        me = [m for m in full if os.path.normcase(m[1]) == os.path.normcase(os.path.normpath(sys.executable))]
        self.maya = (me or full or self.mayas or [None])[0]
        self.python = self.maya[1] if self.maya else sys.executable
        self.small = os.path.join(self.home, "python" + self.maya[2]) if self.maya else ""
        self.large = self.small + "_footage"
        self.desk = os.path.join(self.home, "agent")

    def has(self, *path):
        return os.path.exists(os.path.join(self.large, *path))

    def environment(self):
        env = dict(os.environ)
        env.update(PYTHONPATH=os.pathsep.join(p for p in (self.large, self.small, os.path.join(ROOT, "scripts"), os.path.join(ROOT, "tools")) if p), PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
                   IZANAGI_MODELS=os.path.join(self.home, "models"), IZANAGI_BODIES=os.path.join(self.home, "bodies"), IZANAGI_LESSONS=os.path.join(self.home, "lessons"))
        env.setdefault("OPENBLAS_NUM_THREADS", "2")
        return env

    def link(self):
        """What the open Maya says about itself, or None."""
        told = read(os.path.join(self.desk, "maya.json"))
        return told if told and (time.time() - told["time"] < 12 or told["doing"] == "building" and time.time() - told["time"] < 1800) else None


def read(path):
    for _ in range(5):  # somebody may be writing it
        try:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            time.sleep(.1)
    return None


def write(path, data):
    with open(path + ".part", "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(path + ".part", path)


# ------------------------------------------------------------------ what is there

def graphics_card():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip().splitlines()[0]
    except (OSError, IndexError, subprocess.TimeoutExpired):
        return ""


def status(here):
    missing = []

    def line(name, there, what="", todo=""):
        print("%-4s %-24s %s" % ("ok" if there else "--", name, what))
        if not there and todo:
            missing.append(todo)
    with open(os.path.join(ROOT, "scripts", "izanagi", "__init__.py"), encoding="utf-8") as f:
        version = re.search(r'__version__ = "(.+?)"', f.read()).group(1)
    print("IZANAGI %s in %s\n" % (version, ROOT.replace("\\", "/")))
    line("Maya", here.maya, ", ".join(m[0] for m in here.mayas) or "not found", "The person needs Maya 2023 or later on this computer.")
    ready = all(here.has(p) for p in ("cv2", "torch", "onnxruntime", "numpy", "scipy"))
    one = "python tools/models.py --folder \"%s\" %%s, with the person's yes: %%s" % os.path.join(here.home, "models").replace("\\", "/")
    get = "The person opens Maya, drags install.py from the IZANAGI folder into a viewport, and presses 'Get IZANAGI ready' once. About 3 GB."
    line("Tools", ready, here.large.replace("\\", "/") if ready else "not all of them", get)
    for name, file, what in (("TAPNext++", "tapnextpp.pt", "follows points of the skin through the video. Every rig on four legs needs it"), ("Depth Anything V2", "depth_anything_v2_vits_dynamic.onnx", "says how far everything is. Every rig needs it"),
                             ("SuperAnimal", "superanimal_quadruped_hrnet_w32.pt", "finds the joints of an animal. Every rig on four legs needs it; for research only")):
        line(name, os.path.isfile(os.path.join(here.home, "models", file)), what, one % (dict(TAPNext="track", Depth="depth", SuperAnimal="animal")[re.split(r"\W", name)[0]], name) if ready else get)
    line("Graphics card", graphics_card() or here.has("onnxruntime", "capi", "DirectML.dll"), graphics_card() or ("used through DirectX" if here.has("onnxruntime", "capi", "DirectML.dll") else "none that the tools can use"), "No graphics card that the tools can use: everything works, TAPNext++ is slow.")
    link = here.link()
    line("Maya is listening", link, "Maya %s, %s, scene: %s" % (link["maya"], link["doing"], link["scene"]) if link else "needed for 'build' only, at the end", PRESS)
    if link:
        line("Advanced Skeleton", link["advanced_skeleton"], link["advanced_skeleton"] or "not found", "The person gets Advanced Skeleton from animationstudios.com.au and chooses its folder in the IZANAGI window, step 3.")
    bodies = [os.path.basename(p)[:-9] for d in (os.path.join(ROOT, "bodies"), os.path.join(here.home, "bodies")) for p in sorted(glob.glob(os.path.join(d, "*.body.npz")))]
    print("\nClean bodies on the shelf: %s" % ", ".join(b.replace("_", " ", 1) for b in bodies))
    job = last(here)
    if job and job["code"] is None:
        print("Still running: %s. Read on with 'wait'." % job["what"])
    print("\nMissing:\n- " + "\n- ".join(dict.fromkeys(missing)) if missing else "\nNothing is missing.")


# ------------------------------------------------------------------ tools that run on by themselves

def full_speed(process):
    """Windows 11 moves a process without a window to the slow cores. Not this one."""
    if not WINDOWS:
        return
    import ctypes

    class State(ctypes.Structure):
        _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]
    try:
        state = State(1, 1, 0)
        ctypes.windll.kernel32.SetProcessInformation(ctypes.c_void_p(int(process._handle)), 4, ctypes.byref(state), ctypes.sizeof(state))
    except (AttributeError, OSError):
        pass


def alive(pid):
    if WINDOWS:
        return str(pid) in subprocess.run(["tasklist", "/FI", "PID eq %d" % pid, "/NH"], capture_output=True, text=True).stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def begin(here, what, command):
    """Starts it on its own, so that it goes on when the agent's command is over."""
    if "--help" in command or "-h" in command:  # reading is always allowed, also while something runs
        return sys.exit(subprocess.run(command, env=here.environment()).returncode)
    os.makedirs(here.desk, exist_ok=True)
    file = os.path.join(here.desk, "job.json")
    old = last(here)
    if old and old.get("before"):  # it was running when Maya began to build
        old, end = old["before"], read(os.path.join(here.desk, "done.json"))
        old["code"] = end["code"] if end and end["start"] == old["start"] else None
    if old and old["code"] is None and alive(old["pid"]):
        raise SystemExit("One thing at a time. Still running: %s\nRead on with 'wait', or end it with 'stop'." % old["what"])
    log = os.path.join(here.desk, "log.txt")
    open(log, "w").close()
    job = dict(what=what, code=None, read=0, pid=0, start=time.time())
    keeper = [here.python, os.path.abspath(__file__), "_keep", os.path.join(here.desk, "done.json"), repr(job["start"]), log] + command
    more = dict(start_new_session=True)
    if WINDOWS:
        more = dict(creationflags=0x08000000 | 0x00000200 | 0x01000000)  # no window, its own group, free of the agent's shell
    quiet = dict(cwd=os.getcwd(), env=here.environment(), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
    try:
        process = subprocess.Popen(keeper, **more, **quiet)
    except OSError:  # that shell does not let anything go
        process = subprocess.Popen(keeper, creationflags=0x08000000 | 0x00000200, **quiet)
    full_speed(process)
    write(file, dict(job, pid=process.pid))
    return wait(here)


def last(here):
    """The last thing that was started; 'code' is None as long as it runs. The program that keeps it says so in a file of its own."""
    job = read(os.path.join(here.desk, "job.json"))
    if job and job["code"] is None:
        end = read(os.path.join(here.desk, "done.json"))
        if end and end["start"] == job["start"]:
            job["code"] = end["code"]
    return job


def keep(done, start, log, command):
    with open(log, "ab", buffering=0) as out:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, **(dict(creationflags=0x08000000) if WINDOWS else {}))
        full_speed(process)
        code = process.wait()
    write(done, dict(start=float(start), code=code))


def shorter(text):
    """Counters that go up line by line: only the last of them."""
    lines, out = [x.split("\r")[-1].rstrip() for x in text.replace("\r\n", "\n").split("\n")], []
    shape = lambda x: re.sub(r"\d+(\.\d+)?", "#", x)
    for x in lines:
        if out and x and re.search(r"\d+/\d+|\d+%", x) and shape(x) == shape(out[-1]):
            out[-1] = x
        elif x:
            out.append(x)
    return "\n".join(out)


def wait(here):
    file, log = os.path.join(here.desk, "job.json"), os.path.join(here.desk, "log.txt")
    job, until = last(here), time.time() + PATIENCE
    if not job:
        raise SystemExit("Nothing is running.")
    if job["code"] is not None and "told" in job:
        return print("Nothing is running. The last one is over: %s" % job["what"])
    if job["what"].startswith("build "):
        return built(here, job)
    turn = 0
    while job["code"] is None and time.time() < until:
        time.sleep(.5)
        turn, job = turn + 1, last(here)
        if job["code"] is None and turn % 10 == 0 and not alive(job["pid"]):  # somebody ended it
            time.sleep(1)
            job = last(here)
            job["code"] = 1 if job["code"] is None else job["code"]
    code = job["code"]
    with open(log, "rb") as f:
        f.seek(job["read"])
        text = f.read()
    write(file, dict(job, read=job["read"] + len(text), **(dict(told=1) if job["code"] is not None else {})))
    print(shorter(text.decode("utf-8", "replace")))
    spent = time.time() - job["start"]
    if code is None:
        print("\nSTILL RUNNING after %d:%02d. It goes on by itself. Read on with 'wait'." % divmod(spent, 60))
    else:
        print("\n%s after %d:%02d: %s" % (("DONE" if code == 0 else "FAILED",) + divmod(int(spent), 60) + (job["what"],)))
        if code in (-9, 137, 1816, -1073741801, 3221225495):  # the system ended it, there is no message
            print("The system stopped it, mostly because the memory was full. Close large programs, also other tools of yours, and give the same command again: a cut-out goes on from where it was.")
    return code or 0


def stop(here):
    file = os.path.join(here.desk, "job.json")
    job = last(here)
    if not job or job["code"] is not None:
        raise SystemExit("Nothing is running.")
    if job["what"].startswith("build "):
        raise SystemExit("Maya is building. That cannot be stopped from here; it takes a few minutes.")
    if WINDOWS:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(job["pid"])], capture_output=True)
    else:
        import signal
        os.killpg(job["pid"], signal.SIGTERM)
    write(file, dict(job, code=1))
    print("Stopped: %s" % job["what"])


# ------------------------------------------------------------------ the rig, in the open Maya

def build(here, args):
    import argparse
    ap = argparse.ArgumentParser(prog="agent.py build")
    ap.add_argument("project")
    ap.add_argument("--name", default="")
    ap.add_argument("--quads", type=int, default=0, help="faces of the clean mesh; 10000, or 30000 with a 360 video")
    ap.add_argument("--no-texture", dest="texture", action="store_false")
    ap.add_argument("--shapes", action="store_true", help="after 'roto shapes': one shape for every frame, on the rig that is open")
    a = ap.parse_args(args)
    project = os.path.abspath(a.project)
    if not here.link():
        raise SystemExit("Maya is not listening. " + PRESS)
    file = os.path.join(here.desk, "job.json")
    old = last(here)
    if old and old["code"] is None and old["what"].startswith("build "):
        raise SystemExit("Maya is still building the last one. Read on with 'wait'.")
    before = old if old and old["code"] is None and alive(old["pid"]) else None
    if before:  # it may write into this folder at any moment
        n = 1
        while os.path.exists("%s_version_%d" % (project, n)):
            n += 1
        shutil.copytree(project, "%s_version_%d" % (project, n))
        project = "%s_version_%d" % (project, n)
        print("Something else is still running, so Maya builds from a copy of what is finished: %s" % project)
    for name in ("answer.json", "ask.json"):
        if os.path.isfile(os.path.join(here.desk, name)):
            os.remove(os.path.join(here.desk, name))
    who = "%d" % (time.time() * 1000)
    write(file, dict(what="build " + project, code=None, read=0, pid=0, start=time.time(), id=who, before=before))
    write(os.path.join(here.desk, "ask.json"), dict(id=who, project=project, name=a.name or re.sub(r"_izanagi$", "", os.path.basename(os.path.dirname(project))), quads=a.quads, texture=a.texture, shapes=a.shapes))
    return wait(here)


def maya(here):
    """A Maya of its own for the agent, listening from the start. The one that the person has open stays as it is."""
    if here.link():
        return print("Maya is listening already.")
    if not here.maya:
        raise SystemExit("No Maya found on this computer.")
    folder = os.path.dirname(here.maya[1])
    program = next((p for p in (os.path.join(folder, n) for n in ("maya.exe", "maya", "../MacOS/Maya")) if os.path.isfile(p)), None)
    if not program:
        raise SystemExit("There is no Maya program next to %s. %s" % (here.maya[1], PRESS))
    more = dict(creationflags=0x00000200 | 0x00000008) if WINDOWS else dict(start_new_session=True)
    subprocess.Popen([program, "-command", 'python("import sys; sys.path.insert(0, \'%s\'); import izanagi.agent as a; a.link()")' % os.path.join(ROOT, "scripts").replace("\\", "/")], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True, **more)
    until = time.time() + PATIENCE
    while time.time() < until:
        time.sleep(2)
        if here.link():
            return print("%s is open and listens." % here.maya[0])
    print("%s is still starting. Run 'maya' again in a minute: it says when it listens. If a window of Maya asks something, the person has to answer it." % here.maya[0])


def show(here, files):
    """Opens a copy. A film that is open in a player cannot be replaced on Windows, and the next result needs its place."""
    for path in files:
        if not os.path.exists(path):
            raise SystemExit("There is no %s" % path)
        path = os.path.abspath(path)
        if os.path.isfile(path) and here.home:
            shown = os.path.join(here.desk, "shown")
            os.makedirs(shown, exist_ok=True)
            for old in glob.glob(os.path.join(shown, "*")):
                try:
                    if time.time() - os.path.getmtime(old) > 86400:
                        os.remove(old)
                except OSError:  # still open
                    pass
            print("Opened as a copy of %s" % path.replace("\\", "/"))
            path = shutil.copyfile(path, os.path.join(shown, time.strftime("%H%M%S_") + os.path.basename(path)))
        if WINDOWS:
            os.startfile(path)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("On the screen of the person: %s" % path.replace("\\", "/"))


def built(here, job):
    file, until = os.path.join(here.desk, "job.json"), time.time() + PATIENCE

    def over(code):
        """What was running before the building is the last thing again."""
        if job.get("before"):
            print("The other one goes on: %s\nRead on with 'wait'." % job["before"]["what"])
        write(file, job.get("before") or dict(job, code=code, told=1))
    while time.time() < until:
        answer = read(os.path.join(here.desk, "answer.json"))
        if answer and answer.get("id") == job["id"]:
            over(0 if answer["ok"] else 1)
            print("\n".join(answer.get("log", ())))
            if not answer["ok"]:
                print("\nFAILED in Maya: %s" % answer["error"])
                return 1
            print()
            for c in answer["checks"]:
                print("%s  %s: skin %.2f cm from the solver's result on average, %.2f at worst" % ("PASS" if c["passed"] else "FAIL", c["controls"], c["mean_cm"], c["worst_cm"]))
            if "first" in answer:
                print("Frame 0 of the video is frame %d in Maya. In the pictures and on the controls, left is blue and right is red." % answer["first"])
            print("\nDONE after %d s\nScene: %s\nLOOK at: %s" % (answer["seconds"], answer["scene"], "\n         ".join(answer["pictures"])))
            return 0
        if not here.link():
            over(1)
            print("Maya does not answer any more. Is it still open? " + PRESS)
            return 1
        time.sleep(1)
    print("STILL RUNNING: Maya builds, %d s so far. Read on with 'wait'." % (time.time() - job["start"]))
    return 0


# ------------------------------------------------------------------

def main(args):
    if args and args[0] == "_keep":
        return keep(args[1], args[2], args[3], args[4:])
    if args and args[0] in ("-h", "--help", "help"):
        return print(__doc__)
    for out in (sys.stdout, sys.stderr):  # a folder can have any alphabet in its name
        if hasattr(out, "reconfigure"):
            out.reconfigure(encoding="utf-8", errors="replace")
    here = Place()
    if not args or args[0] == "status":
        return status(here)
    word, rest = args[0], args[1:]
    if word in ("wait", "stop", "build", "maya", "show"):
        return dict(wait=lambda: wait(here), stop=lambda: stop(here), build=lambda: build(here, rest), maya=lambda: maya(here), show=lambda: show(here, rest))[word]()
    if not here.home or not os.path.isdir(here.large):
        raise SystemExit("IZANAGI has no tools on this computer yet. Run this program without anything behind it: it says what to do.")
    if word == "look":
        word, rest = "footage", ["look"] + rest
    if word == "solver":
        command = [here.python, "-u", "-m", "izanagi.solver"] + rest
    elif word == "run":
        command = [here.python, "-u"] + rest
    else:
        tool = os.path.join(ROOT, "tools", os.path.basename(word)[:-3] if word.endswith(".py") else word) + ".py"
        if not os.path.isfile(tool):
            raise SystemExit("There is no tool called %s. They are in %s, and AGENTS.md says what they do." % (word, os.path.join(ROOT, "tools")))
        command = [here.python, "-u", tool] + rest
    return begin(here, " ".join([word] + rest), command)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) or 0)
