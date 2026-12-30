"""Works with the AI agent of the person at this computer: writes its mission, and builds in Maya what it asks for.
The agent leaves a small file (tools/agent.py does that), Maya builds that rig, takes pictures of it and answers. Nothing else
can be asked for: no code comes in from outside. It ends with Maya."""
import json
import math
import os
import re
import subprocess
import time
import traceback

import maya.api.OpenMaya as om
import maya.cmds as cmds

from . import __version__, advanced_skeleton, jobs, roto, texture

try:
    from PySide6 import QtCore, QtGui, QtWidgets
except ImportError:  # Maya 2024 and older
    from PySide2 import QtCore, QtGui, QtWidgets

MISSION = """You are my rigging partner. Turn my video into a rigged, animated character in Maya with IZANAGI. You do the work, I only want to answer simple questions.

My video: {video}
IZANAGI: {root}
The helper that runs all its tools: {command}

1. Read AGENTS.md in the IZANAGI folder, from the first line to the last, before you start anything.
2. Run the helper. It says what is installed and what is missing.
3. Look at my video, cut my animal out of it, and check that cut. Then write me ONE message: what you see, which route you take, everything that you need from me, and roughly how long it will take, all at once. Is my clip longer than 6 seconds? Then offer me to start with its best 3 to 6 seconds: that is a lot faster. After that, work alone.
4. After every step, open the picture that the step made, at full size, and judge it yourself. A step is done when the picture is right, not when the program has ended. Is it wrong? Say what is wrong, correct it with the tools, look again.
5. Show me the mesh, large, and ask me: "Is the mesh good? If not, tell me where: face, ears, body, legs, feet or tail." Say first what you see yourself. I answer in my own words, you find out how to repair it.
6. Make the rig. Then run the doctor on it, and repair what it finds, worst first, one after the other: legs that cross or go through each other, feet that slide, sink or stand on their tip, bent wrists, the head and the chest in the wrong place or turned the wrong way, torn skin. Look at every fault in its picture before you touch it. Look at its film first from the front, from above and from the side that my video hides: one camera cannot see how far away a leg is, so repair what is wrong there before you polish what the camera sees. Run the doctor again after every repair. Do not stop at the first rig, but stop for me after three rounds, or after an hour, whichever comes first, even if small faults are left.
7. Show me the film with my video next to the rig, and ask me: "Does it move like your video? If not, tell me where, and when." Say with it what is still wrong, on which frames, and how long another round takes. I decide whether you go on or stop.
8. Open Maya yourself and build it there as soon as I have seen the film, also when you go on repairing after that: then I have a rig in my hands already, and you build it again at the end. Compare its pictures with my video, from the front, the side and above.
9. At the end tell me where the scene is, what I should check with my own eyes and how, and which frames still need my hand. Be honest about it.

When it is my turn, tell me exactly what to do, step by step: which file, which button, and what I will see then. Never ask me about a technique. Never ask twice.
Do not upload my video, and do not pay for anything, without asking me first. Do not touch a scene that I have open in Maya."""

REPAIR = """The moving mesh in this folder is damaged. Rebuild it for me, with IZANAGI.

The folder: {folder}
IZANAGI: {root}
Its tools run with this command: {command}

1. Read {root}/AGENTS.md, above all the part "Rebuild a mesh".
2. Run mesh look. Look at is_the_mesh_good.jpg, at mesh_moves.jpg and at the sharpest frames of the video. Tell me what is good and stays, what is torn, and what should be there.
3. Model what is missing, keep the rest, and look at it from the front, both sides and above after every change, until it is right.
4. Give it the motion of the old one with mesh use, so that repaired.npz lies in this folder. Look at five frames of it.
5. Show me the new mesh, large, and ask me: "Is it good now? If not, tell me where." Say first what you think of it yourself. Repeat this until I say yes."""

_link = None


def folder():
    return os.path.join(os.path.dirname(jobs.libraries()), "agent")


def command():
    return '"%s" "%s"' % (jobs.python().replace("\\", "/"), os.path.join(os.path.dirname(jobs.SCRIPTS), "tools", "agent.py").replace("\\", "/"))


def mission(video=""):
    return MISSION.format(video=video.replace("\\", "/") or "(ask me which one)", root=os.path.dirname(jobs.SCRIPTS).replace("\\", "/"), command=command())


def repair(where):
    return REPAIR.format(folder=where.replace("\\", "/"), root=os.path.dirname(jobs.SCRIPTS).replace("\\", "/"), command=command())


def _write(name, data):
    path = os.path.join(folder(), name)
    with open(path + ".part", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    os.replace(path + ".part", path)


class Link(QtCore.QObject):
    """Looks every two seconds whether the agent has asked for a rig."""

    def __init__(self):
        app = QtWidgets.QApplication.instance()
        for old in app.findChildren(QtCore.QObject, "izanagi_agent"):  # from before an update: only one may listen
            old.setParent(None)
            old.deleteLater()
        QtCore.QObject.__init__(self, app)
        self.setObjectName("izanagi_agent")
        os.makedirs(folder(), exist_ok=True)
        self.busy = False
        for name in ("ask.json", "answer.json"):
            if os.path.isfile(os.path.join(folder(), name)):
                os.remove(os.path.join(folder(), name))
        self.clock = QtCore.QTimer(self)
        self.clock.setInterval(2000)
        self.clock.timeout.connect(self.look)
        self.clock.start()
        self.look()

    def here(self, doing="waiting"):
        _write("maya.json", dict(time=time.time(), doing=doing, maya=cmds.about(version=True), izanagi=__version__,
                                 advanced_skeleton=(advanced_skeleton.find() or "").replace("\\", "/"), scene=cmds.file(query=True, sceneName=True) or "untitled"))

    def look(self):
        if self.busy:
            return
        ask = os.path.join(folder(), "ask.json")
        try:
            self.here()
            if not os.path.isfile(ask):
                return
            with open(ask, encoding="utf-8") as f:
                asked = json.load(f)
            os.remove(ask)
        except (OSError, ValueError):
            return
        self.busy, said, start = True, [], time.time()
        try:
            self.here("building")
            answer = dict(ok=True, **build(asked, said.append))
        except Exception as error:
            traceback.print_exc()
            answer = dict(ok=False, error=str(error).strip() or type(error).__name__)
        finally:
            self.busy = False
        _write("answer.json", dict(answer, id=asked.get("id"), log=[str(x) for x in said], seconds=round(time.time() - start)))
        self.here()


def link():
    global _link
    if _link is None:
        _link = Link()
    return _link


# ------------------------------------------------------------------ what it may ask for

def _free():
    """The scene of a person is never closed: there is nothing in this one, or it is saved. A rig that the agent asked for and
    somebody changed since goes to a file of its own."""
    if not cmds.file(query=True, modified=True):
        return
    scene = cmds.file(query=True, sceneName=True)
    if re.search(r"_rig(_v\d+)?\.mb$", scene) and cmds.fileInfo("izanagi_agent", query=True):
        n = 1
        while os.path.isfile("%s_changed_%d.mb" % (scene[:-3], n)):
            n += 1
        cmds.file(rename="%s_changed_%d.mb" % (scene[:-3], n))
        cmds.file(save=True, type="mayaBinary")
    elif scene or cmds.ls(type=("mesh", "nurbsSurface", "nurbsCurve", "joint")):
        raise RuntimeError("The person has a scene open in Maya that is not saved. Ask them to save it, then ask again.")


def _paint(built, project, name, log):
    """The colours of the video on the skin. The skin of every frame is written down for it, and for tools/roto.py."""
    texture.export(built)
    run = subprocess.run(jobs.footage_command("texture.py", "--project", project), env=jobs.footage_environment(), stdin=subprocess.DEVNULL,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=0x08000000 if os.name == "nt" else 0)
    image = os.path.join(project, "texture.png")
    if run.returncode == 0 and os.path.isfile(image):
        texture.show(built.mesh, image) if texture.shown(built.mesh) else texture.apply(built.mesh, image, name)
    else:
        log("No texture: %s" % run.stdout.decode("utf-8", "replace").strip()[-300:])


def shapes(asked, log):
    """What tools/roto.py found for every frame, on the rig that is open, and its skin painted again."""
    built, project = advanced_skeleton.adopt(), os.path.abspath(str(asked.get("project", "")))
    if not built or os.path.normcase(os.path.abspath(built.project)) != os.path.normcase(project):
        raise RuntimeError("The rig of %s is not open in Maya. Build it first, then the shapes." % project)
    if cmds.file(query=True, modified=True) and not cmds.fileInfo("izanagi_agent", query=True):
        raise RuntimeError("The person has changes in this scene that are not saved. Ask them to save it, then ask again.")
    roto.apply(built, log)
    name = os.path.basename(cmds.file(query=True, sceneName=True)).split("_rig")[0] or "izanagi"
    if asked.get("texture", True) and jobs.paint_ready() and cmds.polyEvaluate(built.mesh, uvcoord=True):
        _paint(built, project, name, log)
    pictures = photograph(built, project)
    cmds.currentTime(built.start)
    return dict(scene=_keep(project, name + "_matched"), pictures=pictures, checks=[], first=int(built.start))


def _keep(project, name):
    """Saved next to the project, under a name that nothing has yet."""
    scene, n = os.path.join(os.path.dirname(project), name + "_rig.mb").replace("\\", "/"), 1
    while os.path.exists(scene):  # somebody may work in that one already
        n += 1
        scene = os.path.join(os.path.dirname(project), "%s_rig_v%d.mb" % (name, n)).replace("\\", "/")
    cmds.fileInfo("izanagi_agent", "1")
    cmds.file(rename=scene)
    cmds.file(save=True, type="mayaBinary")
    cmds.evalDeferred(lambda: cmds.file(modified=False), lowestPriority=True)  # what Maya still does by itself is no change
    if not os.path.isfile(scene):
        raise RuntimeError("Maya could not save the scene: %s" % scene)
    return scene


def build(asked, log):
    if asked.get("shapes"):
        return shapes(asked, log)
    project = os.path.abspath(str(asked.get("project", "")))
    if not os.path.isfile(os.path.join(project, "standing.json")):
        raise RuntimeError("There is no rig to build in %s: standing.json is missing. Finish the steps before this one." % project)
    if not advanced_skeleton.find():
        raise RuntimeError("Advanced Skeleton is not installed, or IZANAGI does not know where: ask the person to choose its folder in the IZANAGI window, step 3.")
    _free()
    name = "".join(c if c.isalnum() else "_" for c in str(asked.get("name") or "izanagi")) or "izanagi"
    name = "_" + name if name[0].isdigit() else name
    quads = int(asked.get("quads") or (30000 if os.path.isfile(os.path.join(project, "turntable.json")) else 10000))
    cmds.file(new=True, force=True)
    built = advanced_skeleton.build_rig(project, name, log=log, quads=max(0, quads))
    checks = [dict(controls=label, passed=bool(passed), mean_cm=round(mean, 3), worst_cm=round(worst, 2)) for label, worst, mean, passed in advanced_skeleton.check_rig(built)]
    if asked.get("texture", True) and os.path.isfile(os.path.join(project, "cut.npz")) and jobs.paint_ready() and cmds.polyEvaluate(built.mesh, uvcoord=True):
        _paint(built, project, name, log)
    pictures = photograph(built, project)
    cmds.currentTime(built.start)
    return dict(scene=_keep(project, name), pictures=pictures, checks=checks, first=int(built.start))


def _facing(built):
    """Which way it looks on the ground at this moment, in degrees around the up axis: from its left and right joints."""
    names = [j["name"] for j in advanced_skeleton.Reader(built.project, "standing")["joints"]]
    for word in ("L_hip", "L_front_shoulder", "L_shoulder"):
        pair = [built.joints[names.index(n)] if n in names else None for n in (word, "R" + word[1:])]
        if all(pair):
            a, b = (cmds.xform(p, query=True, worldSpace=True, translation=True) for p in pair)
            if math.hypot(a[0] - b[0], a[2] - b[2]) > 1e-3:
                return math.degrees(math.atan2(-(a[2] - b[2]), a[0] - b[0]))
    return 0.


def _box(mesh):
    """Where its points are now: Maya's own box still holds the frames before."""
    shape = cmds.listRelatives(mesh, shapes=True, noIntermediate=True, fullPath=True)[0]
    points = om.MFnMesh(om.MSelectionList().add(shape).getDagPath(0)).getPoints(om.MSpace.kWorld)
    all_ = [[p[i] for p in points] for i in range(3)]
    return [min(x) for x in all_] + [max(x) for x in all_]


def photograph(built, project, rows=8, size=(640, 400)):
    """What the agent looks at: the video, the rig on it, and the rig from its front, its side and the top. Eight moments, and the clean mesh."""
    panels = [p for p in cmds.getPanel(visiblePanels=True) or [] if cmds.getPanel(typeOf=p) == "modelPanel"]
    if not panels:
        return []
    panel, out = panels[0], []
    editor = cmds.modelPanel(panel, query=True, modelEditor=True)
    was, kept = cmds.modelPanel(panel, query=True, camera=True), {}
    for flag in ("polymeshes", "nurbsCurves", "joints", "handles", "ikHandles", "locators", "grid", "imagePlane", "deformers", "wireframeOnShaded", "displayTextures", "headsUpDisplay"):
        kept[flag] = cmds.modelEditor(editor, query=True, **{flag: True})
    look = cmds.camera(orthographic=True, name="izanagi_look#")[0]
    tmp = os.path.join(folder(), "shot.jpg")

    def take(camera, frame, wire=False, curves=False, mesh=True, size=size):
        cmds.lookThru(camera, panel)
        cmds.modelEditor(editor, edit=True, nurbsCurves=curves, wireframeOnShaded=wire, polymeshes=mesh)
        cmds.refresh(force=True)
        cmds.playblast(frame=frame, format="image", compression="jpg", quality=92, completeFilename=tmp, forceOverwrite=True, offScreen=True, viewer=False,
                       percent=100, widthHeight=size, showOrnaments=False)
        return QtGui.QImage(tmp)

    def around(yaw, pitch):
        cmds.refresh(force=True)
        box = _box(built.mesh)
        middle, r = [(box[i] + box[i + 3]) / 2 for i in range(3)], math.dist(box[:3], box[3:]) / 2
        y, p = math.radians(yaw), math.radians(pitch)
        way = (math.sin(y) * math.cos(p), math.sin(p), math.cos(y) * math.cos(p))
        cmds.xform(look, worldSpace=True, translation=[m + 20 * r * w for m, w in zip(middle, way)], rotation=(-pitch, yaw, 0))
        cmds.setAttr(look + ".orthographicWidth", 1.9 * r * size[0] / size[1])
        cmds.setAttr(look + ".farClipPlane", 50 * r)
        return look
    try:
        cmds.modelEditor(editor, edit=True, allObjects=False)
        cmds.modelEditor(editor, edit=True, polymeshes=True, imagePlane=True, displayAppearance="smoothShaded", displayTextures=True, grid=False, headsUpDisplay=False)
        cmds.select(clear=True)
        count = min(rows, built.frames)
        times = [built.start + built.step * round(k * (built.frames - 1) / max(count - 1, 1)) for k in range(count)]
        views = [("the video", True), ("the rig on it", None)] if getattr(built, "camera", None) else []
        views += [("from its front", (0, 5)), ("from its left side", (90, 5)), ("from the top", (0, 89.9))]
        sheet = QtGui.QImage(size[0] * len(views), size[1] * len(times), QtGui.QImage.Format_RGB32)
        painter = QtGui.QPainter(sheet)
        painter.setFont(QtGui.QFont("Arial", 13, QtGui.QFont.Bold))
        for r, t in enumerate(times):
            cmds.currentTime(t)
            face = _facing(built)
            for c, (words, view) in enumerate(views):
                painter.drawImage(size[0] * c, size[1] * r, take(built.camera, t, mesh=view is None) if view in (None, True) else take(around(face + view[0], view[1]), t))
                painter.setPen(QtGui.QColor(255, 220, 90))
                painter.drawText(size[0] * c + 12, size[1] * r + 26, "frame %g, %s" % (t, words))
        painter.end()
        out.append(os.path.join(project, "in_maya.jpg").replace("\\", "/"))
        sheet.save(out[-1], "JPG", 90)
        cmds.currentTime(built.start - max(built.preroll, 1) + 1)
        large = (1200, 750)
        wire = QtGui.QImage(large[0] * 2, large[1] * 2, QtGui.QImage.Format_RGB32)
        painter, face = QtGui.QPainter(wire), _facing(built)
        for i, (yaw, pitch, lines, curves) in enumerate(((35, 12, True, False), (90, 5, True, False), (35, 12, False, True), (-35, 12, False, False))):
            painter.drawImage(large[0] * (i % 2), large[1] * (i // 2), take(around(face + yaw, pitch), cmds.currentTime(query=True), lines, curves, size=large))
        painter.end()
        out.append(os.path.join(project, "in_maya_mesh.jpg").replace("\\", "/"))
        wire.save(out[-1], "JPG", 90)
    finally:
        cmds.modelEditor(editor, edit=True, **kept)
        cmds.lookThru(was, panel)
        cmds.delete(look)
        if os.path.isfile(tmp):
            os.remove(tmp)
    return out
