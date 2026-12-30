"""Pins: press on the rig, drag that spot to where it is in the footage, let go. tools/track.py follows a pin through
the video, tools/pins.py finds the motion that goes through all of them."""
import json
import os

import maya.api.OpenMaya as om
import maya.api.OpenMayaUI as omui
import maya.cmds as cmds
import maya.mel as mel

from . import build
from .bundle import Reader

TOOL, GROUP = "izanagiPinTool", "izanagi_pins"
GOLD, DIM, WHITE = (1., .68, .1), (.62, .46, .16), (.95, .95, .95)
NEAR = 14  # screen pixels: closer than this to a pin takes that pin


def marked_frames():
    """The frames that are marked on Maya's time slider (Shift + drag), or None."""
    slider = mel.eval("$izanagi_tmp = $gPlayBackSlider")
    if not cmds.timeControl(slider, query=True, rangeVisible=True):
        return None
    a, b = cmds.timeControl(slider, query=True, rangeArray=True)
    return a, b - 1


class Board:
    """The pins of one rig: their file, their marks in the view and the tool that sets them."""

    def __init__(self, built, changed=None):
        self.built, self.changed, self.held, self.tasks, self.see = built, changed or (lambda: None), None, [], True
        self.file = os.path.join(built.project, "pins.json")
        if not all(os.path.isfile(os.path.join(built.project, f)) for f in ("camera.json", "match.npz", "solved.pkl")):
            raise RuntimeError("Pins need a rig that is locked to its footage: see 'From your footage' at the top.")
        self.camera = built.camera if getattr(built, "camera", None) and cmds.objExists(built.camera) else next(iter(cmds.ls("izanagi_shotCam*", type="transform", long=True)), None)
        if not self.camera:
            raise RuntimeError("The shot camera is gone from this scene: build the rig again.")
        info = Reader(built.project, "camera")
        self.W, self.H, self.f = info["width"], info["height"], float(info["focal"])
        self.data = dict(pins=[], auto=[], stands=[], still=[], level_head=False, whole=False)
        if os.path.isfile(self.file):
            with open(self.file, encoding="utf-8") as f:
                self.data.update(json.load(f))
        self._same_mesh()
        rig = Reader(built.project, "rig")
        self.kind = rig["type"]
        self.feet = [rig["joints"][l["joints"][-1]]["name"] for l in rig["limbs"] if l["type"] != "arm"]

    def _rest(self):
        """The points of the mesh in its neutral pose."""
        shapes = cmds.listRelatives(self.built.mesh, shapes=True, fullPath=True)
        first = next((s for s in shapes if cmds.getAttr(s + ".intermediateObject")), shapes[0])
        return om.MFnMesh(build._dag(first)).getPoints(om.MSpace.kObject)

    def _same_mesh(self):
        """A rig that was built again has a new mesh: each pin moves to the vertex at the same place of the body."""
        mesh = cmds.ls(self.built.mesh, uuid=True)[0]
        if self.data.get("mesh") not in (None, mesh):
            points = self._rest()
            for p in self.data["pins"]:
                at = om.MPoint(*p["rest"])
                p["vertex"] = min(range(len(points)), key=lambda v: points[v].distanceTo(at))
        self.data["mesh"] = mesh

    # ---------------------------------------------------------- frames and pixels

    def frame(self):
        t = round((cmds.currentTime(query=True) - self.built.start) / self.built.step)
        return int(min(max(t, 0), self.built.frames - 1))

    def time(self, frame):
        return self.built.start + frame * self.built.step

    def _matrix(self):
        return om.MMatrix(cmds.xform(self.camera, query=True, worldSpace=True, matrix=True))

    def pixel(self, point):
        """Where a point of the scene is in the footage."""
        p = om.MPoint(point) * self._matrix().inverse()
        return [self.W / 2. - self.f * p.x / p.z, self.H / 2. + self.f * p.y / p.z], -p.z

    def place(self, pixel, depth):
        """The point of the scene behind a pixel of the footage."""
        return om.MPoint((pixel[0] - self.W / 2.) * depth / self.f, (self.H / 2. - pixel[1]) * depth / self.f, -depth) * self._matrix()

    def _mesh(self):
        return om.MFnMesh(build._dag(self.built.mesh).extendToShape())

    def spot(self, pin):
        return self._mesh().getPoint(pin["vertex"], om.MSpace.kWorld)

    # ---------------------------------------------------------- the tool

    def look(self):
        """Through the camera of the shot, with the footage behind the rig, and through it if `see` is on."""
        panel = cmds.getPanel(withFocus=True)
        if cmds.getPanel(typeOf=panel) != "modelPanel":
            panel = next(iter(p for p in cmds.getPanel(type="modelPanel") if p in cmds.getPanel(visiblePanels=True)), None)
        if not panel:
            raise RuntimeError("Open a viewport first.")
        cmds.lookThru(panel, self.camera)
        cmds.modelEditor(cmds.modelPanel(panel, query=True, modelEditor=True), edit=True, imagePlane=True, nurbsCurves=True, polymeshes=True, xray=self.see)
        cmds.setFocus(panel)
        return panel

    def _view(self):
        view = omui.M3dView.active3dView()
        if view.getCamera().fullPathName().rsplit("|", 1)[0] != cmds.ls(self.camera, long=True)[0]:
            raise RuntimeError("Look through the shot camera first.")
        return view

    def tool(self):
        self.look()
        if cmds.draggerContext(TOOL, exists=True):
            cmds.deleteUI(TOOL)
        at = lambda which: cmds.draggerContext(TOOL, query=True, **{which: True})[:2]
        cmds.draggerContext(TOOL, space="screen", cursor="crossHair", undoMode="step", projection="viewPlane",
                            pressCommand=lambda: self._try(self.grab, *at("anchorPoint")), dragCommand=lambda: self._try(self.pull, *at("dragPoint")),
                            releaseCommand=lambda: self._try(self.drop, *at("dragPoint")), helpString="Press on the rig, drag to where that spot is in the footage, let go.")
        cmds.setToolTo(TOOL)
        self.draw()

    def _try(self, method, *at):
        try:
            method(*at)
        except RuntimeError as error:
            self.held = None
            cmds.warning("IZANAGI: %s" % error)

    def _ray(self, view, x, y):
        eye, way = om.MPoint(), om.MVector()
        view.viewToWorld(int(x), int(y), eye, way)
        return eye, way

    def _cursor(self, view, x, y):
        eye, way = self._ray(view, x, y)
        return self.pixel(eye + way * (10. / max(way.length(), 1e-9)))[0]

    def grab(self, x, y):
        """The pin under the cursor, or a new one on the skin."""
        view, t = self._view(), self.frame()
        self.held = None
        close = lambda p: (lambda q: ((q[0] - x) ** 2 + (q[1] - y) ** 2) ** .5)(view.worldToView(p))
        best = NEAR
        for pin in self.data["pins"]:
            spot = self.spot(pin)
            goal = self.goal(pin, t)
            if goal and close(self.place(goal, self.pixel(spot)[1])) < best:
                best, self.held = close(self.place(goal, self.pixel(spot)[1])), dict(pin=pin, off=(0., 0.))
            elif close(spot) < best:
                a, b = self.pixel(spot)[0], self._cursor(view, x, y)
                best, self.held = close(spot), dict(pin=pin, off=(a[0] - b[0], a[1] - b[1]))
        if self.held:
            return self.held["pin"]
        eye, way = self._ray(view, x, y)
        mesh = self._mesh()
        hit = mesh.closestIntersection(om.MFloatPoint(eye), om.MFloatVector(way.normal()), om.MSpace.kWorld, 1e6, False)
        if hit and hit[2] >= 0:
            at = om.MPoint(hit[0])
            vertex = min(mesh.getPolygonVertices(hit[2]), key=lambda v: mesh.getPoint(v, om.MSpace.kWorld).distanceTo(at))
        else:  # just beside it: the edge of the animal is often what one wants to pull
            vertex, at = self._edge(mesh, self._cursor(view, x, y), NEAR * self.W / float(view.portWidth())), None
        spot = mesh.getPoint(vertex, om.MSpace.kWorld)
        at = at or spot
        number = 1 + max([int(p["name"][3:]) for p in self.data["pins"] if p["name"][3:].isdigit()] or [0])
        a, b = self.pixel(spot)[0], self.pixel(at)[0]
        pin = dict(name="pin%d" % number, label=self._part(vertex), vertex=int(vertex), frame=t, world=[spot.x, spot.y, spot.z],
                   rest=list(self._rest()[vertex])[:3], goals={}, tracked={})
        self.held = dict(pin=pin, off=(a[0] - b[0], a[1] - b[1]), new=True)
        return pin

    def _edge(self, mesh, pixel, near):
        """The vertex closest to a pixel of the footage, at most `near` pixels away."""
        back, best = self._matrix().inverse(), (near, None)
        for v, p in enumerate(mesh.getPoints(om.MSpace.kWorld)):
            q = p * back
            if q.z < 0:
                d = ((self.W / 2. - self.f * q.x / q.z - pixel[0]) ** 2 + (self.H / 2. + self.f * q.y / q.z - pixel[1]) ** 2) ** .5
                if d < best[0]:
                    best = d, v
        if best[1] is None:
            raise RuntimeError("Press on the rig itself.")
        return best[1]

    def _part(self, vertex):
        cluster = next(iter(c for c in cmds.listHistory(self.built.mesh, pruneDagObjects=True) or [] if cmds.nodeType(c) == "skinCluster"), None)
        if not cluster:
            return "skin"
        node = "%s.vtx[%d]" % (self.built.mesh, vertex)
        names, values = cmds.skinPercent(cluster, node, query=True, transform=None), cmds.skinPercent(cluster, node, query=True, value=True)
        return max(zip(values, names))[1].split("|")[-1]

    def pull(self, x, y):
        if self.held:
            q = self._cursor(self._view(), x, y)
            self.held["to"] = [q[0] + self.held["off"][0], q[1] + self.held["off"][1]]
            self.draw(live=self.held)
            cmds.refresh(currentView=True)

    def drop(self, x, y):
        if not self.held:
            return None
        self.pull(x, y)
        held, self.held = self.held, None
        pin, t = held["pin"], str(self.frame())
        if held.get("new"):
            self.data["pins"].append(pin)
        pin["goals"][t] = [round(v, 2) for v in held["to"]]
        pin["tracked"] = {k: v for k, v in pin.get("tracked", {}).items() if k != t}
        self.save()
        return pin

    def drag(self, x0, y0, x1, y1):
        """Press, drag and let go, in pixels of the view."""
        self.grab(x0, y0)
        return self.drop(x1, y1)

    # ---------------------------------------------------------- what is set

    def goal(self, pin, frame):
        return pin["goals"].get(str(frame)) or pin.get("tracked", {}).get(str(frame))

    def save(self):
        with open(self.file, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=1)
        self.draw()
        self.changed()

    def load(self):
        with open(self.file, encoding="utf-8") as f:
            self.data.update(json.load(f))
        self.draw()
        self.changed()

    def rows(self):
        """[(what to show, frame to go to, kind, item)]"""
        out, at = [], lambda t: "%g" % self.time(t)
        for p in self.data["pins"]:
            frames = sorted(int(k) for k in p["goals"])
            more = len(p.get("tracked", {}))
            out.append(("%s  on %s   frame %s%s" % (p["name"], p["label"], ", ".join(at(k) for k in frames[:6]) + ("..." if len(frames) > 6 else ""),
                                                    "   + %d followed" % more if more else ""), frames[0] if frames else p["frame"], "pins", p))
        for p in self.data["auto"]:
            frames = sorted(int(k) for k in p["tracked"])
            out.append(("by itself: %s   on %d frames" % (p["name"][5:].replace("_", " "), len(frames)), frames[0], "auto", p))
        for s in self.data["stands"]:
            out.append(("%s stands still   %s to %s" % (s["foot"], at(s["from"]), at(s["to"])), s["from"], "stands", s))
        for s in self.data["still"]:
            out.append(("nothing moves   %s to %s" % (at(s[0]), at(s[1])), s[0], "still", s))
        return out

    def remove(self, kind, item):
        self.data[kind] = [q for q in self.data[kind] if q is not item]
        self.save()

    def range(self):
        found = marked_frames()
        if not found:
            raise RuntimeError("Mark the frames on the time slider first: hold Shift and drag over them.")
        a, b = [int(round((t - self.built.start) / self.built.step)) for t in found]
        a, b = max(0, a), min(self.built.frames - 1, b)
        if b <= a:
            raise RuntimeError("Mark more than one frame, inside the shot.")
        return a, b

    def stand(self, foot, a, b):
        if foot not in self.feet:
            raise RuntimeError("This animal has no feet.")
        self.data["stands"] = [s for s in self.data["stands"] if s["foot"] != foot or s["to"] < a or s["from"] > b] + [{"foot": foot, "from": a, "to": b}]
        self.save()

    def still(self, a, b):
        self.data["still"].append([a, b])
        self.save()

    # ---------------------------------------------------------- marks in the view

    def _curve(self, name, points, color, width):
        node = "%s|%s" % (GROUP, name)
        if not cmds.objExists(node):
            made = cmds.curve(degree=1, point=points)
            node = cmds.parent(made, GROUP)[0]
            node = "%s|%s" % (GROUP, cmds.rename(node, name))
        shape = cmds.listRelatives(node, shapes=True, fullPath=True)[0]
        for a, v in (("overrideEnabled", 1), ("overrideRGBColors", 1), ("alwaysDrawOnTop", 1), ("lineWidth", width)):
            cmds.setAttr("%s.%s" % (shape, a), v)
        cmds.setAttr(shape + ".overrideColorRGB", *color, type="double3")
        cmds.setAttr(node + ".visibility", True)
        return node

    def draw(self, live=None):
        """A gold ring where the spot has to be, a small white one where it is, and the way between them."""
        chosen = cmds.ls(selection=True, long=True)
        if not cmds.objExists(GROUP):
            cmds.createNode("transform", name=GROUP, skipSelect=True)
        import math
        ring = lambda r, n=20: [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), 0) for k in range(n + 1)]
        t, m, used = self.frame(), self._matrix(), set()
        pins = self.data["pins"] + ([live["pin"]] if live and live.get("new") else [])
        for p in pins:
            spot = self.spot(p)
            goal = live["to"] if live and live["pin"] is p else self.goal(p, t)
            depth = self.pixel(spot)[1]
            by_hand = live and live["pin"] is p or str(t) in p["goals"]
            for name, at, points, r, color in (("spot_" + p["name"], spot, ring(1.), 3.2, WHITE), ("goal_" + p["name"], goal and self.place(goal, depth), ring(1.), 7. if by_hand else 5., GOLD if by_hand else DIM)):
                if at is None or not goal and name.startswith("goal"):
                    continue
                node, s = self._curve(name, points, color, 4 if by_hand else 3), r * depth / self.f * self.W / 1280.
                cmds.xform(node, worldSpace=True, matrix=[m[k] * (s if k < 12 and k % 4 < 3 else 1.) if k < 12 else (at.x, at.y, at.z, 1.)[k - 12] for k in range(16)])
                used.add(name)
            if goal:
                node, end = self._curve("line_" + p["name"], [(0, 0, 0), (0, 1, 0)], GOLD if by_hand else DIM, 3), self.place(goal, depth)
                for k, q in enumerate((spot, end)):
                    cmds.xform("%s.cv[%d]" % (node, k), worldSpace=True, translation=(q.x, q.y, q.z))
                used.add("line_" + p["name"])
        for node in cmds.listRelatives(GROUP, children=True, type="transform", fullPath=True) or []:
            name = node.split("|")[-1]
            if name not in used:
                if any(name.endswith("_" + p["name"]) for p in pins):
                    cmds.setAttr(node + ".visibility", False)
                else:
                    cmds.delete(node)
        cmds.select(chosen) if chosen else cmds.select(clear=True)

    def watch(self, parent=None):
        """Keeps the marks on their place when the time changes."""
        self.close(False)
        more = dict(parent=parent) if parent else {}

        def again(*_):
            if cmds.objExists(self.built.mesh) and cmds.objExists(GROUP):
                self.draw()

        def playing(*_):
            if cmds.objExists(GROUP):
                cmds.setAttr(GROUP + ".visibility", not cmds.play(query=True, state=True))
        self.tasks = [cmds.scriptJob(event=["timeChanged", again], **more), cmds.scriptJob(conditionChange=["playingBack", playing], **more)]

    def close(self, marks=True):
        for k in self.tasks:
            if cmds.scriptJob(exists=k):
                cmds.scriptJob(kill=k, force=True)
        self.tasks = []
        if marks and cmds.objExists(GROUP):
            cmds.delete(GROUP)
