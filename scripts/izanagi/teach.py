"""What a finished rig teaches IZANAGI. This side reads the rig in Maya; solver/lessons.py learns from it.

gather(): a rig that IZANAGI built, after the person moved its joints, painted its weights, pinned or keyed its motion.
feed(): any other skinned mesh, made by hand or by another tool."""
import os

import maya.api.OpenMaya as om
import maya.api.OpenMayaAnim as oma
import maya.cmds as cmds

from . import build, jobs
from .bundle import Reader, Writer


def folder():
    return os.path.join(os.path.dirname(jobs.libraries()), "lessons")


def count():
    """How many rigs it has learned from."""
    try:
        return sum(f.endswith(".npz") for f in os.listdir(folder()))
    except OSError:
        return 0


def _cluster(mesh):
    found = [n for n in cmds.listHistory(mesh, pruneDagObjects=True) or [] if cmds.nodeType(n) == "skinCluster"]
    if not found:
        raise RuntimeError("This mesh has no skinCluster.")
    return found[0]


def _bound(cluster):
    """{joint: where it stood when the skin was bound}, whatever the rig does now."""
    fn = oma.MFnSkinCluster(om.MSelectionList().add(cluster).getDependNode(0))
    plug, out = fn.findPlug("bindPreMatrix", False), {}
    for path in fn.influenceObjects():
        data = plug.elementByLogicalIndex(int(fn.indexForInfluenceObject(path))).asMObject()
        m = om.MFnMatrixData(data).matrix().inverse() if not data.isNull() else path.inclusiveMatrix()
        out[path.fullPathName()] = (m[12], m[13], m[14])
    return fn, out


def _painted(fn, mesh, vertices):
    """Every weight of a mesh: point after point, for all of its joints."""
    component = om.MFnSingleIndexedComponent()
    every = component.create(om.MFn.kMeshVertComponent)
    component.setCompleteData(vertices)
    return list(fn.getWeights(build._dag(mesh).extendToShape(), every)[0])


def _places(nodes, bound):
    full = [cmds.ls(n, long=True)[0] if n and cmds.objExists(n) else None for n in nodes]
    return full, [float(v) for n in full for v in bound.get(n, (float("nan"),) * 3)]


def remember(project, nodes, cluster):
    """Where the joints of a new rig are bound, before anybody moves them."""
    out = Writer(project, "fresh")
    out.add("bound", _places(nodes, _bound(cluster)[1])[1], "d")
    out.save()


LEARNS = ("biped", "quadruped", "bird", "dinosaur", "spider")  # whose motion says something about the next one


def remember_motion(built):
    """How a new rig plays, before anybody keys it: the controls never give back the solver's motion to the last degree."""
    data = Reader(built.project, "standing")
    if data["type"] in LEARNS:
        out = Writer(built.project, "plays")
        out.add("motion", _played(built, _cluster(built.mesh), built.joints), "d")
        out.save()


def _played(built, cluster, nodes):
    """What every joint does now, frame after frame, from where it was bound: 16 numbers each, as in standing.json."""
    fn = oma.MFnSkinCluster(om.MSelectionList().add(cluster).getDependNode(0))
    plug, paths = fn.findPlug("bindPreMatrix", False), {}
    for path in fn.influenceObjects():
        data = plug.elementByLogicalIndex(int(fn.indexForInfluenceObject(path))).asMObject()
        if not data.isNull():
            paths[path.fullPathName()] = path, om.MFnMatrixData(data).matrix()
    full = [cmds.ls(n, long=True)[0] if n and cmds.objExists(n) else None for n in nodes]
    now, out, nothing = cmds.currentTime(query=True), [], [float("nan")] * 16
    cmds.refresh(suspend=True)
    try:
        for f in range(built.frames):
            cmds.currentTime(built.start + f * built.step)
            place = om.MMatrix(cmds.getAttr("Main.worldMatrix[0]")).inverse() if cmds.objExists("Main") else om.MMatrix()  # where the whole rig was put does not count
            for n in full:
                if n in paths:
                    path, bound = paths[n]
                    out += list(bound * path.inclusiveMatrix() * place)
                else:
                    out += nothing
    finally:
        cmds.refresh(suspend=False)
        cmds.currentTime(now)
    return out


def gather(built, log=print):
    """Writes taught.json into the project: where the joints are bound now, the weights as they are painted now, and the
    motion as it plays now."""
    data = Reader(built.project, "standing")
    joints, nodes = data["joints"], built.joints
    cluster = _cluster(built.mesh)
    fn, bound = _bound(cluster)
    paths = [p.fullPathName() for p in fn.influenceObjects()]
    full, place = _places(nodes, bound)
    column = []
    for i in range(len(joints)):
        k = i
        while k >= 0 and not (full[k] in bound and joints[k]["deform"]):
            k = joints[k]["parent"]
        column.append(paths.index(full[k]) if k >= 0 else -1)
    out = Writer(built.project, "taught")
    out.add("bound", place, "d")
    out.add("column", column, "i")
    if data["type"] in LEARNS and os.path.isfile(os.path.join(built.project, "plays.json")):
        log("Reading the motion")
        out.add("motion", _played(built, cluster, nodes), "d")
    vertices = om.MFnMesh(build._dag(built.mesh).extendToShape()).numVertices
    if built.weights and len(built.weights[1]) == vertices * built.weights[0]:
        out.add("right", _painted(fn, built.mesh, vertices), "f")
        out.add("weight_joints", [int(v) for v in built.weights[1]], "i")
        out.add("weights", [float(v) for v in built.weights[2]], "f")
        out.data["influences"] = built.weights[0]
    else:
        log("The mesh has other points than the one IZANAGI made: it learns from the joints only")
    out.save()
    return built.project


def _skinned(chosen):
    """The skinned meshes among these objects and below them."""
    shapes = []
    for n in chosen:
        for x in (cmds.ls(n, long=True, type="mesh") or []) + (cmds.listRelatives(n, allDescendents=True, fullPath=True, type="mesh") or []):
            if x not in shapes and not cmds.getAttr(x + ".intermediateObject") and any(
                    cmds.nodeType(h) == "skinCluster" for h in cmds.listHistory(x, pruneDagObjects=True) or []):
                shapes.append(x)
    return shapes


def feed(chosen, log=print):
    """Writes the skinned meshes below the chosen objects in their bind pose, with their joints, into a folder of its own.
    Returns the folder."""
    shapes = _skinned(chosen)
    if not shapes:
        raise RuntimeError("Select the skinned mesh of a finished rig.")
    turn = om.MMatrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1))) if cmds.upAxis(query=True, axis=True) == "z" else om.MMatrix()
    points, faces, bound, blocks, weights = [], [], {}, [], []
    for x in shapes:
        fn, own = _bound(_cluster(x))
        for n, p in own.items():
            bound.setdefault(n, p)
        source = fn.getInputGeometry()
        shape = om.MFnMesh(source[0] if len(source) and source[0].hasFn(om.MFn.kMesh) else build._dag(x))
        geometry = fn.findPlug("geomMatrix", False).asMObject()
        world = build._dag(x).inclusiveMatrix() if geometry.isNull() else om.MFnMatrixData(geometry).matrix()
        first = len(points) // 3
        for p in shape.getPoints(om.MSpace.kObject):
            p = p * world * turn
            points += (p.x, p.y, p.z)
        faces += [int(v) + first for v in shape.getTriangles()[1]]
        blocks.append(dict(first=first, points=len(points) // 3 - first, at=len(weights), joints=list(own)))
        weights += _painted(fn, x, len(points) // 3 - first)
    if len(bound) < 6:
        raise RuntimeError("This mesh has too few joints to learn from.")
    names, places = list(bound), []

    def above(n):
        parts = n.split("|")
        return next((names.index(q) for q in ("|".join(parts[:k]) for k in range(len(parts) - 1, 1, -1)) if q in bound), None)
    for n in names:
        p = om.MPoint(*bound[n]) * turn
        places += (p.x, p.y, p.z)
    title = "".join(c if c.isalnum() else "_" for c in chosen[0].split("|")[-1].split(":")[-1])
    project = os.path.join(os.path.dirname(folder()), "fed", title)
    out = Writer(project, "fed")
    out.add("points", points, "d")
    out.add("faces", faces, "i")
    out.add("positions", places, "d")
    out.add("weights", weights, "f")
    for b in blocks:
        b["joints"] = [names.index(n) for n in b["joints"]]
    out.data = dict(names=[n.split("|")[-1] for n in names], parents=[above(n) for n in names], title=title, blocks=blocks)
    out.save()
    log("%s: %d meshes, %d joints, %d points" % (title, len(shapes), len(names), len(points) // 3))
    return project


def learn_command(project, name):
    return jobs.solver_command("learn", "--project", project, "--name", name)


def feed_command(project, kind="auto"):
    return jobs.solver_command("feed", "--project", project, "--type", kind)


def lessons_command(forget=None):
    return jobs.solver_command("lessons", *(["--forget", forget] if forget else []))
