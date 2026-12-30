"""Builds the character in Maya from an IZANAGI project: mesh, guides, rig, animation, check."""
import json
import math
import os
from contextlib import contextmanager

import maya.api.OpenMaya as om
import maya.api.OpenMayaAnim as oma
import maya.cmds as cmds

from .bundle import Reader

GUIDE = "guide_"
YELLOW, BLUE, RED, WHITE = 17, 6, 13, 16
COLOR = {"L": BLUE, "R": RED}


# ------------------------------------------------------------------ helpers

@contextmanager
def _scene():
    """Centimetres, autokey off, no viewport refresh; all restored after. Undo is off, since
    meshes, weights and keys are made through the API: a build is removed by deleting it."""
    unit = cmds.currentUnit(query=True, linear=True)
    angle = cmds.currentUnit(query=True, angle=True)
    auto = cmds.autoKeyframe(query=True, state=True)
    undo = cmds.undoInfo(query=True, state=True)
    cmds.undoInfo(stateWithoutFlush=False)
    cmds.currentUnit(linear="cm", angle="deg")
    cmds.autoKeyframe(state=False)
    cmds.refresh(suspend=True)
    try:
        yield
    finally:
        cmds.refresh(suspend=False)
        cmds.autoKeyframe(state=auto)
        cmds.currentUnit(linear=unit, angle=angle)
        cmds.undoInfo(stateWithoutFlush=undo)


def _dag(node):
    return om.MSelectionList().add(node).getDagPath(0)


def _group(name, parent=None):
    node = cmds.createNode("transform", name=name, parent=parent) if parent else cmds.createNode("transform", name=name)
    return cmds.ls(node, long=True)[0]


def _parent(node, parent):
    """Parents a node, keeping its local transform; returns its full path."""
    leaf = cmds.parent(node, parent, relative=True)[0].split("|")[-1]
    return parent + "|" + leaf


def _place(node, translate=None, rotate=None):
    if translate is not None:
        cmds.setAttr(node + ".translate", *translate, type="double3")
    if rotate is not None:
        cmds.setAttr(node + ".rotate", *rotate, type="double3")


def _lock(node, attributes):
    for a in attributes:
        cmds.setAttr("%s.%s" % (node, a), lock=True, keyable=False, channelBox=False)


def _side(name):
    return name[0] if name[:2] in ("L_", "R_") else "M"


def _free_name(name):
    """A top-level name not used in the scene yet."""
    if not cmds.objExists(name):
        return name
    i = 1
    while cmds.objExists("%s%d" % (name, i)):
        i += 1
    return "%s%d" % (name, i)


# ------------------------------------------------------------------ mesh

def create_mesh(project, parent, name="geo"):
    info = Reader(project, "mesh")
    xyz, faces = info.array("points"), info.array("faces")
    points = om.MPointArray([om.MPoint(xyz[i], xyz[i + 1], xyz[i + 2]) for i in range(0, len(xyz), 3)])
    counts = om.MIntArray([3] * (len(faces) // 3))
    fn = om.MFnMesh()
    transform = fn.create(points, counts, om.MIntArray(faces.tolist()))
    if info["uvs"]:
        uv, ids = info.array("uv"), info.array("uv_faces")
        fn.setUVs(om.MFloatArray(uv[0::2].tolist()), om.MFloatArray([1. - v for v in uv[1::2]]))
        fn.assignUVs(counts, om.MIntArray(ids.tolist()))
    node = om.MFnDagNode(transform).fullPathName()
    node = _parent(node, parent)
    node = parent + "|" + cmds.rename(node, name).split("|")[-1]
    cmds.polySoftEdge(node, angle=80, constructionHistory=False)
    _shade(node, project, info.get("texture"))
    return node


def _shade(node, project, texture):
    shader = cmds.shadingNode("standardSurface", asShader=True, name="izanagi_mat#")
    group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=shader + "SG")
    cmds.connectAttr(shader + ".outColor", group + ".surfaceShader")
    cmds.setAttr(shader + ".specularRoughness", .6)
    if texture:
        image = cmds.shadingNode("file", asTexture=True, isColorManaged=True, name="izanagi_color#")
        coords = cmds.shadingNode("place2dTexture", asUtility=True)
        cmds.connectAttr(coords + ".outUV", image + ".uvCoord")
        cmds.connectAttr(coords + ".outUvFilterSize", image + ".uvFilterSize")
        cmds.setAttr(image + ".fileTextureName", os.path.join(project, texture).replace("\\", "/"), type="string")
        cmds.connectAttr(image + ".outColor", shader + ".baseColor")
    else:
        cmds.setAttr(shader + ".baseColor", .55, .62, .66, type="double3")
    cmds.sets(node, edit=True, forceElement=group)


# ------------------------------------------------------------------ guides

def create_guides(project):
    """The detected skeleton as editable joints over the see-through mesh."""
    delete_guides()
    with open(os.path.join(project, "skeleton.json"), encoding="utf-8") as f:
        skeleton = json.load(f)
    size = Reader(project, "mesh")["size"]
    with _scene():
        top = _group("izanagi_guides")
        cmds.addAttr(top, longName="project", dataType="string")
        cmds.setAttr(top + ".project", project, type="string")
        mesh = create_mesh(project, top, "guide_mesh")
        shape = cmds.listRelatives(mesh, shapes=True, fullPath=True)[0]
        cmds.setAttr(shape + ".overrideEnabled", True)
        cmds.setAttr(shape + ".overrideDisplayType", 2)
        cmds.displaySurface(mesh, xRay=True)
        if cmds.upAxis(query=True, axis=True) == "z":
            cmds.setAttr(top + ".rotateX", 90)
        space = om.MMatrix(cmds.xform(top, query=True, worldSpace=True, matrix=True))
        nodes = {}
        for joint in _parents_first(skeleton["joints"]):
            node = cmds.createNode("joint", name=GUIDE + joint["name"], parent=nodes.get(joint["parent"], top))
            node = nodes[joint["name"]] = cmds.ls(node, long=True)[0]
            p = om.MPoint(*joint["position"]) * space
            cmds.xform(node, worldSpace=True, translation=(p.x, p.y, p.z))
            cmds.setAttr(node + ".segmentScaleCompensate", False)
            cmds.setAttr(node + ".radius", size * .006)
            cmds.setAttr(node + ".overrideEnabled", True)
            cmds.setAttr(node + ".overrideColor", COLOR.get(_side(joint["name"]), YELLOW))
        cmds.select(clear=True)
    return top


def _parents_first(joints):
    done, out = {None}, []
    while len(out) < len(joints):
        ready = [j for j in joints if j["parent"] in done and j["name"] not in done]
        if not ready:
            raise RuntimeError("skeleton.json has a joint without a valid parent.")
        out += ready
        done.update(j["name"] for j in ready)
    return out


def delete_guides():
    if cmds.objExists("|izanagi_guides"):
        cmds.delete("|izanagi_guides")
        cmds.manipMoveContext("Move", edit=True, preserveChildPosition=False)


def move_guides():
    """The move tool, for one guide at a time: the ones below it stay where they are."""
    cmds.setToolTo("moveSuperContext")
    cmds.manipMoveContext("Move", edit=True, preserveChildPosition=True)


def read_guides(project):
    """Writes the guides, moved, added, renamed or deleted, back to skeleton.json."""
    path = os.path.join(project, "skeleton.json")
    if not cmds.objExists("|izanagi_guides"):
        return
    joints = []
    unit = cmds.currentUnit(query=True, linear=True)
    cmds.currentUnit(linear="cm")
    try:
        clean = lambda node: (lambda n: n[len(GUIDE):] if n.startswith(GUIDE) else n)(node.split("|")[-1].split(":")[-1])
        space = om.MMatrix(cmds.xform("|izanagi_guides", query=True, worldSpace=True, matrix=True)).inverse()
        for node in cmds.listRelatives("|izanagi_guides", allDescendents=True, type="joint", fullPath=True) or []:
            above = [p for p in node.split("|")[2:-1]]
            p = om.MPoint(*cmds.xform(node, query=True, worldSpace=True, translation=True)) * space
            joints.append(dict(name=clean(node), parent=clean(above[-1]) if above else None, position=[p.x, p.y, p.z]))
    finally:
        cmds.currentUnit(linear=unit)
    names = [j["name"] for j in joints]
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise RuntimeError("Guides need distinct names: %s" % ", ".join(twice))
    if sum(j["parent"] is None for j in joints) != 1:
        raise RuntimeError("The guides must form a single hierarchy with one root.")
    with open(path, encoding="utf-8") as f:
        skeleton = json.load(f)
    skeleton["joints"] = _parents_first(joints)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(skeleton, f, indent=1)


# ------------------------------------------------------------------ controls

def _curve(points, name):
    return cmds.curve(degree=1, point=points, name=name)


def _shape(kind, name, r):
    if kind == "ring":  # around the bone (x axis)
        n = 24
        return _curve([(0, r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)) for i in range(n + 1)], name)
    if kind == "main":
        n = 40
        return _curve([(r * math.cos(2 * math.pi * i / n) * (1.12 if i % 10 == 0 else 1), 0,
                        r * math.sin(2 * math.pi * i / n) * (1.12 if i % 10 == 0 else 1)) for i in range(n + 1)], name)
    if kind == "square":
        return _curve([(r, 0, r), (r, 0, -r), (-r, 0, -r), (-r, 0, r), (r, 0, r)], name)
    if kind == "diamond":
        return _curve([(0, r, 0), (r, 0, 0), (0, -r, 0), (-r, 0, 0), (0, r, 0), (0, 0, r), (0, -r, 0), (0, 0, -r), (0, r, 0)], name)
    if kind == "arrow":
        return _curve([(0, 0, 0), (0, r, 0), (.35 * r, 1.35 * r, 0), (0, 1.7 * r, 0), (-.35 * r, 1.35 * r, 0), (0, r, 0)], name)
    c = [(r, r, r), (r, r, -r), (-r, r, -r), (-r, r, r), (r, r, r), (r, -r, r), (r, -r, -r), (r, r, -r), (r, -r, -r),
         (-r, -r, -r), (-r, r, -r), (-r, -r, -r), (-r, -r, r), (-r, r, r), (-r, -r, r), (r, -r, r)]
    return _curve(c, name)


def _control(kind, name, radius, parent, translate=(0, 0, 0), rotate=(0, 0, 0), color=YELLOW, locked=()):
    """An offset group holding the rest position, and a zeroed control in it."""
    offset = _group(name + "_offset", parent)
    _place(offset, translate, rotate)
    node = _parent(_shape(kind, name + "_ctrl", radius), offset)
    for shape in cmds.listRelatives(node, shapes=True, fullPath=True):
        cmds.setAttr(shape + ".overrideEnabled", True)
        cmds.setAttr(shape + ".overrideColor", color)
    _lock(node, list(locked) + ["visibility"])
    return offset, node


T, S = ("tx", "ty", "tz"), ("sx", "sy", "sz")
R = ("rx", "ry", "rz")


# ------------------------------------------------------------------ rig


def even(step):
    """Frames of the scene for one frame of the video. AI videos run at 24.1 frames a second and television at 23.976: in a scene with 24, every frame of the video still gets a whole frame."""
    for whole in (1., 2., .5):
        if abs(step / whole - 1) < .02:
            return whole
    return step


class Built:
    """Handles on a finished rig."""

    def __init__(self, top, mesh, controls, switches, project, start, step):
        self.top, self.mesh, self.controls, self.switches = top, mesh, controls, switches
        self.project, self.start, self.step = project, start, step


def build_rig(project, name="izanagi", start=None, animate=True):
    before = set(cmds.ls(assemblies=True, long=True))
    try:
        return _build_rig(project, name, start, animate)
    except Exception:  # nothing half-built stays in the scene
        left = [n for n in cmds.ls(assemblies=True, long=True) if n not in before]
        if left:
            cmds.delete(left)
        raise


def _build_rig(project, name, start, animate):
    data = Reader(project, "rig")
    joints, size = data["joints"], data["size"]
    with _scene():
        top = _group(_free_name(name + "_rig"))
        cmds.addAttr(top, longName="project", dataType="string")
        cmds.setAttr(top + ".project", project, type="string")
        geo = _group("geo_grp", top)
        cmds.setAttr(geo + ".inheritsTransform", False)
        mesh = create_mesh(project, geo, name + "_geo")
        _, main = _control("main", "main", .32 * size, top, color=WHITE)
        _uniform_scale(main)
        skeleton, control_grp, ik_grp = (_group(n, main) for n in ("skeleton_grp", "control_grp", "ik_grp"))

        nodes = _joints(joints, skeleton)
        _skin(mesh, data, nodes, name)  # bound at rest, before anything can move
        if cmds.upAxis(query=True, axis=True) == "z":  # the bound mesh follows the joints
            cmds.setAttr(top + ".rotateX", 90)
        controls, targets = _fk(joints, data["limbs"], nodes, control_grp, size)
        switches = {}
        for limb in data["limbs"]:
            _limb(limb, joints, nodes, targets, controls, switches, control_grp, ik_grp, size)
        for j, target in targets.items():
            if not isinstance(target, tuple):
                cmds.parentConstraint(target, nodes[j], maintainOffset=False)
        for node in nodes:
            cmds.setAttr(node + ".overrideEnabled", True)
            cmds.setAttr(node + ".overrideDisplayType", 2)
        cmds.addAttr(main, longName="showSkeleton", attributeType="bool", defaultValue=False, keyable=True)
        cmds.connectAttr(main + ".showSkeleton", skeleton + ".visibility")

        source_fps, scene_fps = data["fps"], om.MTime(1., om.MTime.kSeconds).asUnits(om.MTime.uiUnit())
        step = even(scene_fps / source_fps)
        start = cmds.playbackOptions(query=True, minTime=True) if start is None else start
        if animate:
            _animate(data, controls, start, step)
            end = start + (data["frames"] - 1) * step
            cmds.playbackOptions(minTime=start, animationStartTime=start, maxTime=end, animationEndTime=end)
            cmds.currentTime(start)
        for attribute, value in (("startFrame", start), ("frameStep", step)):
            cmds.addAttr(top, longName=attribute, attributeType="double", defaultValue=value)
        delete_guides()
        _control_set(top, controls, switches)
        cmds.select(clear=True)
    return Built(top, mesh, controls, switches, project, start, step)


def _uniform_scale(main):
    cmds.addAttr(main, longName="globalScale", attributeType="double", defaultValue=1, minValue=.001, keyable=True)
    for a in S:
        cmds.connectAttr(main + ".globalScale", "%s.%s" % (main, a))
        cmds.setAttr("%s.%s" % (main, a), keyable=False, channelBox=False)


def _joint(name, parent, joint, radius):
    node = cmds.ls(cmds.createNode("joint", name=name, parent=parent), long=True)[0]
    cmds.setAttr(node + ".translate", *joint["translate"], type="double3")
    cmds.setAttr(node + ".jointOrient", *joint["orient"], type="double3")
    cmds.setAttr(node + ".segmentScaleCompensate", False)
    cmds.setAttr(node + ".radius", radius)
    return node


def _joints(joints, parent):
    nodes = []
    for j in joints:
        nodes.append(_joint(j["name"] + "_jnt", nodes[j["parent"]] if j["parent"] >= 0 else parent, j, max(.1, .3 * j["radius"])))
    return nodes


def _skin(mesh, data, nodes, name):
    joints, k = data["joints"], data["influences"]
    bound = [i for i, j in enumerate(joints) if j["deform"]]
    cluster = cmds.skinCluster([nodes[i] for i in bound], mesh, toSelectedBones=True, bindMethod=0, skinMethod=0,
                               normalizeWeights=1, maximumInfluences=k, obeyMaxInfluences=False, name=name + "_skinCluster")[0]
    fn = oma.MFnSkinCluster(om.MSelectionList().add(cluster).getDependNode(0))
    order = {path.fullPathName(): i for i, path in enumerate(fn.influenceObjects())}
    column = {i: order[nodes[i]] for i in bound}
    ids, values, n = data.array("weight_joints"), data.array("weights"), len(bound)
    count = len(ids) // k
    full = om.MDoubleArray([0.] * (count * n))
    for v in range(count):
        for i in range(v * k, v * k + k):
            if values[i] > 0:
                full[v * n + column[ids[i]]] += values[i]
    path = _dag(mesh).extendToShape()
    component = om.MFnSingleIndexedComponent()
    vertices = component.create(om.MFn.kMeshVertComponent)
    component.setCompleteData(count)
    fn.setWeights(path, vertices, om.MIntArray(list(range(n))), full, False)
    return cluster


def _fk(joints, limbs, nodes, parent, size):
    """Cog and one FK control per joint. Returns the controls and what drives every joint."""
    controls, targets, holder, spaces = {}, {}, {}, {}
    in_limb = {j: k for k, limb in enumerate(limbs) for j in limb["joints"]}
    _, cog = _control("square", "cog", max(1.9 * joints[0]["radius"], .12 * size), parent, joints[0]["position"], locked=S)
    controls["cog"] = cog
    for i, j in enumerate(joints):
        if not j["deform"]:
            continue
        p = j["parent"]
        if p < 0:
            above, place, turn = cog, (0, 0, 0), j["world_orient"]
        else:
            place, turn = j["translate"], j["orient"]
            above = holder[p]
            if p in in_limb and in_limb.get(i) != in_limb[p]:
                # Below a limb: follow the final joint, in FK as in IK.
                if p not in spaces:
                    spaces[p] = _group(joints[p]["name"] + "_space", parent)
                    cmds.parentConstraint(nodes[p], spaces[p], maintainOffset=False)
                above = spaces[p]
        _, node = _control("ring", j["name"], 1.25 * max(j["radius"], .008 * size), above, place, turn,
                           COLOR.get(_side(j["name"]), YELLOW), T + S)
        controls["fk:" + j["name"]] = holder[i] = targets[i] = node
    return controls, targets


def _limb(limb, joints, nodes, targets, controls, switches, control_grp, ik_grp, size):
    """IK chain, its controls, and the FK/IK switch of one limb."""
    name, ids, color = limb["name"], limb["joints"], COLOR.get(limb["side"], YELLOW)
    a, b, c, end = ids[0], ids[1], ids[2], ids[-1]
    radius = lambda i: min(max(joints[i]["radius"], .01 * size), .032 * size)
    root = joints[a]["parent"]
    # The chain, hanging from the final parent joint.
    space = _group(name + "_ik_space", ik_grp)
    if root >= 0:
        cmds.parentConstraint(nodes[root], space, maintainOffset=False)
    chain, above = {}, space
    for i in ids:
        chain[i] = above = _joint(joints[i]["name"] + "_ik", above, joints[i], .5)
    cmds.setAttr(space + ".visibility", False)
    # Controls. The end control is aligned to the world.
    _, hand = _control("cube", name + "_ik", 1.2 * radius(end), ik_grp, joints[end]["position"], (0, 0, 0), color, S)
    controls["ik:" + name] = hand
    carrier = hand
    if end != c:
        _, carrier = _control("arrow", name + "_heel", 2.2 * radius(end), hand, (0, 0, 0), (0, 0, 0), color, T + S)
        controls["heel:" + name] = carrier
    _, pole = _control("diamond", name + "_pole", .025 * size, ik_grp, limb["pole"], (0, 0, 0), color, R + S)
    controls["pole:" + name] = pole
    # A bent preferred pose keeps the solver in the right plane, even for a straight limb.
    cmds.setAttr(chain[b] + ".preferredAngle", 0, 0, 25, type="double3")
    handle, _ = cmds.ikHandle(startJoint=chain[a], endEffector=chain[c], solver="ikRPsolver", name=name + "_ikHandle")
    # Maya returns short names here, ambiguous when the scene holds another rig: full paths.
    handle = carrier + "|" + cmds.parent("|" + handle.split("|")[-1], carrier)[0].split("|")[-1]
    cmds.setAttr(handle + ".visibility", False)
    cmds.poleVectorConstraint(pole, handle)
    for i, holder in {c: carrier, end: hand}.items():
        aim = _group(joints[i]["name"] + "_ik_orient", holder)
        _place(aim, None, joints[i]["world_orient"])
        cmds.orientConstraint(aim, chain[i], maintainOffset=False)
    # Switch: 0 FK, 1 IK.
    tip = _group(name + "_switch_space", control_grp)
    cmds.parentConstraint(nodes[end], tip, maintainOffset=False)
    _, switch = _control("diamond", name + "_switch", .012 * size, tip, (0, 0, 2.6 * radius(end)), (0, 0, 0), WHITE, T + R + S)
    leg = limb["type"] != "arm"
    cmds.addAttr(switch, longName="fkIk", attributeType="double", minValue=0, maxValue=1, defaultValue=1 if leg else 0, keyable=True)
    switches[name] = switch
    reverse = cmds.createNode("reverse", name=name + "_reverse")
    cmds.connectAttr(switch + ".fkIk", reverse + ".inputX")
    for i in ids:
        fk = targets[i]
        targets[i] = (fk, chain[i])
        constraint = cmds.parentConstraint(fk, chain[i], nodes[i], maintainOffset=False)[0]
        constraint = nodes[i] + "|" + constraint.split("|")[-1]
        cmds.setAttr(constraint + ".interpType", 2)  # shortest
        aliases = cmds.parentConstraint(constraint, query=True, weightAliasList=True)
        cmds.connectAttr(reverse + ".outputX", "%s.%s" % (constraint, aliases[0]))
        cmds.connectAttr(switch + ".fkIk", "%s.%s" % (constraint, aliases[1]))
    offset = lambda node: cmds.listRelatives(node, parent=True, fullPath=True)[0]
    cmds.connectAttr(reverse + ".outputX", offset(targets[a][0]) + ".visibility")
    cmds.connectAttr(switch + ".fkIk", offset(hand) + ".visibility")
    cmds.connectAttr(switch + ".fkIk", offset(pole) + ".visibility")


def _animate(data, controls, start, step):
    times = [start + i * step for i in range(data["frames"])]
    for name in data["curves"]:
        if name not in controls:
            continue
        for part, attribute in (("t", "translate"), ("r", "rotate")):
            key = "curve:%s:%s" % (name, part)
            if key not in data["arrays"]:
                continue
            values = data.array(key)
            for axis in range(3):
                line = values[axis::3]
                if max(abs(v) for v in line) < 1e-5:
                    continue
                for time, value in zip(times, line):
                    cmds.setKeyframe(controls[name], attribute=attribute + "XYZ"[axis], time=time, value=value,
                                     inTangentType="auto", outTangentType="auto")


def _control_set(top, controls, switches):
    members = list(controls.values()) + list(switches.values()) + [cmds.ls("|".join(top.split("|") + ["main_offset", "main_ctrl"]), long=True)[0]]
    cmds.sets(members, name=top.split("|")[-1] + "_controls")


# ------------------------------------------------------------------ footage

def create_camera(project, start, step, images=None):
    """The camera that shot the footage, moving as it did, with the footage behind the rig.
    images: first file of the sequence, numbered from 1, such as plate.0001.jpg."""
    data = Reader(project, "camera")
    m, n = data.array("matrix"), data["frames"]
    camera, shape = cmds.camera(name="izanagi_shotCam")
    camera = cmds.ls(camera, long=True)[0]
    shape = cmds.listRelatives(camera, shapes=True, fullPath=True)[0]
    width = 36. / 25.4
    cmds.setAttr(shape + ".horizontalFilmAperture", width)
    cmds.setAttr(shape + ".verticalFilmAperture", width * data["height"] / data["width"])
    cmds.setAttr(shape + ".filmFit", 1)
    cmds.setAttr(shape + ".focalLength", data["focal"] / data["width"] * 36.)
    cmds.setAttr(shape + ".nearClipPlane", 1)
    cmds.setAttr(shape + ".farClipPlane", 100000)
    last = None
    for f in range(n):
        t = om.MTransformationMatrix(om.MMatrix([m[16 * f + 4 * r:16 * f + 4 * r + 4] for r in range(4)]))
        p, e = t.translation(om.MSpace.kWorld), t.rotation()
        e = e.closestSolution(last) if last else e
        last = e
        for axis in range(3):
            cmds.setKeyframe(camera, attribute="translate" + "XYZ"[axis], time=start + f * step, value=p[axis])
            cmds.setKeyframe(camera, attribute="rotate" + "XYZ"[axis], time=start + f * step, value=om.MAngle(e[axis]).asDegrees())
    if images and os.path.isfile(images):
        plane = cmds.ls(cmds.imagePlane(camera=shape, fileName=images)[1], long=True)[0]
        ramp = cmds.createNode("animCurveTU", name="izanagi_plate_frame")
        for f in range(n):
            cmds.setKeyframe(ramp, time=start + f * step, value=f + 1)
        cmds.setAttr(plane + ".useFrameExtension", True)
        if cmds.listConnections(plane + ".frameExtension", source=True, destination=False):
            old = cmds.listConnections(plane + ".frameExtension", source=True, destination=False, plugs=True)[0]
            cmds.disconnectAttr(old, plane + ".frameExtension")
        cmds.connectAttr(ramp + ".output", plane + ".frameExtension", force=True)
        cmds.setAttr(plane + ".depth", 5000)
        cmds.setAttr(plane + ".displayOnlyIfCurrent", True)
    for a in T + R:
        cmds.setAttr("%s.%s" % (camera, a), lock=True)
    return camera


# ------------------------------------------------------------------ check

def check_rig(built, tolerance=.002):
    """Plays the rig and compares it with the solver's result, in FK and in IK.

    Returns a list of (label, worst distance in cm, passed). The tolerance is a fraction of
    the character's size."""
    data = Reader(built.project, "rig")
    ids, expected, frames = data.array("check_vertices"), data.array("check_points"), data["check_frames"]
    size, results = data["size"], []
    now = cmds.currentTime(query=True)
    unit = cmds.currentUnit(query=True, linear=True)
    cmds.currentUnit(linear="cm")
    before = {s: cmds.getAttr(s + ".fkIk") for s in built.switches.values()}
    frame_of = om.MMatrix(cmds.xform(built.top, query=True, worldSpace=True, matrix=True))
    try:
        for label, value in (("FK", 0), ("IK", 1)):
            if value and not built.switches:
                continue
            for switch in before:
                cmds.setAttr(switch + ".fkIk", value)
            worst = 0.
            for f, frame in enumerate(frames):
                cmds.currentTime(built.start + frame * built.step)
                points = om.MFnMesh(_dag(built.mesh).extendToShape()).getPoints(om.MSpace.kWorld)
                for i, v in enumerate(ids):
                    k = 3 * (f * len(ids) + i)
                    goal = om.MPoint(expected[k], expected[k + 1], expected[k + 2]) * frame_of
                    worst = max(worst, points[v].distanceTo(goal))
            results.append((label, worst, worst < tolerance * size))
    finally:
        for switch, value in before.items():
            cmds.setAttr(switch + ".fkIk", value)
        cmds.currentTime(now)
        cmds.currentUnit(linear=unit)
    return results
