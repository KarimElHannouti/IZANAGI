"""What tools/roto.py found, on the rig: one shape for every frame, under the skin, so that it goes along when somebody animates on top.
Main gets one switch: rotoShapes, 1 on the picture, 0 the rig alone."""
import array
import json
import os

import maya.api.OpenMaya as om
import maya.api.OpenMayaAnim as oma
import maya.cmds as cmds

NODE, SWITCH = "izanagi_roto", "rotoShapes"


def off(built=None):
    """The rig without the shapes."""
    old = [n for n in cmds.ls(type="blendShape") or [] if n.startswith(NODE)]
    if old:
        cmds.delete(old)
    return bool(old)


def apply(built, log=print):
    path = os.path.join(built.project, "roto_shapes.json")
    if not os.path.isfile(path):
        raise RuntimeError("There are no shapes in %s yet: python tools/roto.py shapes" % built.project)
    with open(path, encoding="utf-8") as f:
        info = json.load(f)
    count, frames = cmds.polyEvaluate(built.mesh, vertex=True), info["frames"]
    if count != info["vertices"]:
        raise RuntimeError("The shapes were made for a mesh with %d points and this one has %d: build and export again." % (info["vertices"], count))
    move = array.array("f")
    with open(path[:-4] + "bin", "rb") as f:
        move.fromfile(f, 3 * count * frames)
    off()
    now = cmds.currentTime(query=True)
    # not cmds.blendShape: that one opens a window with a question ("Use Post-Deformation order instead?") and Maya waits for a click
    node = cmds.deformer(built.mesh, type="blendShape", name=NODE, frontOfChain=True)[0]
    cmds.setAttr(node + ".envelope", 0)
    unit = om.MTime.uiUnit()
    for k in range(frames):
        at, ids, points = 3 * count * k, [], []
        for v in range(count):
            x, y, z = move[at + 3 * v:at + 3 * v + 3]
            if x * x + y * y + z * z > 1e-4:
                ids.append(v)
                points.append(om.MPoint(x, y, z))
        cmds.setAttr("%s.weight[%d]" % (node, k), 0)
        if ids:  # written straight into the node, without a copy of the skin for every frame
            item = om.MSelectionList().add("%s.inputTarget[0].inputTargetGroup[%d].inputTargetItem[6000].inputPointsTarget" % (node, k)).getPlug(0)
            which = om.MFnSingleIndexedComponent()
            part = which.create(om.MFn.kMeshVertComponent)
            which.addElements(ids)
            parts = om.MFnComponentListData()
            listed = parts.create()
            parts.add(part)
            item.setMObject(om.MFnPointArrayData().create(om.MPointArray(points)))
            om.MSelectionList().add("%s.inputTarget[0].inputTargetGroup[%d].inputTargetItem[6000].inputComponentsTarget" % (node, k)).getPlug(0).setMObject(listed)
        t = built.start + k * built.step
        cmds.aliasAttr("frame_%d" % round(t), "%s.weight[%d]" % (node, k))
        curve, times, values = oma.MFnAnimCurve(), om.MTimeArray(), []
        curve.create(om.MSelectionList().add("%s.weight[%d]" % (node, k)).getPlug(0), oma.MFnAnimCurve.kAnimCurveTU)
        # every shape is one frame of the shot and melts into the next one
        for x, v in [(t - (getattr(built, "preroll", 20) or 1) * built.step if k == 0 else t - built.step, 0.), (t, 1.)] + ([(t + built.step, 0.)] if k < frames - 1 else []):
            times.append(om.MTime(x, unit))
            values.append(v)
        curve.addKeys(times, values, oma.MFnAnimCurve.kTangentLinear, oma.MFnAnimCurve.kTangentLinear)
    if not cmds.attributeQuery(SWITCH, node="Main", exists=True):
        cmds.addAttr("Main", longName=SWITCH, attributeType="float", minValue=0, maxValue=1, defaultValue=1, keyable=True)
    cmds.setAttr("Main." + SWITCH, 1)
    cmds.connectAttr("Main." + SWITCH, node + ".envelope", force=True)
    cmds.currentTime(now)
    log("On the picture: the rig covers %.1f%% of the animal, %.1f%% without the shapes (%s on Main turns them off)" % (100 * info["covers"], 100 * info["before"], SWITCH))
    return node
