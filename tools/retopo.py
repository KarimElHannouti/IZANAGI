"""Maya's Retopologize, in a Maya of its own without windows: when it falls over on a heavy mesh, the Maya that a person
works in stays open. Run by scripts/izanagi/topology.py with mayapy:
    mayapy retopo.py mesh.bin quads.bin faces [first]
mesh.bin: how many faces, points and corners, then the corners of every face, their points, and the places.
first: bring the mesh down to that many triangles before the quads are drawn."""
import array
import os
import sys


def write(path, counts, ids, points):
    with open(path + ".part", "wb") as f:
        array.array("q", [len(counts), len(points) // 3, len(ids)]).tofile(f)
        array.array("i", counts).tofile(f)
        array.array("i", ids).tofile(f)
        array.array("d", points).tofile(f)
    os.replace(path + ".part", path)


def read(path):
    with open(path, "rb") as f:
        size, out = array.array("q"), []
        size.fromfile(f, 3)
        for kind, n in (("i", size[0]), ("i", size[2]), ("d", 3 * size[1])):
            part = array.array(kind)
            part.fromfile(f, n)
            out.append(part.tolist())
    return out


def whole(ids, points):
    """The triangles as one closed skin: Maya brings no mesh down that has an edge with three faces, a hole or two sheets that meet
    in a single point. (corners, places), both as plain lists."""
    tri = [tuple(ids[i:i + 3]) for i in range(0, len(ids), 3)]
    tri = [t for t in tri if len(set(t)) == 3]
    sides = lambda t: ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))
    for _ in range(4):  # a new face can meet an old one
        many = {}
        for t in tri:
            for a, b in sides(t):
                e = (a, b) if a < b else (b, a)
                many[e] = many.get(e, 0) + 1
        bad = {e for e, n in many.items() if n > 2}
        if bad:
            tri = [t for t in tri if not any(((a, b) if a < b else (b, a)) in bad for a, b in sides(t))]
        have = {e for t in tri for e in sides(t)}
        after = {}
        for a, b in have:
            if (b, a) not in have:
                after.setdefault(b, []).append(a)
        if not bad and not after:
            break
        while after:  # around every hole, and a fan of triangles in it
            ring = [next(iter(after))]
            while ring:
                here = after.get(ring[-1])
                if not here:
                    ring = []
                    break
                to = here.pop()
                if not here:
                    del after[ring[-1]]
                if to == ring[0]:
                    break
                if to in ring:  # two holes that share a point
                    ring = ring[:ring.index(to) + 1]
                    continue
                ring.append(to)
            if 2 < len(ring) <= 60:
                tri += [(ring[0], ring[i], ring[i + 1]) for i in range(1, len(ring) - 1)]
    points, around = list(points), {}
    tri = [list(t) for t in tri]
    for f, t in enumerate(tri):
        for v in t:
            around.setdefault(v, []).append(f)
    for v, faces in around.items():
        left, fans = set(faces), []
        while left:
            fan = [left.pop()]
            for f in fan:
                near = set(tri[f]) - {v}
                more = [g for g in left if near & set(tri[g])]
                left -= set(more)
                fan += more
            fans.append(fan)
        for fan in sorted(fans, key=len)[:-1]:
            points += points[3 * v:3 * v + 3]
            for f in fan:
                tri[f][tri[f].index(v)] = len(points) // 3 - 1
    used = sorted({v for t in tri for v in t})
    at = {v: i for i, v in enumerate(used)}
    return [at[v] for t in tri for v in t], [c for v in used for c in points[3 * v:3 * v + 3]]


def main():
    source, result, faces = sys.argv[1], sys.argv[2], int(sys.argv[3])
    first = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    import maya.standalone
    maya.standalone.initialize(name="python")
    import maya.api.OpenMaya as om
    import maya.cmds as cmds
    counts, ids, p = read(source)
    print("read %d faces" % len(counts), flush=True)
    if set(counts) == {3}:
        ids, p = whole(ids, p)
        counts = [3] * (len(ids) // 3)
    old = p[:]
    made = om.MFnMesh().create(om.MPointArray([om.MPoint(p[i], p[i + 1], p[i + 2]) for i in range(0, len(p), 3)]), counts, ids)
    mesh = om.MFnDagNode(made).fullPathName()
    if first and len(counts) > first:
        cmds.polyReduce(mesh, version=1, termination=2, triangleCount=first, keepQuadsWeight=0, keepBorder=True, constructionHistory=False)
        cmds.delete(mesh, constructionHistory=True)
        print("brought down to %d faces" % cmds.polyEvaluate(mesh, face=True), flush=True)
    # Regular rather than even: long quads along the limbs, few irregular points.
    cmds.polyRetopo(mesh, targetFaceCount=faces, topologyRegularity=1., faceUniformity=0., anisotropy=.75, constructionHistory=False)
    cmds.delete(mesh, constructionHistory=True)
    sel = om.MSelectionList()
    sel.add(mesh)
    fn = om.MFnMesh(sel.getDagPath(0).extendToShape())
    counts, ids = fn.getVertices()
    # A part that is not there any more: how far the old skin lies from the new one, in lengths of an edge.
    long_ = sorted(fn.getPoint(ids[i]).distanceTo(fn.getPoint(ids[i + 1])) for i in range(0, len(ids) - 1, 4))
    long_ = long_[len(long_) // 2]
    step, find = max(1, len(old) // 3 // 6000), om.MMeshIntersector()
    find.create(fn.object())
    spots = range(0, len(old) // 3, step)
    lost = sum(1 for i in spots if om.MPoint(find.getClosestPoint(om.MPoint(*old[3 * i:3 * i + 3])).point).distanceTo(om.MPoint(*old[3 * i:3 * i + 3])) > 2.5 * long_)
    if lost > .01 * len(spots) or len(counts) < .4 * faces:
        print("a part of the body got lost", flush=True)
        os._exit(1)
    write(result, list(counts), list(ids), [c for q in fn.getPoints(om.MSpace.kObject) for c in (q.x, q.y, q.z)])
    print("made %d faces" % len(counts), flush=True)
    os._exit(0)  # leaving a Maya without windows can take a minute, or fall over


if __name__ == "__main__":
    main()
