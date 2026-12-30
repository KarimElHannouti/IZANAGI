"""A clean mesh for the rig: all quads, with loops that run around the limbs, the neck and the tail,
made by Maya's own Retopologize, and by Instant Meshes where that fails. The weights come over from the solved mesh, so the motion stays the same."""
import os
import shutil
import subprocess
import sys
import tempfile
import time

import maya.api.OpenMaya as om
import maya.cmds as cmds

from . import build, jobs

HEAVY = 90000  # faces: Retopologize falls over on meshes above this, and with it the Maya that it runs in


def _fn(node):
    return om.MFnMesh(build._dag(node).extendToShape())


def clean(mesh, faces, log=print, open=None):
    """Replaces `mesh` by quads of about the same shape. Returns (node, the solved mesh kept as source)
    or (mesh, None) when that cannot be done. open: the points of the same mesh in a pose where nothing touches.
    Retopologize makes one piece of two feet that stand close, so the quads are drawn there; carry() brings them back."""
    name = mesh.split("|")[-1]
    source = cmds.ls(cmds.rename(mesh, name + "_solved"), long=True)[0]
    if open is not None:
        _move(source, open)
    new = None
    try:
        new = _draw(source, name, int(faces), log)
        _crumbs(new, log)
        fn = _fn(new)
        counts = list(fn.getVertices()[0])
        if not counts or len(counts) > 4 * faces or cmds.polyEvaluate(new, shell=True) > cmds.polyEvaluate(source, shell=True):
            raise RuntimeError("the result has holes or loose parts")
    except Exception as error:
        if new:
            cmds.delete(new)
        log("The mesh stays as it is, no clean quads came out of it (%s)" % str(error).strip())
        return cmds.ls(cmds.rename(source, name), long=True)[0], None
    cmds.polySoftEdge(new, angle=180, constructionHistory=False)
    cmds.setAttr(source + ".visibility", 0)
    log("Clean mesh: %d faces instead of %d, %s" % (len(counts), _fn(source).numPolygons,
        "all quads" if counts.count(4) == len(counts) else "%.1f%% quads" % (100. * counts.count(4) / len(counts))))
    return new, source


def _draw(source, name, faces, log):
    """Quads on the shape of `source`, drawn in a process of its own: this Maya stays open whatever happens there."""
    counts, ids, points = _tight(source)
    many, trouble = len(counts), ""
    tool = os.path.join(os.path.dirname(jobs.SCRIPTS), "tools")
    folder = tempfile.mkdtemp(prefix="izanagi_quads_")
    sys.path.insert(0, tool)
    try:
        import retopo
        mesh, result = os.path.join(folder, "mesh.bin"), os.path.join(folder, "quads.bin")
        retopo.write(mesh, counts, ids, points)
        maya = dict(os.environ, MAYA_SKIP_USERSETUP_PY="1", MAYA_DISABLE_CIP="1", MAYA_DISABLE_CER="1")
        maya.pop("PYTHONHOME", None)
        # Maya's own command draws the cleanest loops, a quarter of the irregular points that Instant Meshes leaves; it needs a light, closed
        # mesh for that, and then it takes about twenty seconds. Instant Meshes takes the bodies on which that one falls over.
        light = min(80000, max(40000, 4 * faces))
        ways = [("Instant Meshes", "quads.py", (), jobs.solver_environment())]
        if "polyRetopo" in dir(cmds):
            retopologize = lambda n: ("Retopologize", "retopo.py", (str(n),) if n else (), maya)
            ways = [retopologize(light if many > light else 0)] + ways + [retopologize(n) for n in (0, 80000) if n < many <= (HEAVY if n == 0 else many) and n != light]
        for who, script, more, env in ways:
            start = time.time()
            log("Clean mesh: %s draws the quads" % who)
            run = subprocess.Popen([jobs.python(), os.path.join(tool, script), mesh, result, str(faces)] + list(more), env=env, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=0x08000000 if os.name == "nt" else 0)
            try:
                said = run.communicate(timeout=240)[0].decode("utf-8", "replace").strip().split("\n")
            except subprocess.TimeoutExpired:
                run.kill()
                run.communicate()
                said = ["it took too long"]
            if os.path.isfile(result):
                counts, ids, p = retopo.read(result)
                places = om.MPointArray([om.MPoint(p[i], p[i + 1], p[i + 2]) for i in range(0, len(p), 3)])
                fn = om.MFnMesh()
                made = fn.create(places, om.MIntArray(counts), om.MIntArray(ids))
                new = cmds.ls(cmds.rename(om.MFnDagNode(made).fullPathName(), name), long=True)[0]
                cmds.sets(new, edit=True, forceElement="initialShadingGroup")
                log("Quads by %s in %.0f s%s" % (who, time.time() - start, ", from %s triangles" % more[0] if more else ""))
                return new
            trouble = said[-1].strip()[-200:] or "it closed without a word"
            log("%s gave up%s: %s" % (who, " on %s triangles" % more[0] if more else "", trouble))
    finally:
        sys.path.remove(tool)
        shutil.rmtree(folder, ignore_errors=True)
    raise RuntimeError(trouble)


def apart(counts, ids, number):
    """Two sheets of skin that touch along an edge share its points, and Retopologize refuses such a mesh. Gives every sheet
    points of its own, at the same place: (ids, the old point of every new one). Nothing is lost and no hole is made."""
    ids, twin, first, at = list(ids), [], [], 0
    for c in counts:
        first.append(at)
        at += c
    edges, faces_of = {}, {}
    for f, c in enumerate(counts):
        for k in range(c):
            a, b = ids[first[f] + k], ids[first[f] + (k + 1) % c]
            edges.setdefault((a, b) if a < b else (b, a), []).append(f)
    many = [e for e, fs in edges.items() if len(fs) > 2]
    if not many:
        return ids, twin
    odd = sorted({v for e in many for v in e})
    near = set(odd)
    for f, c in enumerate(counts):
        for k in range(c):
            v = ids[first[f] + k]
            if v in near:
                faces_of.setdefault(v, []).append(f)
    for v in odd:
        around = faces_of[v]
        corners = {f: ids[first[f]:first[f] + counts[f]] for f in around}
        by = {}
        for f, c in corners.items():
            i = c.index(v)
            for w in (c[i - 1], c[(i + 1) % len(c)]):
                by.setdefault(w, []).append(f)
        top = {f: f for f in around}

        def find(f):
            while top[f] != f:
                f = top[f]
            return f
        for fs in by.values():
            if len(fs) == 2:
                top[find(fs[0])] = find(fs[1])
        fans = {}
        for f in around:
            fans.setdefault(find(f), []).append(f)
        for fan in sorted(fans.values(), key=len)[:-1]:
            twin.append(v)
            for f in fan:
                for k in range(first[f], first[f] + counts[f]):
                    if ids[k] == v:
                        ids[k] = number + len(twin) - 1
    return ids, twin


def _tight(node):
    """The mesh as plain numbers (corners per face, their points, x y z of every point), without points that no face uses:
    Retopologize gives such a mesh back as it was. And see apart()."""
    fn = _fn(node)
    counts, ids = fn.getVertices()
    counts, ids = list(counts), list(ids)
    places = fn.getPoints(om.MSpace.kObject)  # kept by its name: the points it hands out are gone when it is
    xyz = [(q.x, q.y, q.z) for q in places]
    ids, twin = apart(counts, ids, len(xyz))
    xyz += [xyz[v] for v in twin]
    used = sorted(set(ids))
    at = {v: i for i, v in enumerate(used)}
    return counts, [at[v] for v in ids], [c for v in used for c in xyz[v]]


def _crumbs(node, log):
    """Loose bits of a few faces that Retopologize can leave behind."""
    counts, ids = _fn(node).getVertices()
    top = list(range(_fn(node).numVertices))

    def find(i):
        while top[i] != i:
            top[i] = top[top[i]]
            i = top[i]
        return i
    at, first = 0, []
    for c in counts:
        first.append(ids[at])
        for k in range(1, c):
            a, b = find(ids[at]), find(ids[at + k])
            if a != b:
                top[b] = a
        at += c
    parts = {}
    for f, v in enumerate(first):
        parts.setdefault(find(v), []).append(f)
    rows = sorted(parts.values(), key=len)
    if len(rows) > 1:
        log("Pieces after the retopology: %s faces" % ", ".join(str(len(r)) for r in rows[::-1][:6]))
    loose = [f for r in rows[:-1] if len(r) < .01 * len(first) for f in r]
    if loose:
        cmds.delete(["%s.f[%d]" % (node, f) for f in loose])
        cmds.delete(node, constructionHistory=True)


def _move(node, points):
    fn = _fn(node)
    fn.setPoints(om.MPointArray([om.MPoint(points[i], points[i + 1], points[i + 2]) for i in range(0, len(points), 3)]), om.MSpace.kObject)
    fn.updateSurface()


def _spread(fn, points, near):
    """Points that came down in one and the same place go between their neighbours: nothing unfolds a mesh with such points."""
    place = {}
    for i in range(len(points)):
        p = points[i]
        place.setdefault((round(p.x / near), round(p.y / near), round(p.z / near)), []).append(i)
    loose = {i: set() for same in place.values() if len(same) > 1 for i in same}
    if not loose:
        return
    counts, ids = fn.getVertices()
    at = 0
    for c in counts:
        ring = [ids[k] for k in range(at, at + c)]
        for k, v in enumerate(ring):
            if v in loose:
                loose[v] |= {ring[k - 1], ring[(k + 1) % c]}
        at += c
    for _ in range(20):
        for i, ring in loose.items():
            if ring:
                points[i] = om.MPoint([sum(points[j][a] for j in ring) / len(ring) for a in range(3)])


def carry(source, mesh, ids, values, k, size, log=print, home=None):
    """Weights of every vertex of `mesh`, from the spot of the solved mesh it lies on: (ids, values), k per vertex.
    home: the points of the solved mesh in the pose to bind in, when both meshes are in another one: `mesh` goes there."""
    src, dst = _fn(source), _fn(mesh)
    at = lambda i: om.MVector(home[3 * i], home[3 * i + 1], home[3 * i + 2])
    moved = om.MPointArray()
    points = dst.getPoints(om.MSpace.kWorld)
    where = om.MMeshIntersector()
    where.create(build._dag(source).extendToShape().node(), build._dag(source).inclusiveMatrix())
    out_ids, out_values, off = [], [], 0.
    for p in points:
        hit = where.getClosestPoint(p)
        q = om.MPoint(hit.point) * build._dag(source).inclusiveMatrix()
        off = max(off, q.distanceTo(p))
        corner = src.getPolygonTriangleVertices(hit.face, hit.triangle)
        # Of a triangle that is as thin as a hair, Maya gives shares far outside of it, or none: that would throw the point away.
        shares = [min(1., max(0., x)) if x == x else 0. for x in (hit.barycentricCoords[0], hit.barycentricCoords[1], 1. - hit.barycentricCoords[0] - hit.barycentricCoords[1])]
        whole = sum(shares)
        u, v, w = [x / whole for x in shares] if whole > 1e-6 else (1., 0., 0.)
        if home is not None:  # the same spot of the same triangle, as far above it
            a, b, c = (om.MVector(src.getPoint(i)) for i in corner)
            x, y, z = (at(i) for i in corner)
            above = (om.MVector(p) - om.MVector(q)) * ((b - a) ^ (c - a)).normal()
            moved.append(om.MPoint(x * u + y * v + z * w + ((y - x) ^ (z - x)).normal() * above))
        total = {}
        for i, share in zip(corner, (u, v, w)):
            for a in range(k * i, k * i + k):
                if values[a] > 0 and share > 0:
                    total[ids[a]] = total.get(ids[a], 0.) + share * values[a]
        best = sorted(total.items(), key=lambda x: -x[1])[:k]
        s = sum(x for _, x in best) or 1.
        best += [(best[0][0] if best else 0, 0.)] * (k - len(best))
        out_ids += [j for j, _ in best]
        out_values += [x / s for _, x in best]
    if home is not None:
        _spread(dst, moved, 1e-6 * size)
        dst.setPoints(moved, om.MSpace.kObject)
        dst.updateSurface()
    log("Skin weights carried over; the clean mesh lies within %.1f%% of the size of the solved one" % (100. * off / size))
    return out_ids, out_values
