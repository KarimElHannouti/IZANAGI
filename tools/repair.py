"""Repairs the motion of a rig, and keeps only what makes it better: python repair.py --project P [--marks FOLDER/marks.json]

    python repair.py --project P                      by itself: legs that cross or go through each other are taken apart, feet that slide, sink or
                                                      stand on their tip are put down, head and legs go where SuperAnimal sees them (four legs)
    python repair.py --project P --marks marks.json   the same with your eyes: you say on some frames where nose, ears and paws are
    python repair.py --project P --back               the motion from before any repair

marks.json is the same file as for key poses (tools/poses.py), pixels of FOLDER/frames, frames from 0, left and right as the animal has them:

    {"76": {"nose": [512, 233], "left_ear": [540, 190], "left_front_paw": [498, 377], "right_front_paw": [530, 380, 0.5], "stands": ["left_front_paw"]},
     "80": {"left_front_paw": [490, 379], "stands": ["left_front_paw"]},
     "also": {"still": [[118, 137]], "level_head": true, "whole": true, "legs": true,
              "reset": [{"joints": ["L_front_shoulder", "L_front_elbow", "L_front_wrist"], "frames": [78, 92]}]}}

"stands" on two marked frames: the paw stands all the way between them. "also": "still", frames in which the animal hardly moves; "level_head", the
head does not lie over to a side; "whole", the body may move too, not only the leg or the neck that is marked (mark nose, tail_base and paws then);
"reset", a leg that sticks out where the camera cannot see it starts again from a clean swing between two good frames.
A rig that is no animal on four legs: the names of the joints (L_knee, head) in the place of nose and paws.
The marks of all rounds stay in one file: every run starts again from the motion before any repair."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "scripts")]
import dlls  # noqa: E402,F401  before torch
import numpy as np  # noqa: E402

say = lambda *a: print(*a, flush=True)
FEET = dict(left_front_paw="L_front_paw", right_front_paw="R_front_paw", left_back_paw="L_paw", right_back_paw="R_paw")
SAVED = ("match.npz", "standing.json", "standing.bin", "rig.json", "rig.bin", "solved.pkl", "camera.json", "camera.bin")


def spots(project):
    """nose, left_ear, left_front_paw ...: {mark: (joint, place in the rest pose)}, on the skin of this rig, and in the middle of its joints."""
    import pickle
    from izanagi.bundle import Reader
    import body
    import poses
    mesh, r = Reader(project, "mesh"), Reader(project, "rig")
    rig = pickle.load(open(os.path.join(project, "solved.pkl"), "rb"))
    V, K = np.array(mesh.array("points")).reshape(-1, 3), r["influences"]
    I, w = np.array(r.array("weight_joints")).reshape(-1, K), np.array(r.array("weights")).reshape(-1, K)
    W = np.zeros((len(V), len(rig.names)))
    np.add.at(W, (np.arange(len(V))[:, None], I), w)
    F = np.array(mesh.array("faces")).reshape(-1, 3)
    a = poses.Animal(body.Body(rig.names, rig.parent, np.asarray(rig.pos, float), np.asarray(rig.left, float), W, V, F, kind="quadruped"))
    out = {}
    for mark, place, hold in zip(a.marks, a.place @ a.A, a.hold):
        j = int(hold.argmax())
        name = rig.names[j]
        while name.endswith("_end"):
            j = rig.parent[j]
            name = rig.names[j]
        out[mark] = name, place.tolist()
    return out


def translate(project, marks, kind, T):
    """The marks of a person or an agent, as the pins that Maya sets."""
    also = dict(marks.get("also", {}))
    frames = {int(k): v for k, v in marks.items() if k != "also"}
    known = spots(project) if kind == "quadruped" else {}
    from izanagi.bundle import Reader
    st = Reader(project, "standing")
    rest = {j["name"]: j["position"] for j in st["joints"]}
    by, stands, wrong = {}, [], set()
    for t, m in sorted(frames.items()):
        if not 0 <= t < T:
            raise SystemExit("marks: there is no frame %d, the shot has %d, counted from 0" % (t, T))
        for name, v in m.items():
            if name in ("stands", "hidden"):
                continue
            if name in known:
                joint, at = known[name]
            elif name in rest:
                joint, at = name, rest[name]
            else:
                wrong.add(name)
                continue
            sure = v[2] if len(v) > 2 else 1.
            p = by.setdefault(name, dict(name=name, joint=joint, at=at, goals={}, tracked={}))
            p["goals" if sure > .6 else "tracked"][str(t)] = [float(v[0]), float(v[1])]
    if wrong:
        raise SystemExit("marks: not known: %s. The marks are: %s" % (", ".join(sorted(wrong)), ", ".join(list(known) + sorted(rest))))
    ks = sorted(frames)
    for mark in sorted({q for m in frames.values() for q in m.get("stands", ())}):
        foot = FEET.get(mark, mark)
        if foot not in rest:
            raise SystemExit("marks: %s cannot stand, it is no foot of this rig" % mark)
        run = None
        for k in ks:
            on = mark in frames[k].get("stands", ())
            seen = mark in frames[k] or on
            if on:
                run = [k, k] if run is None else [run[0], k]
            elif run and seen:  # marked, and not standing any more
                stands.append(dict(foot=foot, **{"from": run[0], "to": run[1]}))
                run = None
        if run:
            stands.append(dict(foot=foot, **{"from": run[0], "to": run[1]}))
    pins = dict(pins=list(by.values()), stands=stands)
    for k in ("reset", "still", "level_head", "whole"):
        if k in also:
            pins[k] = also[k]
    return pins


def by_itself(project, found, pins, b):
    """What the doctor found and a program can cure alone."""
    done = []
    named = {(s["foot"]) for s in pins.get("stands", [])}
    apart = []
    for p in found:
        a, z = p["from"], p["to"]
        if p["kind"] in ("cross", "through") and p["part"].endswith("legs"):
            if p["part"].startswith("front"):
                legs = ["L_front_paw", "R_front_paw"]
            else:
                legs = ["L_paw", "R_paw"]
            apart.append([a, z, legs])
            done.append("%s: apart, frames %d-%d" % (p["name"], a, z))
        elif p["kind"] in ("slide", "ground", "sole") and p["part"] not in named and p["part"] in b.names and z - a >= 3 and "turned" not in p["what"]:
            near = [c for c in b.contacts if b.names[c[2]] == p["part"] and c[0] <= z and c[1] >= a]
            f, l = (min(c[0] for c in near), max(c[1] for c in near)) if near else (a, z)
            pins.setdefault("stands", []).append(dict(foot=p["part"], **{"from": int(f), "to": int(l)}))
            done.append("%s: stands, frames %d-%d" % (p["name"], f, l))
    if apart:
        pins["apart"] = apart
    eyes = [p for p in found if "SuperAnimal" in p["what"]]
    if eyes:
        import auto
        q = np.load(os.path.join(project, "seen.npz"))["found"]
        given = auto.pins(project, q, say)
        for p in given:  # only the part that is off, only while it is off: elsewhere the rig knows better
            part = "head" if p["name"].replace("auto_", "") in auto.HEAD else p["joint"]
            near = [e for e in eyes if e["part"] == part]
            p["tracked"] = {t: v for t, v in p["tracked"].items() if any(e["from"] - 6 <= int(t) <= e["to"] + 6 for e in near)}
        pins["auto"] = [p for p in given if p["tracked"]]
        done.append("%s: where SuperAnimal sees them" % ", ".join(sorted({p["name"] for p in eyes})))
    return done


def score(found):
    return sum(min(p["score"], 6.) * (.4 if p["kind"] in ("jump", "skin") else 1.) for p in found if p["kind"] not in ("floor", "hidden"))


def run(*command):
    r = subprocess.run([sys.executable, "-u"] + list(command), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **(dict(creationflags=0x08000000) if os.name == "nt" else {}))
    text = r.stdout.decode("utf-8", "replace")
    if r.returncode:
        raise RuntimeError(text.strip()[-1500:])
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--marks", help="your marks. All rounds in one file")
    ap.add_argument("--only-marks", action="store_true", help="nothing by itself, only what is in the marks")
    ap.add_argument("--keep", action="store_true", help="keep the result even when the numbers say that it is worse: you have looked, and it is better")
    ap.add_argument("--back", action="store_true")
    args = ap.parse_args()
    P, start = os.path.abspath(args.project), time.time()
    m = os.path.join(P, "match.npz")
    if not os.path.isfile(m) or not os.path.isfile(os.path.join(P, "cut.npz")):
        raise SystemExit("This rig is not locked to a video: there is nothing to repair it by")
    if args.back:
        if os.path.isfile(m + ".before"):
            shutil.copyfile(m + ".before", m)
            run("-m", "izanagi.solver", "match", "--project", P)
        return say("Back to the motion from before any repair.")
    import doctor
    # from the motion before any repair: what was wrong there
    before = os.path.join(P, "before_repair")
    if os.path.isfile(m + ".before"):
        now, _ = doctor.examine(P, True, False)
    first = m + ".before"
    if not os.path.isfile(first):
        shutil.copyfile(m, first)
        now, _ = doctor.examine(P, True, False)
        json.dump(now, open(os.path.join(P, "doctor_first.json"), "w"), indent=1)
    found = json.load(open(os.path.join(P, "doctor_first.json"))) if os.path.isfile(os.path.join(P, "doctor_first.json")) else now
    say("Before: %d faults, %.1f points" % (len(now), score(now)))
    b = doctor.Body(P)
    kind = b.kind
    pins = translate(P, json.load(open(args.marks, encoding="utf-8")), kind, b.T) if args.marks else {}
    if not args.only_marks:
        # the faults of the first motion, and those that are there now: every run starts from the first motion again
        both = found + [p for p in now if not any(p["kind"] == q["kind"] and p["part"] == q["part"] and p["from"] <= q["to"] and q["from"] <= p["to"] for q in found)]
        for line in by_itself(P, both, pins, b) if kind in ("quadruped", "biped") else []:
            say("  " + line)
    if not any(pins.get(k) for k in ("pins", "auto", "stands", "still", "level_head", "apart")):
        return say("Nothing here that a program can repair alone. Look at %s, and give it marks." % os.path.join(P, "doctor.jpg"))
    shutil.rmtree(before, ignore_errors=True)
    os.makedirs(before)
    for f in SAVED:
        if os.path.isfile(os.path.join(P, f)):
            shutil.copyfile(os.path.join(P, f), os.path.join(before, f))
    file = os.path.join(P, "repair_pins.json")
    json.dump(pins, open(file, "w", encoding="utf-8"), indent=1)
    try:
        text = run(os.path.join(HERE, "pins.py"), "--project", P, "--pins", file)
        say("  " + "\n  ".join(x for x in text.strip().splitlines()[-3:]))
        run("-m", "izanagi.solver", "match", "--project", P)
        after, movie = doctor.examine(P, True, True)
    except (RuntimeError, SystemExit) as error:
        for f in os.listdir(before):
            shutil.copyfile(os.path.join(before, f), os.path.join(P, f))
        raise SystemExit("The repair did not work, everything is as it was. %s" % error)
    new = [p for p in after if p["score"] > 2.5 and p["kind"] not in ("jump", "skin") and not any(p["from"] <= q["to"] + 4 and q["from"] <= p["to"] + 4 and q["score"] > .6 * p["score"] for q in now)]
    gain = score(now) - score(after)  # a new fault does not throw away much that got better: it is named, and it is one mark
    worse = gain < -.3 or bool(new) and not args.marks and gain < max(3., .15 * score(now), 1.5 * max(p["score"] for p in new))
    say("After: %d faults, %.1f points, %.0f s" % (len(after), score(after), time.time() - start))
    if worse and not args.keep:
        for f in os.listdir(before):
            shutil.copyfile(os.path.join(before, f), os.path.join(P, f))
        doctor.examine(P, True, True)
        if new:
            say("New: frames %d-%d, %s %s" % (new[0]["from"], new[0]["to"], new[0]["name"], new[0]["what"]))
        say("That is worse: everything is as it was. Look at the marks again: left and right, the right frame, the right spot? --keep takes it all the same.")
        after = now
    elif new:
        say("Much is better, so it stays. One thing is new: frames %d-%d, %s %s. LOOK there first" % (new[0]["from"], new[0]["to"], new[0]["name"], new[0]["what"]))
    for k, p in enumerate(after[:12], 1):
        say("%2d. frames %d-%d, worst %d: %s %s  (%.1f)" % (k, p["from"], p["to"], p["frame"], p["name"], p["what"], p["score"]))
    say("LOOK at %s, then at compare.mp4 next to it" % os.path.join(P, "doctor.jpg").replace("\\", "/"))


if __name__ == "__main__":
    main()
