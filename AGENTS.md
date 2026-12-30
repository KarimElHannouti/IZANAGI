# IZANAGI for AI agents

For an AI agent that runs IZANAGI for a person: Claude Code, Codex, or any other that can start programs and look at pictures. A person alone does not need this file: the window in Maya does the same.

**You bring eyes.** Every step below runs without you. What the programs cannot do is look: at the cut-out, at the face of the mesh, at the finished rig. Do that after each step.

**The person does not want to think about technique, or click.** They want to answer simple questions and get a character. You decide how, they say whether it looks right.

## Work with the person
There are four moments to talk. Between them, work alone.

| When | Show (`HELPER show FILE` opens it on their screen) | Say and ask |
|---|---|---|
| When the cut-out is right (step 1, it stays on this computer) | nothing, or a frame | What you see in the video, the route, and **everything you need from them in one message**: may the cut-out go to the ActionMesh website, and is the work paid; how tall the animal is up to its highest point, ears included (say your guess, and go on with it) |
| The mesh is there | `is_the_mesh_good.jpg`: their video next to the mesh, face, feet and tail large | What you see yourself, then: *Is the mesh good? If not, tell me where: face, ears, body, legs, feet or tail.* |
| The motion is right in your own eyes | `compare.mp4` | What you repaired, what you are not sure about, then: *Does it move like your video? If not, tell me where, and when.* |
| The rig is in Maya | `in_maya.jpg` | Where the scene is, three things to try with their own hands (which control, what should happen), the frames you are not sure about |

- **Have an opinion first.** Not "is this good?" alone, but "the left ear looks melted to me, I would rebuild it. Do you see anything else?"
- **Their words, your technique.** "The foot looks weird in the middle" is enough: find the frames, look, repair, show it again. Never answer with the name of a parameter.
- **When it is their turn, say exactly what to do**: which file, which page, which button, what they will see then, and where to save the result.
- **No answer, or "do what you think"?** Then your own judgement counts. Go on, and say at the end what you decided.
- They said something is wrong and you see nothing wrong? Look again, larger, frame by frame. They are right more often than the numbers.

## One command for everything
`tools/agent.py` finds Maya's Python, the packages and the networks, and runs every tool with them. Any Python can start it; from here on it is called `HELPER`:
```
HELPER = "C:/Program Files/Autodesk/Maya2025/bin/mayapy.exe" "IZANAGI/tools/agent.py"

HELPER                                      # what is installed, what is missing, and what the person has to do about it. Start here
HELPER look VIDEO.mp4                       # the whole video on one picture, its length and its blurred frames
HELPER footage cut VIDEO.mp4 FOLDER         # any tool: "HELPER x ..." is "python tools/x.py ...", "HELPER solver ..." is "python -m izanagi.solver ..."
HELPER run mine.py ...                      # a program of your own, with the same Python, packages and tools (import footage, mesh, solid ...)
HELPER wait                                 # after 90 seconds a command comes back and the tool runs on by itself. This reads on, as often as you need
HELPER doctor --project FOLDER/izanagi_animated     # what is wrong with the motion, on which frames, and how to repair it
HELPER show FOLDER/izanagi_animated/compare.mp4     # opens a picture or a film on the person's screen
HELPER maya                                 # opens a Maya that listens. Nobody has to press anything
HELPER build FOLDER/izanagi_animated --name dog     # the rig in that Maya, and pictures of it for you
HELPER roto rig --project P --folder FOLDER         # optional, at the end: the rig on the picture as tight as a roto, see "On the picture, frame by frame"
```
- Maya only takes this one request, never a program, and never while a scene that is not saved is open. If the person pressed **Work with an AI agent** in their own Maya, that one listens already.
- Take `VIDEO_izanagi`, next to the video, as `FOLDER`: the window in Maya looks there too.
- Without the helper: any Python 3.10 or later with `numpy scipy opencv-python-headless torch onnxruntime`, `scripts` in `PYTHONPATH`, and `IZANAGI_MODELS`, the folder that `python tools/models.py --folder F track depth animal` fills. `animal` is for research only.

## Choose the route first
Look at the video. Say which route you take, and why.

| What you see | Route |
|---|---|
| One animal or person, 1 to 6 seconds (some 150 frames), sharp, all of it in the picture, nothing in front of it for more than a few frames. A jump or a turn in such a short clip is fine | **A.** Steps 1 to 5 below |
| The same, but the video is longer | **A** on its best part: `--first` and `--last` of `footage cut`. Start on a sharp frame with the legs apart |
| The motion of the mesh is good, its body or its face is bad | **B.** A new body from the shelf, step 3 a. Did the person give you a video that goes around the animal? Then take the body from that |
| Only one part of the mesh is bad, or there is no clean body of its kind | **C.** Rebuild it, see below. You are better at this than any button |
| Four legs, and it is longer than 6 seconds, turns all the way round, is a blur for many frames, or somebody walks right in front of it | **D.** Key poses, see below. Longer than 6 seconds is no problem |
| All of that, but not on four legs | **A** on its calmest part. Tell the person that the rest will not work, before you start |
| Somebody else is in the picture too, larger or clearer than the animal | Any route, with `--box` in step 1 |
| Four legs, and the person does not want to upload anything, the website is down, or you want something to show at once | **D** with a body from the shelf, without a single mark of your own: `poses first`, then `poses solve`. A horse that turns in place came out at 83% overlap this way, 5 minutes after the cut. It has the proportions of the shelf, not of their animal: say so |
| Four legs, and it rolls over or lies on its back | **A**, mostly `--backwards` from the moment it stands calmly. Key poses hold an animal upright. A dog with two rolls in 6 seconds worked this way, and only the rolls needed marks |
| Four legs, a short clip, and the rig of route A overlaps the cut-out by less than 82%, or its paws are beside the real ones | Look at the marks (`poses look`), correct them, and run step 4's `together.py --marks` again. Still off? **D** with a body from the shelf |
| A snake, an octopus, an unknown creature | **A** with `--type`. A new body does not work for them yet, **C** does |

The routes go together: a new body also fits on a motion from key poses.

**The 360 video is optional.** One video is all that IZANAGI needs. Never wait for a second one, and never make it a condition. If the person has one, use it. If not, go on, and mention it at most once, at the end, as something that could improve the shape and the skin.

**Use what is there.** On four legs, step 4 uses all of it by itself, and says so in its last line ("TOGETHER: ..."). No such line, or "WARNING"? Then the rig follows the outline alone: find out why before you go on. The first rig is still a draft. `HELPER doctor` after every rig says what is wrong, `HELPER repair` cures much of it alone and the rest with your marks, `texture` paints the video on the skin during `build`. When the person corrected a rig and pressed **This rig is right**, the next one starts from that by itself.

## The steps
```
# 1. Cut out the animal, solve the camera
python tools/footage.py cut VIDEO.mp4 FOLDER
#    ActionMesh makes the body from the FIRST frame. Is the animal folded, blurred or cut off there, and stands it clear at the end? Add --backwards: the clip then runs from its
#    end, and IZANAGI turns the motion round again by itself. --first 48 --last 138 takes only that part of the video.
#    LOOK at FOLDER/check_large_00.jpg and the following, the green line is the outline: YOUR animal, the whole of it on every frame, and nobody else? The cut-out takes what stands out most.
#    A person next to a dog is what it takes, not the dog. Then say where the animal is, on the first and the last frame and where its way changes. In between it glides:
python tools/footage.py cut VIDEO.mp4 FOLDER --box 0:610,400,1010,630 --box 11:540,400,1090,610 --box 22:540,140,1070,590
#    FRAME:left,top,right,bottom in pixels of the pictures in FOLDER/frames, which the first cut wrote, close around the animal with its tail and feet. Small scraps of the ground at the feet do no harm.
#    Tell the person beforehand how long this takes: the log says it at once, 3 to 6 seconds a frame without a graphics card.
#    Wrong on only some frames? Do not cut again, repair those, it takes seconds. First "poses look FOLDER --frames 42,43,58": these frames large, with the outline
#    and the pixels written on them (poses/look_00.jpg). Then a box close around the scrap, in these pixels:
python tools/footage.py fix FOLDER --again 58-64:510,420,600,520      # ground between the legs: decides there anew, from the colours of the animal and of the ground
python tools/footage.py fix FOLDER --drop 42-45:300,500,340,530       # all in the box is not the animal: a leaf. --add is the opposite, for a paw tip that is missing. A box that moves: 42-45:300,500,340,530>350,480,390,510. --undo
python tools/footage.py fix FOLDER --backwards                        # turns the clip for ActionMesh round, without a new cut
#    A stone or a wall sticks to the outline on many frames? --plain takes the line as the network draws it: cleaner, but it can lose a pale tail tip. Take the better one of the two.
#    The log says how many degrees the camera looks down. Not solved (it says so, with the reason), or far off? Judge it by the horizon and give it to step 4: --pitch 5
#    "The background does not tell where the ground is": a slope, rocks or a wall behind the animal, and a camera that goes along. It is taken from under the feet in step 4 then. In the end, LOOK at the
#    rig from the side and from the front (three_views.jpg): does the body lean, do the feet leave the ground? Then the ground is wrong, whatever the overlap says. Say it with --pitch.

# 2. ActionMesh V2 (Meta, non-commercial research) makes the moving mesh from FOLDER/for_actionmesh.mp4.
#    On its website, or with its own code. Save the result as FOLDER/animated.glb. What the person has to do there, word for word:
#      1. Open https://huggingface.co/spaces/facebook/ActionMeshV2 and sign in (a free account is enough). Without it the site stops a long clip, 145 frames for example, with
#         "The requested GPU duration is larger than the maximum allowed", or only with "Error"
#      2. Choose "Video → 4D". (The other one, "Video + 3D → 4D", is chosen first and asks for a mesh.)
#      3. Press "+ Your own video" and put FOLDER/for_actionmesh.mp4 (write the whole path) in the box "Video"
#      4. "Max frames": at least the number of frames of the clip. The log of step 1 says the number; it stands at 46 and goes up to 301. Leave the rest
#      5. Press "Animate" and wait until the animal turns under the mouse: one to three minutes for 145 frames, longer when others are waiting too. Then "Download animated GLB"
#      6. Save it as FOLDER/animated.glb, or say where it is

# 3. The mesh
python tools/mesh.py look --mesh FOLDER/animated.glb --type quadruped
#    LOOK at FOLDER/is_the_mesh_good.jpg, at full size: the video and the mesh at the same moment, the side that the video hides, the face, the
#    feet, the tail. "Crumpled" in the text says how much of the skin there looks another way than the skin next to it: fur, toes and an open mouth do that too, so a face up to 30% and feet up to 50% are normal. Two eyes, two ears, a mouth, a nose in the middle, left like right? Then FOLDER/mesh_moves.jpg, moments of the whole clip
#    from the side, the front and above: a mesh that is whole on frame 0 can fall apart in a leap. Do legs cross there? Remember the frames for
#    step 4. Ask the person with the first picture. Whole? Go on with step 4.
#    (The website fills a clip up to its next step with its last picture: 23 frames come back as 31. IZANAGI leaves the extra ones out by itself.)
#    a) The body is bad, or the face is torn: throw the shape away and keep the motion. A clean animal of the same kind, from the
#       shelf or any GLB (standing is fine), moves the way the old one did. This shows it, LOOK at the picture:
python tools/body.py --shelf
python tools/body.py --mesh FOLDER/animated.glb --clean dog.glb --type quadruped --out FOLDER/new_body.npz --picture FOLDER/new_body.jpg
#       With footage, step 4 gets animated.glb and "--body dog.glb": the old shape came from the video and finds its place in it, the
#       new one is put on afterwards. Without footage, step 4 gets FOLDER/new_body.npz.
python tools/body.py --keep good_chicken.glb --name chicken --type bird                      # for the next time
#       Optional, only when the person has a video that goes AROUND the same animal (it stands still, all of it in the picture). Skip this without one:
python tools/turntable.py start 360.mp4 FOLDER/turntable        # LOOK at turntable/start.png (face and four legs? else --picture N) and check_360.jpg
#       Give FOLDER/turntable/for_actionmesh_360.mp4 to ActionMesh V2, save the result as FOLDER/turntable/still.glb
python tools/turntable.py body FOLDER/turntable FOLDER/turntable/still.glb --type quadruped --name dog        # LOOK at turntable/dog.jpg
#       Step 4 then gets FOLDER/animated.glb and "--body FOLDER/turntable/dog.body.npz", and texture.py paints the skin from the 360 video by itself.

#    b) A small hole, all else is good: side of the picture (0 1 above, 2 3 below) and the pixel on that side, 640 x 480.
#       Several --at go one after the other, each on the mesh the one before left.
python tools/mesh.py heal --mesh FOLDER/animated.glb --at 2,325,245 --at 2,296,225           # FOLDER/healed.obj, and the picture again: LOOK
python tools/mesh.py use --mesh FOLDER/animated.glb --repaired FOLDER/healed.obj             # FOLDER/repaired.npz: the same motion
#       A seam, a fold or a hollow, as if the animal wore a T-shirt? Points all along it, on every side where you see it, all in one call. Never on toes, mouth or eyes:
python tools/mesh.py smooth --mesh FOLDER/animated.glb --at 2,200,165 --at 2,240,160 --at 0,320,235   # FOLDER/smooth.obj, seconds. LOOK, then "use --repaired FOLDER/smooth.obj". Not enough? --mesh FOLDER/smooth.obj goes on from there
#    c) Only the head is bad and the body has to stay: the head of another model. Tip and cut (the nose, right behind the ears), on
#       your picture and on the picture of the other one. Both have to be the same two places, or the head comes out too large or small:
python tools/mesh.py look --mesh FOLDER/animated.glb --part head.glb                         # FOLDER/part_from_all_sides.jpg
python tools/mesh.py part --mesh FOLDER/animated.glb --part head.glb --mine 2,40,230,2,140,215 --its 1,65,235,1,360,265
#    d) Rebuild the bad part yourself. The best result when the rest of the mesh is good, and the reason that you are here: see "Rebuild a mesh" below.
python tools/mesh.py save --mesh FOLDER/animated.glb                                         # FOLDER/mesh_to_repair.obj
python tools/mesh.py use --mesh FOLDER/animated.glb --repaired yours.obj --stiff hard.txt    # FOLDER/repaired.npz: the same motion
#    e) A creature with no known skeleton: a clean model in the pose of FOLDER/first_frame.png is bent onto the old one.
python tools/mesh.py fit --mesh FOLDER/animated.glb --clean clean.glb                        # FOLDER/repaired.npz
#    Legs that melt together or vanish are bad motion, not only a bad shape: run ActionMesh again with a clean model ("Video + 3D").

# 4. Skeleton, skin, motion, lock to the footage. The long one: 7 s per frame with a graphics card, 15 to 20 s without.
python tools/footage.py rig FOLDER FOLDER/animated.glb --type auto --height 60        # or FOLDER/repaired.npz; --body dog.glb for a new body
#    types: auto biped quadruped dinosaur bird serpent spider octopus generic. Height in cm.
#    Four legs: first the outline alone, then EVERYTHING TOGETHER (tools/together.py): how ActionMesh moved each joint, SuperAnimal, the outline with the legs, Depth Anything, TAPNext++ and the ground agree on one
#    motion, and the proportions of the body are put right by the whole video. This is not a choice. When a network is missing it STOPS at once and says which: get it (HELPER models track depth animal). Only when the
#    person agrees to a weaker result: --without track. The last lines say the overlap before and after, and how straight every leg is against ActionMesh: a leg that is much more folded than ActionMesh had it is wrong.
#    Marks that you looked at beat those of SuperAnimal. Correct FOLDER/poses/marks.json, then only this step again:
#    python tools/together.py --project FOLDER/izanagi_animated --folder FOLDER --marks FOLDER/poses/marks.json
#    ONE MINUTE after the start: LOOK at FOLDER/izanagi_animated/joints.jpg, the joints in the mesh from four sides. The log says it too. Is a knee beside the knee, an elbow in the skin of the chest, a paw in the
#    other leg? Then "stop", put the positions right in skeleton.json and go on as "Other ways to repair" says. The long part comes only after this.
python tools/doctor.py --project FOLDER/izanagi_animated                # or izanagi_new_body, izanagi_repaired, izanagi_poses: for every rig, every time
#    LOOK at bones.jpg in that folder: the bones over the video, the marks and a ruler. Is a mark called "hock" on the knee, or left on the right leg? Then correct marks.json and run together.py again.
#    Other frames: python tools/bones.py --project FOLDER/izanagi_animated --frames 8,20,31
#    LOOK at doctor.jpg in that folder: the video, the rig on it, and the sides that no camera saw. See "Repair the motion" below.
```
```python
#    A new body on four legs gets its motion from tools/retarget.py (body.py --onto calls it): the animation of ActionMesh as it is. Compare the
#    head, the wrists and the hocks with the footage mesh, frame by frame, before you change anything there.

# 5. In Maya. HELPER build FOLDER/izanagi_animated does this, and takes the pictures. By hand, in a new scene:
import sys; sys.path.insert(0, "IZANAGI/scripts")
from izanagi import advanced_skeleton
built = advanced_skeleton.build_rig("FOLDER/izanagi_animated")          # izanagi_new_body, izanagi_repaired for those
```

## A shot that ActionMesh cannot read: key poses
Long, the animal turns all the way round or jumps, fast parts are a blur, somebody walks in front of it. Animals on four legs. SuperAnimal says where the nose, the paws and the joints are on every fourth frame, and `tools/poses.py` works out one motion through the whole shot. **Solve once with these marks as they are**, look at the result, and correct only what is wrong there. One solve of a shot of 9 seconds takes about a quarter of an hour.
```
python tools/footage.py cut SHOT.mp4 FOLDER                   # LOOK at check_every_frame.jpg: a cut-out that is wrong on some frames is no harm here
python tools/turntable.py ...                                 # the clean body, as in step 3. Or one from the shelf: bodies/quadruped_cat.body.npz
python tools/poses.py first FOLDER --every 4                  # SuperAnimal sets the first marks by itself, all that it can see: FOLDER/poses/marks.json
python tools/poses.py look FOLDER --frames 0:200:4            # FOLDER/poses/look_*.jpg: the frames large, the marks on them (left blue, right red, as in Maya, a ring: this paw stands), and the pixels
#   LOOK at every frame. Most marks are right within 3% of the animal. Correct what is not, in FOLDER/poses/marks.json. Without SuperAnimal you write all of it:
#   {"0": {"nose": [512, 233], "left_ear": [540, 190], "left_front_paw": [498, 377, 0.5], "stands": ["left_front_paw"]}, "4": {...}}
python tools/poses.py solve FOLDER --body dog.body.npz --height 60   # FOLDER/izanagi_poses, for build_rig like every other project
#   LOOK at FOLDER/poses/check_*.jpg, every sheet. Then the doctor, as for every rig.
```
- **Correct, do not start over.** Leave out nothing that `first` has right. Look first at the frames that it names: two paws close together, one missing. An animal that rolls, lies on its back or is seen from behind confuses the network: there you set the marks.
- **Every fourth frame**, every second where it turns or lands. Four marks or more on a frame say how the body is turned, one or two still help.
- **Left and right are the animal's own.** This is the mistake that costs most. Follow each leg from frame to frame, do not judge a picture by itself. `solve` names the frames that do not agree.
- A paw is its front end on the ground, an ear its highest point, `tail_base` the top of the root of the tail, right where the back ends. Elbow, wrist, knee and hock are the middle of the joint. What you cannot see, leave out. What you guess gets a third number below 1.
- **Wrists and elbows** decide how a leg looks. Mark them where you see them.
- **The body**: a 360 body or one from the shelf. The mesh of ActionMesh itself only works here if the animal stands calmly on the first frame: `body.py --keep` keeps the pose of that frame, and a twisted neck stays twisted.
- What else works on it: TAPNext++ follows the marks and the skin between your frames, the cut-out holds the outline, Depth Anything says which leg is in front and whether the tail comes towards the camera. What is not installed is left out, and the log says so.
- `"stands"`: the paws that carry weight. `"hidden": true`: somebody is in front, do not trust the cut-out there.
- Wrong on one frame: correct the marks of that frame and its neighbours, solve again. It takes minutes. The solver keeps the legs on their own sides and does not let them go through each other; when it has to pull against your marks for that, left and right are swapped there.

## Repair the motion
A rig that lies well on the video can still be wrong: one camera does not see how far away a leg is. On our own best shot, legs crossed on a dozen frames and nobody saw it until we looked from the front.

**Examine, look, repair, examine again.** `HELPER doctor --project P` lists the faults, worst first, each with the frames and what to do. `doctor.jpg` shows them: left legs are blue, right legs are red, like the controls in Maya.
1. **Is it a fault?** Compare with the video on that frame. A dog that runs does fold its wrist. A leg that goes through the other one is always wrong.
2. **Start with what carries the rest**: the turn and the place of the body, then chest and hips, then the head, then the legs, the feet last. A leg is often wrong only because the hips are.
3. **One fault, one repair, then examine again.** Repair on a range with good frames on both sides. After `poses solve` too: for a few bad frames use `repair --marks` on that range. A new solve works out the whole shot again, which takes a quarter of an hour for 280 frames.
4. **The person may ask for a result at any time**, also while a solve runs. `HELPER show` opens a copy of the film, and `HELPER build` builds from a copy: the solve goes on, and nothing of it is lost. Every build is a scene of its own (`_rig.mb`, `_rig_v2.mb`), so an earlier one that they work in stays as it is.
5. **Three rounds, or an hour, then ask.** Show the person `compare.mp4`, say what is left, on which frames, and how long another round takes. Build what you have in Maya, so that they can work already. One tester waited more than two hours for a clip of 9 seconds, and the last rounds were about 17 frames of 278. Go on only when they want it.
6. **You are done** when the doctor's first line says 84% or more of overlap (a thin animal or a lizard gets less), no fault above 1.5 is left that you can see too, `doctor.jpg` looks right from the front, the side and above, and you have looked at `compare.mp4` or at twenty frames of it. Three to six rounds are normal, the later ones only when the person wants them. A repair that makes it worse is taken back by itself.

**The tools for it, in this order:**
```
HELPER doctor --project P                               # 1. the list, doctor.jpg, compare.mp4
HELPER repair --project P                               # 2. by itself: legs apart, feet down, head and legs where SuperAnimal sees them. Keeps only what is better
HELPER poses look FOLDER --frames 70:90:2               # 3. your eyes: the frames large, with the pixels written on them
HELPER repair --project P --marks FOLDER/marks.json     #    your marks, all rounds in one file. It solves, examines again, and says whether it got better
HELPER repair --project P --back                        # the motion from before any repair
```
`marks.json`, for every route: `{"76": {"nose": [512, 233], "left_ear": [540, 190], "left_front_paw": [498, 377], "right_front_paw": [530, 380, 0.5], "stands": ["left_front_paw"]}, ...}`. Frames from 0, pixels of the pictures in `FOLDER/frames`, left and right as the animal has them, a third number below 1 for a guess. The first lines of `tools/repair.py` explain the rest. A rig from key poses (route D) is repaired in `FOLDER/poses/marks.json`, and `HELPER poses solve` again.

| Fault | How it looks | The repair |
|---|---|---|
| The whole body looks the other way, or lies beside the animal | Head where the tail is; "the whole body" in the list | Cut again with a sharper first frame (`footage cut --first`) and make the rig again. One end of the animal was taken for the other |
| Legs cross, or go through each other | From the front an X; from the side you see nothing | `repair` alone does most of it. What stays: both paws marked on these frames. Mostly left and right were swapped |
| A leg goes into the belly | It ends in the body | Mark paw, wrist or hock, and elbow or knee |
| A front leg lies back along the belly | The body hides it, or the whole body is tilted the wrong way: from behind, an animal that climbs looks like one that stands | First the body: tail_base, nose, both ears and both front paws. Then the paw, the wrist and the elbow where they are likely to be, with 0.3 as the third number |
| A foot slides, floats or sinks in | It moves while the video shows it standing | `"stands"` on the first and the last frame on which it carries, and the paw marked on both. From the video, not from the rig |
| A foot stands on its tip or its heel | The sole is not flat | The front end of the paw, and `"stands"` |
| A wrist or a hock breaks at a right angle | A corner instead of a curve | Mark the wrist or the hock itself, and the paw, on two or three of these frames. In a run they do fold: compare with the video first. If every wrist has a corner, it is the skin: a new body (route B) has soft wide weights |
| The head looks elsewhere | Compare the line from eye to nose with the video | Nose, both ears and an eye, every second frame while it turns |
| The head lies over to a side | The line between the ears is tilted, in the video it is not | The same, and `"also": {"level_head": true}` |
| The chest or the hips are turned or twisted | Shoulders and hips look different ways than in the video | Nose, tail_base and three paws on the frame, `"also": {"whole": true}` |
| It trembles | Feet or head shiver while it stands | `"also": {"still": [[118, 137]]}` where it hardly moves. Marks that jump by some pixels from frame to frame do the same harm: fewer, better ones |
| The head or a paw is right in the list, but wrong in your eyes | The doctor measures, you see | Your eyes win. Mark it |
| Spikes, torn skin | Thin blades at a joint | The pose of the joint above it first. Then the mesh: rebuild that place, or a new body |

What we learned the hard way:
- **Fluid beats correct.** Do not smooth the whole shot to hide one bad frame: it gets stiff, and people see that first. Repair the frames, leave the rest as it came from the video.
- **The motion of ActionMesh is good where its mesh is whole.** Do not replace it, repair it.
- **Weight.** Where three feet stand, the centre of gravity is over them. In a run or a leap it is ahead of them, and that is right.
- **Left and right.** Follow one leg through ten frames before you name it. Say it aloud: the animal's left. In a view from its right side, the far legs are the left ones.
- **Never set keys in Maya** to hide a fault. The next build loses them.

## On the picture, frame by frame
After the repairs the rig lies some pixels beside the animal: a hoof here, the belly there. When the person wants it as tight as a roto, for paint or for effects on the footage, two more steps do it (`tools/roto.py`, rigs that are locked to a video, tested on animals with four legs):
```
HELPER roto rig --project P --folder FOLDER             # 1. before Maya, about 4 s per frame. A new cut-out at the full size of the video, then the joints and the shape of the body go onto it. The old files stay in P/before_roto
HELPER build P --name zebra --quads 16000               # 2. more quads than usual, so that a hoof has enough of them
HELPER roto shapes --project P --folder FOLDER          # 3. what is still open between the skin in Maya and the picture: one small shape for every frame
HELPER build P --shapes                                 # 4. puts them under the skin of the rig that is open, paints it again, and saves a scene of its own (_matched_rig.mb)
```
- **Only when the motion is right.** This step lays the rig onto the picture. It does not see that two legs are swapped, it fits the wrong leg very well. The doctor first.
- It takes the original video when that is larger than the frames of the cut (`clip.json` knows where it is), and an empty background when the camera stands still or turns in place. When the camera travels, the cut-out stays as it was.
- An animal with a pattern (stripes, spots, patches): the pattern is followed from frame to frame, so that it does not swim on the skin. Plain fur: the log says so, and the outline alone counts.
- LOOK at the rig from the sides that the camera did not see, once with `Main.rotoShapes` at 1 and once at 0. The shapes know only one camera. Lumps on the far side? Turn them down there, or leave them off.
- `Main.rotoShapes` is the switch: 1 lies on the picture, 0 is the rig alone. When the person animates something new, the shapes belong to the old motion: set it to 0 for these frames.
- "WARNING: that is not better than before" means that nothing was changed. Say so.

## Rebuild a mesh
ActionMesh melts what is small, dark or blurred: a face, jaws, paws. No program sees that a face is wrong. You do. `samples/rebuild_spider_front.py` is a whole example: a torn tarantula gets a shield, jaws with fangs and feelers, in 30 seconds, and keeps its own legs and abdomen.

1. **Look first.** Open `mesh_from_all_sides.jpg` and the sharpest frames of the clip. Write down what is good (keep it), what is torn (cut it off), and what should be there. Look at pictures of the real animal if you may: how many parts, how large against the body, where they sit.
2. **Keep the good parts.** They came from the video, and they already move. `Field.mesh()` in `tools/solid.py` turns the mesh into a distance on a grid, `cut()` takes the torn part off.
3. **Model the new part** from `ball()` and `tube()`, joined with `join()`: the third number is how soft the edge is. Take every size and place from the joints (`izanagi.solver detect` writes `skeleton.json`), not from fixed numbers, and do left and right with the same line of code. `skin()` makes the mesh.
   ```python
   import sys; sys.path[:0] = ["tools", "scripts"]
   from mesh import draw, load, sides, write_obj
   from solid import Field, cut, join
   V, F = load("FOLDER/animated.glb")
   size = (V.max(0) - V.min(0)).max()
   f = Field(V.min(0) - .05 * size, V.max(0) + .05 * size, size / 260)
   S = f.mesh(V, F)                                              # below zero is inside
   S = cut(S, -f.ball(torn, (r, r, r)), .01 * size)               # the torn place goes
   S = join(S, f.tube(neck, nose, r0, r1), .02 * size)            # the new part comes
   X, G = f.skin(S)
   write_obj(X, G, "yours.obj"); draw(X, G, sides(X), "yours.jpg")
   ```
   Or sculpt in Blender or Maya. The mesh stays in its place and at its size; the number of points may change.
4. **Look again, from the front, both sides and above, after every change.** Expect ten rounds or more. Compare with the frame of the clip. Closed skin, no holes, no thin blades, the right number of legs.
5. **Give it the motion** with `mesh.py use`. It writes `repaired.npz` next to `animated.glb`: leave the name, the window in Maya looks for it. Where the skin is the old one, it moves exactly like before. A new part goes with the skin it sits on; when that skin was torn, it wavers. Then write the numbers of the points that are one hard piece into a text file (`--stiff`). Look at five frames, not only at the first.
6. **Keep it**: `python tools/body.py --keep FOLDER/repaired.npz --name tarantula --type spider`. The next one of its kind needs no agent.

## Other ways to repair
- `tools/pins.py` has more to say than `repair`: joints that keep their motion, a horizon, a clean swing between two good frames. Its first lines explain it. Then `python -m izanagi.solver match --project P`.
- The joints are off: edit the positions in `P/skeleton.json`, then (step 4 without the search for the skeleton)
```
python -m izanagi.solver bind --project P
python tools/match_footage.py --project P --camera FOLDER/cam.npz --masks FOLDER/masks.npy --frames "FOLDER/frames/f_%04d.png"
python -m izanagi.solver match --project P
```

## Please
- Read the last lines of every log. They say how well the outline is covered, and warn when something does not agree.
- Never say that a rig is good because the program finished, or because the doctor finds nothing. `HELPER build` writes `in_maya.jpg`: eight moments, the video, the rig on it, and the rig from its front, its side and above. Look for feet that slide or go through the ground, wrists and hocks at a right angle, a body that is turned another way than in the video, a head that looks elsewhere, legs that cross, thin spikes of skin. Correct, build again.
- The controls follow the solver to about half a centimetre on average, and to some centimetres where the skin folds most. So what is wrong in Maya is wrong in the project: correct it there, not with keys in Maya.
- Ask before you upload somebody's footage to a website, and before you send a picture to a paid service.
- Do not touch the scene that is open in Maya: it belongs to the person. Work in a new one, and save under a new name.
- The licences are at the end of `MANUAL.md`. ActionMesh V2 and SuperAnimal are not for paid work.
