# IZANAGI 0.20.1: the manual

Developed by Karim El Hannouti, [karimelhannouti.com](https://karimelhannouti.com). The short version is in `README.md`.

Real footage > ActionMesh V2 (animated mesh) > IZANAGI (joints, skin weights, motion) > Advanced Skeleton (control rig), in Maya.

## Install (Maya 2023 or later)
1. Unzip the folder, and put it anywhere you like. After you move it, drag `install.py` into Maya once more.
2. Drag `install.py` into a Maya viewport. A shelf button and the window appear.
3. Press **Get IZANAGI ready** once. It downloads its libraries and three AI models (about 3 GB to download, 2 GB on disk) into your Maya user folder; Maya's own Python is not touched.

## Use
The window has five steps. The gold button is always the next one to press.
1. **Video**: choose it and press **Cut it out**. Look at the picture: the whole animal, in every frame, and nothing else.
2. **Mesh**: the website of ActionMesh V2 makes the moving mesh. The window opens it, shows you the file to give it, and takes the result. Then it shows you the mesh from four sides: **look at the face**. If it is torn, or the whole body is bad, press **No, repair it**: IZANAGI gives your animal a new body, or closes a small hole (see "Repair the mesh").
3. **Rig**: **Make my rig**. A new scene, the skeleton, the skin, the motion, the lock to your video, the texture and the Advanced Skeleton rig, without stopping. Your own installation of Advanced Skeleton is used; IZANAGI contains none of it.
4. **Check**: play it. If something jumps or sits in the wrong place, press **Fix it for me** (four-legged animals), or **Fix it by hand**.
5. **Skin**: try the rig, let an AI paint a sharper texture if you want one, and **teach IZANAGI** (see below).

An AI agent can run all of this too: press **Work with an AI agent** at the bottom of the window, and paste the mission into your agent. `START_WITH_AN_AGENT.md` explains it on one page. You do not need one.

**All the options**, at the bottom, opens the full window. Everything below is about that one, unless it says otherwise.

To try it without a video: **I already have a moving mesh (.glb)** and `samples/bear_actionmesh.glb`. For `samples/dog_actionmesh.glb`, set "Action starts at" to 11 and the height to 58 in the full window. Both were made by ActionMesh V2 from real footage.

Or step by step: **Detect skeleton**, move, add, delete or rename the guides, then **Build with Advanced Skeleton**. Joints ending in `_end` carry no weights. Four-legged animals, humans, birds and snakes get Advanced Skeleton. For extra legs and other creatures, use **Build the IZANAGI rig**.

What the automatic steps do:
- **Joints** go where a rigger puts them: the spine just below the back, the shoulder behind the front of the chest, the hip under the base of the tail, knee and wrist towards the front of the leg, elbow and hock towards the back. A human gets its spine in the back third of the trunk. A bird with folded wings gets its wing joints folded along the body.
- **Skin**: the rig is bent into twelve extreme poses, and weights are relaxed only where the skin tears. Bends keep their volume, and a delta mush takes out the creases: **smoothSkin** on `Main` turns it down for speed. Dinosaurs also get a firm trunk: ribs and belly follow the spine, and an arm or a thigh takes along only its own flesh. The haunch turns with the thigh and fades into back, flank and tail; the body between the legs stays with the hips, so nothing is stretched from one leg to the other in a run.
- **Neutral pose and pre-roll**: a person stands in a T-pose, an animal on its four legs, a snake lies straight. 20 frames of pre-roll (field **Pre-roll**) go from there into the first frame of the shot, for cloth, fur or a clean bind.
- **Clean mesh**: a new mesh, all quads, with loops around the limbs, neck and tail (10,000 faces by default; 0 keeps the triangles). Maya's own Retopologize draws it in about twenty seconds, from a lighter copy of the mesh; when that fails, or in a Maya without it, Instant Meshes does. Skin weights come over by themselves and the motion stays the same. Eyes and mouth get no modelled loops, and left and right are not mirrored. UVs are unfolded and laid out for you; a part that Maya's unfold crushes is unfolded again.
- **Feet** that stand on the ground are flat, at ground height and still. A palm that the model holds above the ground comes down to it. **Hooves**: a horse whose model stands on the tips of its hooves gets them turned flat, in the neutral pose and in every step.
- **Clean-up**: the paths of the body and the feet are freed from frame-to-frame shake, hocks and wrists turn calmly over a foot that stands, the legs are solved again on those paths, and the pole vectors of knees and elbows travel calmly, so a knee does not pop when a leg goes nearly straight. Feet on the ground stay put.
- **Impossible turns** in the source motion (a wrist or a tail that flips over in a single frame) are spread over the frames around them. The log says how many.
- **Rotation orders**: every control gets the order that keeps it furthest from gimbal lock in this shot; the limbs' own keep Advanced Skeleton's where it needs them.
- **Keys**: only the ones the motion needs stay, on normal, editable curves.

Controls follow the measured body: rings on neck, head, spine and tail, boxes on hips, chest and head, four-way arrows at the shoulders, cages on the paws, triangles for the knees and elbows, one ring on the ground. Left is blue, right is red. The paw cages lie flat when the paw is on the ground.

## Tweaking the motion
Edit the keys directly, or use the empty animation layer **tweaks**: key on it as on any layer; mute or delete it and the original is back.

- **Rotation order**: select controls, choose an order, **Set on selected**. Their keys are converted, the motion stays the same.
- **Fewer keys** thins out the motion further.
- **izanagi_selections** in the Outliner holds a set for the body and for each leg.
- The skin is on the display layer **izanagi_skin**, shown as reference so that it is never picked by accident.
- **Audit rig** tests the finished rig: loops, tweak layer, rotation orders, controls, global scale, skin, names, speed.

## Repair the mesh
**By itself**, before Maya draws the clean mesh, measured on your video:
- a trunk that is too fat or too thin gets the thickness it has in the video;
- a tail that is far too long or too short gets its length;
- the legs of a spider that are too short get theirs;
- hands on the belly and feet side by side, which ActionMesh melts into one skin, are cut free and the holes closed.

**A new body**: the best fix for a bad mesh. A melted face, a lumpy body, stumps for paws: patched, it stays a patched bad mesh. So IZANAGI throws the mesh away and keeps only its **motion**. Step 2 shows the mesh from four sides; press **No, repair it**, then **Give it a new body**, and pick a good animal of the same kind. Every bone of it is turned to where the same bone of yours pointed, frame after frame, and its feet go where the old feet were. Nothing is bent or melted, it moves on its own skin weights. When there is a video, the old mesh is locked to it first, because its shape comes from it, and the new body is put on after that. It takes a few minutes the first time and seconds for a second try with another body.
- **The shelf** comes with a dog, a cat, a horse, a bear, a lizard, a duck, a raptor, a person and a tarantula.
- **Use a 360 video of it**: optional, if you have one or can make one. The camera goes around the animal, which stands still and stays whole in the picture; an AI video of the same character will do. IZANAGI cuts it out, picks the picture that shows the face and all four legs, and makes `for_actionmesh_360.mp4` of it. ActionMesh V2 turns that into a clean mesh. IZANAGI takes the hard flakes off its fur, keeps the locks, finds out where the camera was on every frame, and later paints the skin from all of them. The same character in two AI videos is never built quite the same: the body gets the length of trunk, neck, legs and tail that it has in your shot, or it would not cover the picture. Its rig has 30,000 quads instead of 10,000, unless you ask for another number. The fur is part of the mesh: it is a shape, not hair.
- **Use my own 3D model**: any clean model (.glb) of the same kind of animal, standing or walking, turned and sized however it is. Yours, one that you bought, or one that an AI made from a photo. When you like the result, it stays on the shelf.
- **Let an AI agent rebuild it** copies a mission. Paste it into Claude Code, Codex, or any other agent on your computer that can run programs and look at pictures. When it is done, **Back to the picture** shows the new mesh. It gave the best mesh so far: it keeps what is good, models what is torn, and looks at it from all sides, which no button can do. `samples/rebuild_spider_front.py` is what one wrote for the tarantula.
- **No model at hand? Make one from a picture.** Take a picture where your animal is seen from the side or half from the front, with all its legs apart: `first_frame.png` in the folder next to your video often is one. Then:
  1. Open https://huggingface.co/spaces/microsoft/TRELLIS.2 (free, a few tries a day; an account at Hugging Face gives more).
  2. Drop the picture in, press **Generate**, turn the result with the mouse: four legs, two ears, a face?
  3. Extract the GLB, download it, and give it to IZANAGI with **Use my own 3D model**.

  A dog's head came out well. A spider seen from the front came out with its legs melted together. Look at it before you use it.
  Hunyuan3D by Tencent does the same, and some shots of our first films were made with it. Its licence leaves out the European Union, the United Kingdom and South Korea, so from there take TRELLIS.2 (MIT licence).
- **Keep this body for the next video** (step 5) puts the body of a rig that you like on the shelf. That is how the shelf grows: one good chicken, and every chicken after it has a body.
- The shape is that of the new body, with the proportions of the animal in your video: a lean dog runs where a fluffy one ran. Take a body that looks like yours. Both have to be the same kind of animal, with the same number of legs.
- **The motion stays the one of ActionMesh** (animals on four legs). Nothing is smoothed and no foot is put elsewhere, so what the mesh did well stays, and what it did wrong stays too: put that right on the controls. Where ActionMesh made a leg shorter for a moment, the leg keeps its length and the elbow bends a little more. Allow three to six minutes.

**With one click**: a small hole or a stump, on a mesh that is good otherwise. It is closed skin like the rest, so no program can tell it from a real one, and somebody has to point at it. Press **Close a small hole**, click on the side where you see it, and click on the **torn place**. IZANAGI takes the crumpled skin away and lays a smooth one from edge to edge, in about three seconds. A stump goes down to its root; a leg is never taken. Click again on what is still torn, **Undo** takes a click back. **It is whole, go on** gives the new skin the motion of the old one.

**A seam or a hollow**, as if the animal wore a T-shirt: `python tools/mesh.py smooth` takes it away in seconds and leaves the rest of the shape. An AI agent does that for you.

The new skin is smooth: a mouth, eyes or jaws that were never there do not appear. For a whole face, take a new body.

**By your own hand**: **I repair it myself** writes `mesh_to_repair.obj`. Sculpt it in ZBrush or Maya, leave it in its place and at its size, and give it back. The number of points may change. Where you changed nothing, the motion is exactly the same; a piece that is new, a tooth or a horn, goes with what it sits on.

**With a model that is not a known kind of animal** (All the options: **Use a clean model**): a 3D model of the same creature in the pose of `first_frame.png`. IZANAGI turns it, sizes it, bends it onto the old mesh and gives it the motion, in about half a minute. For everything with a known skeleton, a new body is better: it is not bent.

When the **motion** is bad too (legs that melt together or vanish), a new shape does not save it. Then give ActionMesh V2 a clean model together with the video ("Video + 3D"): it does not have to guess the body any more, and moves it better.

From a terminal: `python tools/body.py --mesh animated.glb --clean dog.glb`, `python tools/mesh.py look|heal|smooth|save|use|fit|part --mesh animated.glb`.

## Teach it: the more rigs you approve, the closer the next one starts
IZANAGI starts with its own rules. Every rig you approve or feed is a lesson, and the next rig starts from what the lessons say.
- **Correct a rig**: its motion with pins (step 4) or with keys on the controls. For its joints, press **Move the joints**, drag the joints to where you want them (the ones below stay where they are) and press **Make the rig again**. Paint its weights on the finished rig.
- **This rig is right**: IZANAGI compares your joints, your weights and your motion with what it made by itself, and remembers the difference. A rig you did not touch is a lesson too: it says that nothing had to change. Approve the same rig again and the new lesson replaces the old one.
- **Feed it a rig I made before**: select the skinned mesh, or the group, of any finished rig: made by hand, with another auto-rigger, with any joint names. IZANAGI finds its own joints in that mesh, looks up which of yours are the same ones, and learns from the difference, in the joints and in the skin. A body it does not recognise is refused.
- **What it learns**: where each joint belongs, along the bone, up and sideways, measured in bone lengths, so a lesson from a dog helps with a horse. And how soft the skin is at each joint, and where the border lies. How it moves: every joint's bend away from the neutral pose, next to how fast it turns, which feet stand, how fast the body goes and from where the camera looks. Left teaches right. Animals learn most from their own kind: a dog hardly changes how a person is rigged.
- **One lesson** already copies your habit to a body that looks alike. From three rigs of one kind on, IZANAGI checks each one against what the others say. If they contradict each other, it leaves the joints where its own rules put them. **What has it learned?** in the full window shows those numbers, and **Forget the last one** takes a lesson back.
- **A habit, not a repair**: a head that lost its way in one clip says nothing about the next clip, and copying that repair would do harm. So a correction of the motion is used only when it comes back in at least two clips of the same kind of body, and only on the parts where those clips agree: always the head a bit higher, always the shoulders wider. Feet that stand stay where they are, and the footage has the last word: what would leave the outline is held back. Humans, four-legged animals, birds, dinosaurs and spiders; not snakes and octopuses.
- **Everything stays on your computer**, in `izanagi/lessons` in your Maya user folder. Nothing is sent anywhere. Copy that folder to another computer to take the lessons along.

It does not learn controls or faces, it does not make up motion that is not in the video, and it cannot invent a joint that IZANAGI does not make. So far it was tested with corrections that were made on purpose, on ten different four-legged rigs: joints that were 1.6 % of the size off came to about 0.3 % after four rigs. Habits in the motion, tested the same way, came from 3.4 degrees off to about 1 after eight clips and 2.3 after two. Repairs of single clips, taken from four shots with four different animals, were not copied. How fast it learns your own taste depends on how consistent you are.

## Pins: drag it to where it belongs
For the few places where the automatic result is off: a knee that jumps, a head that leans, a paw beside its paw. The rig must be locked to its footage (next part), and the libraries must be there (**Get IZANAGI ready**).

1. **Find the frames that need a look** compares the rig with the footage on every frame and lists the worst places. Click a line to go there.
2. **Pin tool**: press on the rig, drag to where that spot is in the footage, let go. The gold ring is where it has to be, the small white one where it is. Drag a ring again to correct it, on this frame or on another one. **See the footage through the rig** makes the rig half transparent, so that you see where the spot really is.
3. **Follow it through the video**: from the frames you set, the pin follows its spot by itself, until it is hidden or blurred. Two or three frames set by hand are usually enough. Dark gold rings are the followed ones; drag one to correct it.
4. **Solve the pins**: about a minute. The same rig gets the new motion. Skin, UVs, texture, rotation orders and your keys on the tweak layer stay; keys changed below the tweak layer are replaced.

Only the leg, arm, or neck and head with a pin moves, and only around the frames with pins. Tick **The whole body may move** if the trunk is off too. **This foot stands here** keeps a foot on the ground, still, for the frames marked on the time slider (Shift + drag). **Nothing moves here** does that for the whole animal. **The head stays level** stops a head from leaning to one side: a head needs two or three pins (eye, nostril, snout), because one alone does not say how it is turned.
Remove all pins and solve again: the motion from before is back. Pins are in `pins.json` in the project folder.

**Following with TAPNext++**: a point tracker by Google DeepMind (2.5 GB to download, 1 GB stays). It comes with **Get IZANAGI ready**; if it is not there, IZANAGI offers to download it the first time you follow a pin. It keeps hold of a spot through blur and turns where the simple follower stops, and finds it again after it was hidden. It runs on your graphics card through DirectX (Windows): 36 seconds for three pins on a clip of 126 frames, on a laptop with an RTX 4060. Without a card that can do it, IZANAGI's own simple follower is used; `track.py --slow` runs the network on the processor, which took twelve minutes there. Say no and the simple follower is used.

**Fix it for me** (in the simple window; **Fix it by itself** in the full one): an AI that knows four-legged animals, SuperAnimal-Quadruped, finds the hooves or paws, the joints of the legs and the head in every frame of your video. IZANAGI compares that with the rig, and a leg that is off is solved again along what the AI sees, inside the outline of the animal. It takes one to three minutes. What it does not touch:
- a leg that already agrees with the AI, and a head as long as most of the face agrees;
- frames in which the animal lies or rolls: the AI learned from animals that stand and walk;
- a leg that the AI is not sure of most of the time. It learned mostly from mammals: on the lizard it knows the front legs, not the back ones.

It does not look at the trunk or the tail, and it is not for people, birds and snakes. Pins that you set by hand count more. **Undo all fixes** brings the motion from before back.

Measured on the horse of the film: its right back hock trembled in frames 60 to 90, by 2.7 cm from frame to frame on average; 0.5 cm afterwards, as little as with a correction by hand. The rig came closer to the outline as well (3.3 to 2.9 pixels on average). On the cat, which was good already, the legs got a little calmer and the outline a little less exact (2.2 to 2.5 pixels).

A test on the horse of the film: its right back hock trembled by up to 2.9% of the size from one frame to the next. One pin, set on three frames and followed on 29 more, brought that to 0.5%, as good as the correction made by hand.

## Stick to the footage
ActionMesh gives the motion, not the place in the shot. The part **From your footage** of the window adds it:
1. The libraries for it (opencv, onnxruntime and torch, about 1 GB on disk; no graphics card needed) come with **Get IZANAGI ready**, or with the orange button of this part.
2. Pick the video, then **Cut out the animal and solve the camera**. It makes a folder next to the video. Look at `check_every_frame.jpg`: every frame must show the whole animal and nothing else. The cut-out takes 3 to 6 seconds a frame. Is there ground between the legs on some frames, or a leaf? `python tools/footage.py fix FOLDER --again 58-64:left,top,right,bottom` repairs only those, in seconds.
3. Give `for_actionmesh.mp4` to ActionMesh V2. It is written as H.264 when ffmpeg is installed; without ffmpeg some browsers show it as a black picture. Its "Video + 3D" mode with a clean model posed like `first_frame.png` gives the best mesh. Save the result in that folder as `animated.glb`.
4. **Do it all**. The rig is moved until it covers the animal in every frame, about 10 to 15 s of computing per frame, and the shot camera comes in with the footage behind the rig.

The camera solve is for a camera that stands still, turns in place, or travels over ground that shows some detail (stones, grass, paving): then the ground itself, its tilt and its bumps are solved too. A camera that hardly moves tells little about that tilt; the log says how sure it is, and an unsure one is not used. When that fails, track the shot in your matchmove software and save `cam.npz` in the folder: R (n,3,3), t (n,3), f in pixels, with x_camera = R x + t, x right, y down, z forward; add level=1 when y is up and the ground lies at 0.
How much the camera looks down is found from the clip itself: over a run or a walk, the lowest foot keeps coming back to one floor. The animal may leave its feet too: a dog that rolls on its back lies on that floor. If the floor still looks tilted from the side, type the angle in **Camera looks down**.
**Snakes** go their own way: the middle line of the body is read from the cut-out on every frame and laid on the ground, and the spine of the rig follows it. No animated mesh is needed, only a model of the snake lying on its belly. A head that is held up is recognised, because the body keeps its length. The camera must know the ground: a travelling camera does.

**Spiders and insects** have a tracker of their own, for a camera that stands still and looks down on them. Every leg is followed by itself, through its marks, its tip and the outline, and Depth Anything V2 says how high above the ground each part is. The lens and the angle of the camera come out of the clip. A foot that stands stays put, no leg goes through the ground, and legs that are too short in the model get the length they have in the footage. About 5 minutes for 100 frames. With a moving camera they go the way of the other animals, and that is less exact.

**Everything together** (animals on four legs; nothing to press): every tool sees something else, and each of them is wrong somewhere. ActionMesh knows how the joints move, but not how the animal lies in your picture. The outline is exact, but does not say which leg is which. SuperAnimal knows the paws and the nose, but guesses when the animal rolls over. TAPNext++ follows the skin, Depth Anything says what is in front, and a paw that stands does not slide. The last part of the lock to your video takes all of it at once and looks for the one motion that fits. It also puts right the proportions that ActionMesh guessed from a single picture.
- The log says at the end how much of the cut-out is covered, before and after, and how straight every leg is against ActionMesh.
- It needs the three networks of **Get IZANAGI ready**. If one is missing, the window asks before it starts. From a terminal it stops and says which one; `--without track` goes on without it, and the result is weaker.
- For paid work, SuperAnimal is not allowed (see Licences): `--without animal` leaves this part out, and the outline does it alone, as in earlier versions.
- People, birds, dinosaurs, spiders and snakes do not go through this step. They have their own ways, described below.

**How far everything is** (Depth Anything V2, for every animal except snakes and birds' tails; nothing to press): an outline does not say whether an animal comes or goes, or whether its tail points at the camera or away from it. The depth of the picture does. It is a referee: it speaks only where it clearly disagrees with the outline, so a rig that was right stays the same. **Get IZANAGI ready** downloads it with the rest. If you come from an earlier version, your first rig from a video downloads it, once (100 MB, from GitHub); without internet it goes on without it.
- **Which way the animal faces**: tested on six clips (raptor, horse, lizard, dog, cat, duck) whose heading was turned wrong on purpose. Turned by 60 degrees, the outline alone left them 30 degrees off on average, with the depth 9. Turned right round, the outline alone never found back; with the depth five of the six did, not the duck. The right headings stayed as they were.
- **Which side the tail is on**: a raptor's tail that was mirrored on purpose was 50% of the body away from its place; 13% afterwards. Not for a tail that hangs (a horse), where the network was wrong, nor for a short one.
- **Legs that cross** are not its work: on the clips we have, the legs were in the right order already (**Legs from every side**, below), and following the network there made good rigs worse.
- `--no-depth` in the terminal turns it off. It takes about a second and a half per frame without a graphics card.

Seven things are read from the picture itself during this step:
- **From how high the camera looks**: ActionMesh gives an animal that stands upright; when the footage looks down on it, that angle is searched first, by comparing outlines, and the animal is placed by the size of its trunk. In a quick turn ActionMesh can turn the animal too early or too late: where the outline clearly says so, the heading is put right, and the log names the frames.
- **Length of the tail**: a tail that points away from the camera gives nothing away, and the model's can come out far too long. Where the tail lies across the picture, its length is measured. If the model is more than about a quarter off, its tail is changed and the rig is made again, with your guides where you put them. `--no-proportions` turns it off.
- **Stance** (four-legged animals): one camera shows where a paw is in the picture, not how far away it is, so a leg can match the shot and still cross in front of the other one when seen from the side. Every planted paw is put where the line of sight meets the ground, and the trunk and legs are fitted to the outline once more around it. It adds about a second per frame; `--no-stance` in the terminal turns it off.
- **Legs from every side** (animals with their legs under the body): one camera cannot tell how far a leg reaches sideways, so a leg that matched the shot could still cross or splay in a 360 view. Each leg is now one row of hinges under its hip or shoulder, as in the real animal, with one small lean in or out, fitted to the outline together with the trunk. The centre of gravity is kept over the feet that stand. `--no-hinges` turns it off.
- **Foot pins** (optional, for the hardest shots): a file `pins.json` next to the cut-out says where hooves or paws are in the picture, `{"L_front_paw": {"12": [640, 512]}}`, frames counted from 1. A pin every few frames is enough; it settles which leg is which when they cross.
- **Thickness of the trunk**: measured against the outline over the whole clip; a model that is clearly too fat or too thin is corrected, and the skeleton and weights stay.
- **Steps**: a small step hidden inside one long stand is found, and the foot is planted twice. The other way round, a foot that comes back to the very same spot within a second, with the animal's outline there all along, never left it: it stays planted.
- **Tail**: the middle line of the tail in the cut-out drives the tail joints, frame by frame. Where the tail is hidden behind the body, it goes smoothly from one clear frame to the next. Birds are skipped; `--no-tail` in the terminal turns it off.

Read the last lines of the log: they say how well the outline is covered, and warn when the ground and the picture do not agree. The same steps run from a terminal: `python tools/footage.py`.

**Marks, for the hardest shots** (`tools/pins.py --marks`, from a terminal): the same solver as the pins of the window, with everything it can do. When an animal comes at the camera, its outline does not say which leg is in front or where the face looks. A text file with a few points does: eyes, nostrils, knees, feet, the line of the tail, the row of the horizon, and the frames in which each foot stands. Knees stay in line with hip and foot, and a head can be told to stay level. **The marks correct, ActionMesh leads**: with `trust`, chest, belly, back and arms hold on to the motion of the animated mesh, which knows the body in depth, and the marks only bend it as far as the picture asks. `steady` lets those corrections come and go slowly, so nothing wobbles, and `still` names the frames in which the animal stands. `natural`, `even` and `balance` help where there is no good mesh to trust. The motion is solved again through all of them, smooth in between; frames outside of the marked range stay as they were. Then run `python -m izanagi.solver match --project P` and build the rig again. **Legs never cross**: each leg of a pair stays on its own side of the body, one swings past the other without going through it, and a knee stays lower than its hip (`apart`, on unless you set it to 0). Where most of the motion is good already, `keep` holds it and only the rest is solved: the lizard kept its whole body and got a new neck, head and one hind foot. The raptor that charges the camera needed marks on 64 of its 138 frames, the lizard on 32 of 85; `samples/marks_raptor.json` and `samples/marks_lizard.json` show the format. `fixed` names joints that must not move at all while legs or a head are solved again, and `still_joints` the ones that `still` holds. In the film, the hooves and hocks of the horse, the last steps of the raptor and the arms of the lizard were placed this way too, and the stand of the lizard was cleaned up by hand after it; those last steps are not a tool yet.

IZANAGI rig controls: `main`, `cog`, FK rings on every joint, IK for legs and arms (`fkIk` on the small white diamond), heel and pole controls.
FK and IK hold the same motion, so switching does not change the pose. The source motion is baked on both.

## As tight as a roto
For paint or effects on your footage, the skin has to lie on the picture on every frame. Your agent does it when you say *make it match the footage like a roto*, or you do it from a terminal (`tools/agent.py` finds the right Python by itself; P is the folder of the rig, FOLDER the one next to your video):
```
agent.py roto rig --project P --folder FOLDER         before Maya: joints and shape on a new cut-out, at the full size of your video
agent.py build P --name zebra --quads 16000           the rig in Maya
agent.py roto shapes --project P --folder FOLDER      after Maya: what is still open, one small shape for every frame
agent.py build P --shapes                             the shapes on the rig, saved as a scene of its own
```
`rotoShapes` on `Main` is the switch: 1 lies on the picture, 0 is the rig alone. The shapes come before the skin weights, so they move with the rig. They belong to the motion of your video: where you animate something new, turn them down. They come from one camera, so look at the other side too. Made for animals with four legs and a camera that stands or turns in place. With a camera that travels it works too, but the cut-out stays the old one and the result is less tight.

## Texture
Two ways, side by side; the buttons **Footage** and **AI** switch between them.

**From the footage** (tick "Texture: painted from the footage"): every frame paints the skin it sees, the light of the shot is evened out, and what no frame shows is mirrored or blended. Best when the clip shows the subject from several sides, like the dog and the cat. It looks poor when a side is never seen, or on faces.

**With an image model** (section 5, optional):
1. **Make the sheet** draws your mesh from all sides with the colours of the footage: `ai_sheet.png`. Six views for most bodies, seven for a long low one (lizard), nine for a raptor, and a snake laid out straight and cut in four lengths, so that it is not a thread in the middle of the picture.
2. With your own API key (Google or OpenAI), IZANAGI sends the sheet and paints the answer back on the UVs. Press **API key...** and type it there: Windows encrypts it for your user account; it is in no scene and no log. The provider bills you for each picture. A Google key on the free plan has no picture models: use way 3 then.
3. Without a key: give `ai_sheet.png` to Gemini or ChatGPT yourself with the text next to it, then **Load its answer...**. The picture must keep its 16:9 shape and the figures their places.

The inside of a leg, which the pictures hardly show, takes the colours of the outside of the same leg. A face with a muzzle is taken from its two profiles; a flat one (cat, human) from the front.

**Close-ups** (`tools/closeups.py`, from a terminal for now): a standing person is small on the sheet, so the face, the shoes and the hands come out soft. `sheet` draws them large on a second picture (for an animal: head and chest), `paint` lays the answer over the first one. Needs the AI texture first.

**Wishes** adds your own words ("older, grey muzzle"). **New colours** goes from the colours of the footage (0) to those of the picture (1). The sheet, and so an image of your subject, goes to that provider: check that you may send it.

## Getting the animated mesh
No NVIDIA card: use Meta's online demo, https://huggingface.co/spaces/facebook/ActionMeshV2. Sign in there first: without an account it stops a long clip (145 frames) with "Error". With an NVIDIA card: https://github.com/facebookresearch/ActionMeshV2

    python inference/video_to_4d.py --input video.mp4 --output out --low_vram

Run it on a cloud machine and load `out/animated.glb`, or fill in "Or run ActionMesh V2 here" in the window.
Cut the subject out first (alpha, or a plain background). Other tools work too, if they export one animated mesh as GLB.

## Animals and creatures
- Body types: quadruped, dinosaur (raptor, T. rex: two legs, small arms, long tail), bird (wings, neck, tail), biped, serpent (one long body: snake, eel, worm), spider (eight legs, or the six of an insect), octopus (soft arms around one body), and generic for anything else. `auto` picks one.
- A dinosaur is built on Advanced Skeleton's own dinosaur template: a rump above each leg, IK from the knee over the hock to the ankle, bending toes with roll and rock, and spline controls for the neck and the tail.
- Its rest pose stands with the feet beside each other: legs that cross in the clip are moved apart before Maya redraws the mesh, so two feet never melt into one. Hands that touch the belly in the mesh are cut free and the holes are closed.
- Legs under the body or out to the sides, as in a lizard, are both recognised.
- The front knee goes where the leg really bends: its height is read from the motion. Hoofed animals (horse, deer, cow) get their fetlocks above the hooves instead of paws.
- **Spider and insect**: three or four pairs of legs around one body, with the palps or feelers in front and the abdomen behind. Every leg has a coxa, femur, tibia, metatarsus and tarsus, with IK, pole vector and roll at the foot, as Advanced Skeleton builds the front leg of a cat. The pairs are called Front, Second, Third and Back (Front, Middle and Back for an insect), and each leg has its own quick selection.
- **Octopus**: a body, a head, a mantle, and eight arms of eight bones each (TentacleA in front to TentacleD behind), in FK with Advanced Skeleton's spline IK next to it. In the neutral pose the arms lie straight out like a star, whatever they did in the first frame. No eyes or siphon: a mesh made from video has no such parts.
- Extra pairs of legs get their own IK. Any other limb gets a chain of FK controls.
- A file with several animations: run the solver with `--clip Name`, or it uses the first one.
- Feathers and fur follow the closest bone. They get no joints of their own.

## What helps
- **A spider: film from above, with a camera that does not move.** All legs should be in the picture, visible and apart from each other on the first frame, about 45 degrees from above.
- **Sharp footage.** ActionMesh V2 works best without motion blur and with a sharp, clear edge around the character. Film with a fast shutter (1/500 s or faster), or ask your video model for a sharp picture without motion blur. A paw that is a smear in the picture is a lump in the mesh.
- The whole body in the picture, nothing in front of it, a plain background if you can choose. At least 16 frames.
- A longer shot, with turns, jumps, blur or somebody in front of the animal: ActionMesh V2 loses it there. An AI agent can go another way, with a clean body and marks on some frames: "key poses" in `AGENTS.md`. Animals on four legs only.
- A first frame with the limbs apart: the rig is bound in that pose.
- Limbs that bend in the clip. Joints that never bend are placed by proportion.
- If the body type is wrong, choose it in the menu. If small parts are missing, lower "Smallest part".

## From three sides
A rig can sit well on the picture while a leg swings out to the side: the camera of the video does not see that. So the solver holds the legs under the body and the head as upright as the animated mesh had it, and the check looks at every frame from the front, the side and the top. It lists legs that bend to the side, feet that go into the ground, and an animal that would fall over. **See it from three sides** opens the picture (`three_views.jpg` in the folder of the rig): the red dot is the centre of gravity, the green line runs around the feet that stand. In a run or a leap the dot belongs ahead of the feet, so there it counts for nothing.

## Limits
- No fingers, face or cloth joints. Loose clothes follow the body.
- Detected L/R depends on where the character faces. Set "Faces" if the sides are swapped.
- Building and solving pins are not undoable: delete the `_rig` group to remove a rig, remove the pins and solve again to go back.
- Hands and feet smeared by speed: where the picture does not show them, the limb goes from the clear pose before to the clear pose after on a smooth arc, and the middle of the smear, if it can be told from the background, guides the hand. A very fast whip of a few frames, of a hand or of the tail, can still be off: one or two keys fix it.
- The rig can only move what the model has. A bird modelled with closed wings has no wings to open: on those frames IZANAGI finds the head and the tail again by their looks, pins the rig to them and to the outline of the chest, and lets the wings go. For wings that open, start ActionMesh on a frame where they are open and clear of the body.
- Hands are one piece: no finger controls.
- The rest pose is a pose from the clip, made straight: hooves can point down in it, as the horse's do. Turn the foot control until the sole is flat before you animate from the rest pose.
- Advanced Skeleton: tested with version 6.580 in Maya 2027 on real footage of dogs and a bear, and on AI-generated clips of another dog, a cat, a duck, a human, a horse, a snake, a monitor lizard and a raptor. A tarantula walks on its rig as in the AI-generated clip it came from, filmed from above; from low down, ActionMesh V2 loses its legs. An octopus from a synthetic test gave a working rig, and was not tried on real footage, nor was its depth. Insects were only tried outside of Maya. One Advanced Skeleton rig per scene.
- ActionMesh V2 builds the mesh from the first frame only. Start on a sharp frame with the legs apart; frames before the action can be dropped with "Action starts at".

## Blender
Steps 1 to 4 run in plain Python 3.10 or later (`numpy`, `scipy`, `opencv-python-headless`, `torch`, `onnxruntime`), without Maya. To bring a solved project folder (`izanagi_animated`, `izanagi_repaired`, `izanagi_new_body` or `izanagi_poses`) into Blender 3.6 to 5.1, use `tools/blender_import.py`.

It imports the mesh, UVs, texture, skeleton, skin weights, animation, solved camera, background plate and optional roto shape keys, converting from Maya's Y-up centimetres to Blender's Z-up metres.

- **As an add-on:** open **Edit > Preferences > Add-ons > Install from Disk...**, pick `tools/blender_import.py`, and enable **IZANAGI Importer**. Then open **File > Import > IZANAGI Project** and choose the project folder (or `rig.json` / `standing.json` inside it).
- **From a terminal:**
  ```
  blender --background --python tools/blender_import.py -- --project FOLDER --out rig.blend
  ```
  Add `--ik` for IK, pole and heel control bones with an `fk_ik` switch driver, `--preroll N` to ease in from the neutral pose, `--rest-pose` to use `rig.json` instead of `standing.json`, or `--check` to verify the deformed mesh against the solver's check points.

## Licences
IZANAGI's own code and guides: PolyForm Noncommercial License 1.0.0, see `LICENSE.md`. The parts of others: `THIRD_PARTY_NOTICES.md`.

Where Maya's Retopologize does not draw the clean quads, Instant Meshes does (Wenzel Jakob, Marco Tarini, Daniele Panozzo, Olga Sorkine-Hornung), under a BSD licence: `tools/quadlib`.

ActionMesh V2 and what it includes are under Meta's FAIR Noncommercial Research License, and its background remover RMBG-1.4 has its own terms: check both before any paid work.
**Everything together** and **Fix it for me** use the weights of SuperAnimal-Quadruped (DeepLabCut, Mathis lab, EPFL), which are for research and other non-commercial use. TAPNext++ is Google DeepMind's, code and weights under the Apache 2.0 licence. Depth Anything V2 Small is under the Apache 2.0 licence. None of them is inside this folder: they are downloaded from their makers, by **Get IZANAGI ready** or when you say yes to the question.
The samples were made with ActionMesh V2 and stay under that licence (included).
Advanced Skeleton is free for private, non-commercial use only; work use needs a licence from animationstudios.com.au. IZANAGI contains none of its code.
