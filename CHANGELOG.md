# Changelog
IZANAGI is developed by Karim El Hannouti.

## 0.20.1, 30 December 2026
**Really clean quads.** The clean mesh was all quads, but its lines ran askew over the legs. Now Maya's own Retopologize draws it, from a closed copy of 40,000 triangles, in a process of its own. On ten bodies, from a snake to a spider, about a third of the irregular points are left, and the loops go around the limbs: the zebra has 10,000 quads instead of 16,000, and its edges lie 7 degrees off the axis of the legs instead of 14. It takes about twenty seconds. Instant Meshes still draws it where Retopologize fails.

**An animal that turns around.** A tiger walked along a wall, turned right round and walked back. The mesh of ActionMesh V2 turned less than the real tiger: it was 30 degrees off to one side at first and 15 to 20 to the other side at the end. IZANAGI saw that, and threw it away, because it did not see it clearly on every frame. One angle was kept for the whole clip, so the rig crouched and lifted its feet to fit into the picture.
- Five frames in a row that say it clearly are now enough, and the heading follows the turn.
- Left and right of the legs are now told by how the two lie to each other in the picture, and by the way each paw went from one picture to the next. Before, an animal that was still a little off its place could get its legs swapped where they cross. We swapped 264 pairs of legs on purpose, on four animals: 223 were put right, 199 before, and none was swapped by mistake, 29 before.
- A lock of a mane or a ruffled cheek on one side of the head is no limb any more. The tiger got three chains of joints in its face.
- `doctor.py` and `compare.mp4` showed a web between a tail and a leg that lie close together, and called it a torn skin, the worst fault of all. It was only in the picture, not in the rig.
- **A leg wrung like a cloth.** A paw that stands is turned until it lies flat. When it had been put on the picture far from flat, it was turned the long way round, by 137 degrees, and the leg above it got as thin as a stick. Now it goes the shortest way and never further than a leg can turn. And the paw lies on its sole already when the rig is put onto the video: the sole is measured on the mesh, and it may roll to the side as a cat's paw does. On the tiger no paw that stands is more than 20 degrees off any more, one was 95.
- **It goes where it looks.** From the side, a body that points a little towards the camera has the same outline as one that points a little away from it. The rig of the tiger walked like a crab, up to 46 degrees beside its own way. The way it goes has a say now: 26 degrees are left on the worst frame, 20 on most.
- The doctor finds a wrung leg by itself, on any animal, by how thick the leg is around its bone.
- **`compare.mp4` shows the real mesh.** The film and the pictures of the doctor were drawn with a light copy of the mesh that had holes in it, and a good rig looked broken. Now every triangle is drawn (`tools/drawing.py`).

**The right ground.** IZANAGI looks for the ground in the background when the camera travels. A rocky slope behind the animal passed for the ground, and the rig leaned on it.
- A ground that the background does not tell for sure, or that would mean that somebody held the camera askew, is no longer used. It is taken from under the feet of the animal, and the log says so.
- A ground that looks sure is held against the animal as well: when its outline fits clearly better on another one, that one is taken. In a shot made up for this, where the answer is known, the ground was 27 degrees off before and 2 now.

## 0.20.0, 30 December 2026
**As tight as a roto.** Until now the rig came close to the video, and hooves, belly or tail lay some pixels beside it. Two new steps put it on the picture, frame by frame (`tools/roto.py`, for rigs that are locked to a video, made for animals on four legs):
- `roto rig`, before Maya: the animal is cut out again at the full size of the video, against the empty place behind it. The joints and the shape of the body go onto that outline. Then the pattern of the coat is followed from frame to frame, so that the stripes of a zebra lie on the stripes. What the joints can do, the joints do.
- `roto shapes`, after Maya: what is still open becomes one small shape for every frame, under the skin weights, with one switch on `Main` (`rotoShapes`). At 0 it is the rig alone.
- Two animals so far, built and measured in Maya 2025. The first rig covered 86% of the zebra in its video, the matched one covers 96%, and 94% on the worst frame. A horse that turns on the spot went from 85% to 96%, and 92% on the worst frame. The outline lies about one pixel off, half of it closer and half of it further away.
- It takes about 18 minutes for six seconds in 1080p, the two builds in Maya included.
- It only changes the project when the result is better, and keeps the files from before in `before_roto`.
- The agent does both when somebody asks for it, see "On the picture, frame by frame" in `AGENTS.md`.
- A video of 1080p gets a texture of 4096 instead of 2048, and a plate that is larger than the camera's picture no longer stops `texture.py`.
- **The AI texture keeps stripes and spots in place.** On a skin with a pattern, every view of the new picture is pulled onto the pattern of the footage before it is painted on, so that the AI's stripes lie on the real ones. White stripes that run to the outline are no longer taken for background.
- The AI texture says it clearly when a Google key is on the free plan, which has no picture models, and what to do then.
- The licence: IZANAGI's own code and guides are under the PolyForm Noncommercial License 1.0.0 (`LICENSE.md`). The parts of others, each with its own licence, are in `THIRD_PARTY_NOTICES.md`.

## 0.19.3, 29 December 2026
**Everything together, always.** Until now each tool had its turn: the outline locked the rig to the video, and SuperAnimal, the depth and TAPNext++ only helped with repairs, if somebody asked for them. The outline alone folded the legs of a dog in full run to make it fit. Now, for animals on four legs, one step takes all of it at once (`tools/together.py`, part of "lock to the video"): how ActionMesh moved every joint, SuperAnimal, the outline with legs and paws, Depth Anything, TAPNext++ and the paws that stand on the ground.
- Every joint stays near the motion of ActionMesh unless the video says otherwise. Legs that ActionMesh melted fold only as far as a joint can.
- The proportions come from the whole video, not from the one picture that ActionMesh saw: trunk, neck, head, upper and lower legs.
- SuperAnimal and ActionMesh check each other: which leg is the left one, and which frames SuperAnimal only guesses, like a dog on its back.
- It is not a choice any more. If a network is missing, IZANAGI stops at once and says which one and how to get it. `--without track` goes on without it.
- The doctor sees a leg that was crumpled to fit into the picture: it holds every leg against the one of ActionMesh. And it knows that SuperAnimal has its own idea of where a knee is, and no longer calls that a fault.
- The lock to the video takes a good third less time: five seconds of a horse went from 26 to 15 minutes, from the mesh to the rig, on a computer with a graphics card that has nothing else to do.
- The rig in Maya stays on the video. A step at the end had moved the hooves of a horse by some 10 cm to where a rule wanted them, and the root of its tail lay 9 cm off: the rig in Maya covered 76% of the horse, now 82%.
- One ground for the whole shot. It was measured from the paws that stand; a dog that ran up to the camera and stopped there hung 40 cm above it at the start of the run. Now every touch counts: a paw of the run, the back of a dog that rolls. What is left of the heights goes into the way of the camera, and no paw is pulled away from its leg.
- SuperAnimal calls a knee "hock" now and then, or an elbow "wrist", for a whole second. The leg of ActionMesh says which joint such a mark is on, and it gets the right name.
- **A mesh that begins in the middle of a run.** One leg folded in the air, its hoof right next to another one: IZANAGI took the other hoof for it, and the rig stopped with an error (a zebra). The joints of the legs are now read on up to three frames where the animal stands, and carried back. An animal that begins on its four feet comes out as before.
- `joints.jpg` (new, or `bones.py --joints`): the joints in the mesh from four sides, one minute after the start of the rig. A joint that lies outside of the skin is named at once.
- `bones.jpg` (new, from the doctor or `bones.py`): the bones over the video, large, with the marks and a ruler. What is wrong with a leg is plain to see there.
- The length of the tail comes from the whole video too. A tail that pointed at the camera in the first picture stayed a third too short.
- The doctor sees a leg that sticks out to the side where the camera cannot see it, and `repair` can start such a leg again (`"reset"` in marks.json).
- `repair` no longer throws a good repair away because of one small new fault. It keeps it and names the fault.
- Every frame of the video is one whole frame in Maya. AI videos often run at 24.1 frames a second: in a scene with 24 the keys lay a little beside the frames, more and more towards the end.
- `mesh.py smooth` goes on from its own `smooth.obj`.
- The manual and the window say that Meta's website wants you to sign in for a long clip. Without it, it only says "Error".
- A cut-out that was stopped, for instance because the memory was full, goes on from where it was. And the helper says why something stopped.
- `poses.py look` shows the outline and the pixels: that is where the boxes of `footage.py fix` come from.
- Without a graphics card TAPNext++ now follows points of the skin too, fewer of them.
- The window asks once for a network that is missing, before the long step starts.
- Fixed: the film `compare.mp4` showed the right side of the animal as "the other side", always. An animal that walks with its right side to the camera was never seen from its left. Now it shows the side that your video hides, also when the animal turns, and it has three more views: straight from the front, from above, and from behind. Found by a tester, with a tiger.
- **The first marks set themselves.** For a long shot the agent had to mark nose, paws and joints by hand, on dozens of frames. Now SuperAnimal does it (`poses.py first`), keeps left and right in order, and says which paws stand. The agent only corrects. On a test shot the paws were within 2 to 4% of the size of the animal.
- **From video to motion without the website**, for animals on four legs: `poses.py first`, then `poses.py solve` with a body from the shelf. No mark by hand and nothing uploaded. The horse of the film, which turns in place: 83% overlap with the video, five minutes after the cut-out, on a computer without a graphics card.
- A body from the shelf that was made in the middle of a step is put on its four feet first. Before, a hoof that hung in the air there stood on its tip in your shot.
- Legs fold only as far as they can, and hocks and elbows only to their own side, also when marks pull at them (`repair`, pins).
- Left legs are blue and right legs are red in every picture, like the controls in Maya.
- **Fixed: key poses with a camera that stands still or only turns.** Its world was upside down for the solver, and the animal came out twisted. A horse that turns in place, marked by SuperAnimal alone, went from 35% to over 80% of overlap with the video.
- **Fixed: marks went to the wrong places of the body.** On a rig with ear joints the ear was looked for on the forehead, the eye on the muzzle, the root of the tail halfway up the tail, and the elbow behind the leg. Correct marks then pulled the animal out of place, in `poses` and in `repair`. Found by a new AI agent that got nothing but this folder and a clip of a dog. Marks for elbow, wrist, knee and hock now mean the middle of the joint, as a person points at it.
- Key poses work with an animal without a tail, like the bear of the shelf. It stopped with an error there.
- **Much faster next to other programs.** Threads that waited kept the processor busy. With one other program at work, one look of a network took 15 seconds; now it takes under one.
- **The doctor knows how an animal walks.** It holds the legs of the hidden side against those that the camera sees: a leg that carries weight while it is bent, steps that are much shorter than on the other side, and a body that walks sideways like a crab. In a gallop, a leap or a turn on the spot it keeps quiet.
- **Repair a cut-out in seconds.** Ground between the legs on seven frames, a leaf, a missing paw tip: `footage.py fix` looks again at only those frames, from the colours of the animal and of the ground. Before, the whole cut had to run again, a quarter of an hour. It also turns the clip round for ActionMesh.
- **Seams and hollows go in seconds.** ActionMesh can draw a dog as if it wore a T-shirt. `mesh.py smooth` takes that away around the places you point at and keeps toes and face.
- The picture `mesh_moves.jpg` counts the frames of your video, also when ActionMesh got the clip backwards.
- The cut-out says at the start how long it takes, and says so when the path of the camera could not be used.
- The cut-out no longer leaves a file of some 270 MB behind that nothing used.
- The agent looks at those views first, before it polishes what the camera sees.

## 0.19.2, 29 December 2026
**The agent does not keep you waiting.** It says at the start how long it takes, and offers to begin with 3 to 6 seconds of a long clip. After three rounds of repair, or an hour, it shows you the film, says what is left, builds the rig in Maya, and asks whether it should go on.
- You can ask for a result at any time, also while a solve is running. The film opens as a copy, and Maya builds from a copy. Before, an open film could make the running solve fail on Windows, and a build made the helper forget the solve.
- Every build is a new scene. Before, a second build replaced the first one, with the changes that you had saved in it.

**It works from any folder.**
- The mission to copy by hand (START_WITH_AN_AGENT.md) has no folders to fill in any more: the agent finds IZANAGI by itself, in Downloads, in Documents or on another drive. The button did that already.
- Folders with accents or another alphabet in their name, such as `C:/Users/José`: pictures are now read and saved there too. OpenCV on Windows cannot do that by itself.
- The helper of the agent finds a Maya that is not on the C: drive.
- The shelf button knows where IZANAGI is. After you move the folder, drag `install.py` into Maya once more.

## 0.19.1, 29 December 2026
- **A new beginner tutorial.** It shows both ways: with an AI agent, where you press one button and answer simple questions, and by hand, every click of the five steps. New in it: the box around your animal, the optional 360 video, the exact steps on the website of ActionMesh V2.
- Fixed: **Show me where** in the simple window stopped with an error instead of showing the list. It has been broken since 0.18.

## 0.19.0, 29 December 2026
- **Two videos can make one rig, if you want.** One is still enough. A 360 video of the animal gives its shape and its skin, your shot gives the motion. In the window: **Give it a new body**, then **Use a 360 video of it**. The body keeps the locks of its fur, takes the proportions it has in your shot, and is painted from all sides.
- **Key poses, for a shot that ActionMesh cannot read** (new, for AI agents, animals on four legs): long, with turns, jumps and blur, and somebody walking in front. Mark the nose and the paws on some frames, and `tools/poses.py` finds one motion through the whole shot, with TAPNext++, the outline and the paws that stand. `AGENTS.md` explains it.
- **Work with an AI agent: one button, one text.** The window copies a whole mission for Claude Code, Codex or another agent on your computer. The agent runs every tool with one command (`tools/agent.py`), chooses the way that fits your video, has the rig built in your open Maya, and gets pictures of it from the front, the side and above to judge its own work. It opens Maya by itself, and asks you only simple questions: is the mesh good, does it move like your video. `START_WITH_AN_AGENT.md` is the guide.
- **The doctor.** `tools/doctor.py` looks at a finished motion the way an animator does, on every frame and from the sides that no camera saw: legs that cross or go through each other or the belly, feet that slide, float, sink or stand on their tip, broken wrists and hocks, a head or a chest that is turned the wrong way, trembling, torn skin. It names the frames, says how to repair them, and makes a film of your video next to the rig. `tools/repair.py` repairs, and keeps only what is better.
- **Key poses keep the legs apart.** Legs stay on their own side of the body and do not go through each other, hocks and wrists fold no further than they can, and a leg that the body hides hangs under the shoulder instead of lying along the belly.
- **Somebody else in the picture?** `footage.py cut --box` says which one is your animal.
- **Is the mesh good?** One picture shows it: your video next to the mesh at the same moment, the side that the video hides, the face from three sides, the feet and the tail. A second one goes through the whole clip, because a mesh that is whole on the first frame can fall apart in a leap.
- Fixed: ActionMesh's website fills a short clip up with its last picture, 23 frames come back as 31. The rig was then longer than your clip and could not be matched to it. The extra frames are left out now.
- Fixed: an animal in a leap, or a bear that carries its head low, was taken for a person or a dinosaur when the body type was left on auto.
- **Tested by an agent that knew nothing.** A new AI agent got only this folder, the mission and a clip. What it stumbled over is repaired, and what it did better is built in: with key poses the body stands between its paws, and paws that carry lie flat.
- **Depth for key poses.** Depth Anything now also helps there: which leg is in front, and whether the tail comes towards the camera.
- **How well does it fit?** The doctor now says how much the rig and the animal in the video overlap, and says so when that is not enough.
- **Clean quads in seconds.** The clean mesh now comes from Instant Meshes, which is part of IZANAGI. It took one to six seconds on each of the bodies we tried, from 50,000 to 230,000 triangles: closed, and all quads.
- **The three-view check.** One camera does not see a leg that swings out to the side. IZANAGI now looks at the rig from the front, the side and the top, with its centre of gravity, and holds the legs under the body and the head upright by itself. **See it from three sides** shows it.
- **The animation of ActionMesh, untouched, on the clean body** (animals on four legs). The clean skin is laid on the mesh of the footage, every point of it rides along, and the joints are read from there: nothing is evened out or corrected on the way. The head turns as it turned there, within about a degree. The weights go in wide soft rings along the legs, so a wrist or a hock bends in a curve.
- Dinosaurs with a new body go to the outline of your video once more.
- The texture is ready much sooner, and what no camera saw no longer ends in a hard line: down the middle of a face or a belly, the colours around it run into each other.
- UVs come out unfolded on crumpled skin too, such as folded wings or a torn tail.
- Fixed: an animal whose front paws are in the air on the first frame was taken for a raptor, and its front legs bent to the side.
- Fixed: a head that looks to the side on the first frame turned the wrong way on a new body.
- Fixed: **Fix it for me** and pins stopped on a rig with a new body.
- Fixed: Maya's Retopologize made no quads at all of some heavy meshes. It is now only the second choice, and whatever draws the quads runs in a process of its own: if that fails, your Maya stays open.

## 0.18.1, 27 December 2026
- Fixed: Advanced Skeleton stopped with `"Fingers2" is on the Left side`. Wolves and cats walk on one line, and a paw could end up on the other side of the body.
- Fixed: `footage.py`, a long tail and the legs of a spider needed numpy in Python itself. They now find the packages that IZANAGI installed.

## 0.18.0, 27 December 2026
First version on GitHub.

- **A new body for a bad mesh.** Pick a clean animal of the same kind, and it takes over the motion. Nine come with IZANAGI: dog, cat, horse, bear, lizard, duck, raptor, person and tarantula. You can add your own.
- **Let an AI agent rebuild the mesh.** `AGENTS.md` tells it how, and `samples/rebuild_spider_front.py` is an example.
- **It repairs the mesh by itself** where the video shows it: a trunk that is too fat, a tail or a leg that is too short, a hand that melted into the body.
- **It reads the depth of the video** (Depth Anything V2) to know which way an animal faces.
- **It learns** from the rigs that you correct.
