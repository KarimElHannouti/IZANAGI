"""The IZANAGI window."""
import json
import os
import traceback

import maya.cmds as cmds

from . import __version__, advanced_skeleton, build, guide, jobs, keys, pins, production, teach, texture

WINDOW = "izanagiWindow"
_ui = None


# What the menu shows: (service, model, name)
SERVICES = {"Nano Banana Pro (Google)": ("google", "gemini-3-pro-image", "Google"),
            "Nano Banana 2.1 (Google)": ("google", "gemini-nano-banana-2.1", "Google"),
            "GPT Image 2.6 Sunburst (OpenAI)": ("openai", "gpt-image-2.6-sunburst", "OpenAI")}


def show():
    global _ui
    if _ui and _ui.guide and _ui.guide.here():  # it is open: bring it forward, and whatever it is doing goes on
        return _ui
    _ui = Window()
    return _ui


class Window:
    def __init__(self):
        self.job, self.built, self.board, self.places, self.refused = None, None, None, [], set()
        if cmds.window(WINDOW, exists=True):
            cmds.deleteUI(WINDOW)
        cmds.window(WINDOW, title="IZANAGI %s: all the options" % __version__, widthHeight=(440, 760), retain=True)
        self.guide = None
        cmds.scrollLayout(childResizable=True)
        cmds.columnLayout(adjustableColumn=True, rowSpacing=6, columnOffset=("both", 8))
        self.setup = cmds.button(label="First run: install the solver's libraries (numpy, scipy)", height=30,
                                 backgroundColor=(.55, .4, .2), command=self._safe(self.install), visible=not jobs.ready())

        cmds.frameLayout(label="From your footage: a rig that sticks to the plate", collapsable=True, collapse=True, marginHeight=4)
        cmds.columnLayout(adjustableColumn=True, rowSpacing=4)
        self.footage_setup = cmds.button(label="First run: install the footage libraries (about 1 GB on disk)", backgroundColor=(.55, .4, .2),
                                         command=self._safe(self.install_footage), visible=not jobs.footage_ready())
        self.plate = self._path("Footage", "izanagi_plate", "Video (*.mp4 *.mov *.avi *.mkv *.webm)")
        self.range = cmds.intFieldGrp(label="Frames", numberOfFields=2, value1=0, value2=-1, columnWidth3=(130, 80, 80), extraLabel="-1: to the end")
        self.backwards = cmds.checkBox(label="The animal is clearest on the last frame: start from there", value=False)
        cmds.button(label="Cut out the animal and solve the camera", command=self._safe(self.cut))
        self.pitch = cmds.textFieldGrp(label="Camera looks down", columnWidth2=(130, 60), text="", annotation="Degrees below the horizon on the first frame. Leave empty to find it from the animal.")
        cmds.text(label="Makes a folder next to the video. Give its for_actionmesh.mp4 to ActionMesh V2 and save\n"
                        "the result there as animated.glb. Then Do it all also locks the rig to the footage.", align="left")
        cmds.setParent("..")
        cmds.setParent("..")

        self._section("1  Animated mesh")
        cmds.text(label="From ActionMesh V2, or any GLB with one animated mesh.", align="left")
        self.glb = self._path("animated.glb", "izanagi_glb", "Moving mesh (*.glb *.npz)")
        cmds.rowColumnLayout(numberOfColumns=2)
        cmds.button(label="Look at it from all sides", command=self._safe(lambda: self.mesh_tool("look")), annotation="A picture: the video next to the mesh, the face, the feet and the tail, large. It opens by itself. mesh_moves.jpg next to it shows the whole clip.")
        cmds.button(label="Save it for repair", command=self._safe(lambda: self.mesh_tool("save")), annotation="mesh_to_repair.obj, next to the mesh, for ZBrush or Maya. Leave it in its place and at its size.")
        cmds.button(label="Use a clean model", command=self._safe(lambda: self.use_repaired(clean=True)), annotation="A model of the same animal in the same pose, from any program (first_frame.png shows the pose). It is laid on the mesh by itself and gets its motion.")
        cmds.button(label="Use the repaired one", command=self._safe(self.use_repaired), annotation="The repaired shape gets the motion of the old one.")
        cmds.setParent("..")
        cmds.frameLayout(label="Or run ActionMesh V2 here (NVIDIA GPU)", collapsable=True, collapse=True, marginHeight=4)
        cmds.columnLayout(adjustableColumn=True, rowSpacing=4)
        self.video = self._path("Video", "izanagi_video", "Video (*.mp4 *.mov *.avi *.mkv *.webm)")
        self.asset = self._path("Your model (optional)", "izanagi_asset", "Model (*.glb *.obj)", False)
        self.repo = self._path("ActionMeshV2 folder", "izanagi_repo", None)
        self.python = self._path("Its Python", "izanagi_python", "All files (*)")
        self.low = cmds.checkBox(label="Low VRAM (slower, same result)", value=True)
        cmds.text(label="ActionMesh V2 is licensed for non-commercial research only.", align="left")
        cmds.button(label="Video to animated mesh", command=self._safe(self.generate))
        cmds.setParent("..")
        cmds.setParent("..")

        self._section("2  Skeleton")
        self.kind = self._menu("Body", ["auto", "biped", "quadruped", "dinosaur", "bird", "serpent", "spider", "octopus", "generic"])
        self.front = self._menu("Faces", ["auto", "+z", "-z", "+x", "-x"])
        self.height = cmds.floatFieldGrp(label="Height (cm)", value1=170, precision=1, columnWidth2=(110, 80))
        self.detail = cmds.floatSliderGrp(label="Smallest part", field=True, minValue=.03, maxValue=.2, value=.07,
                                          precision=2, columnWidth3=(110, 50, 180))
        self.first = cmds.intFieldGrp(label="Action starts at", value1=0, columnWidth2=(110, 80), extraLabel="frame (earlier ones are dropped)")
        cmds.button(label="Detect skeleton", height=32, command=self._safe(self.detect))
        cmds.text(label="Then move, add, delete or rename guides if needed. Keep the names of the\n"
                        "legs and arms: they get IK. Joints ending in _end carry no weights.", align="left")

        cmds.button(label="Do it all: skeleton, motion and Advanced Skeleton rig", height=46, backgroundColor=(.25, .45, .35),
                    command=self._safe(self.everything), annotation="From the animated mesh to the finished rig, in a new scene, without stopping.")

        self._section("3  Rig, step by step")
        self.name = cmds.textFieldGrp(label="Name", text="izanagi", columnWidth2=(110, 200))
        self.quads = cmds.intFieldGrp(label="Clean mesh", value1=10000, columnWidth2=(110, 80), extraLabel="quads (0 keeps the triangles)",
                                      annotation="A new all-quad mesh with loops around the limbs. Skin weights and motion come over by themselves.")
        self.before = cmds.intFieldGrp(label="Pre-roll", value1=20, columnWidth2=(110, 80), extraLabel="frames from the T-pose or neutral pose (0: none)",
                                       annotation="Before the action, for cloth, hair and muscles. The action itself does not change.")
        self.paint = cmds.checkBoxGrp(label="Texture", label1="painted from the footage", value1=True, columnWidth2=(110, 200),
                                      annotation="Every frame paints the part of the body it sees. Needs a rig that is locked to its footage. Adds about a minute.")
        cmds.button(label="Build with Advanced Skeleton", height=40, backgroundColor=(.25, .45, .35), command=self._safe(self.build_as),
                    annotation="Your own Advanced Skeleton makes the rig: joints, skin and motion come from the video. In a new scene.")
        cmds.button(label="Build the IZANAGI rig (birds, extra legs, other creatures)", height=28, command=self._safe(self.build))
        cmds.button(label="Check rig (FK and IK against the solver)", command=self._safe(self.check))
        cmds.rowLayout(numberOfColumns=2, adjustableColumn=1, columnAttach=[(1, "both", 0), (2, "both", 0)])
        cmds.button(label="Audit rig (before you hand it over)", command=self._safe(self.audit))
        cmds.button(label="Fewer keys", width=110, command=self._safe(self.reduce),
                    annotation="Drops the keys the motion can do without, below the tweak layer. Undo gives them back.")
        cmds.setParent("..")
        cmds.rowLayout(numberOfColumns=2, adjustableColumn=1, columnAttach=[(1, "both", 0), (2, "both", 0)])
        self.order = self._menu("Rotation order", list(production.ORDERS))
        cmds.button(label="Set on selected", width=110, command=self._safe(self.set_order),
                    annotation="Changes the rotation order of the selected controls and converts their keys: the motion stays the same.")
        cmds.setParent("..")
        self.as_folder = cmds.textFieldButtonGrp(label="Advanced Skeleton", buttonLabel="...", columnWidth3=(110, 220, 30), adjustableColumn=2,
                                                 text=os.path.dirname(advanced_skeleton.find() or ""), buttonCommand=self._safe(self.pick_as))

        self._section("4  Pins: drag it to where it belongs (optional)")
        cmds.button(label="Fix it by itself (animals on four legs)", command=self._safe(self.auto_fix),
                    annotation="SuperAnimal looks at the legs and the head in the footage; where the rig is off, it sets pins and solves them.")
        cmds.button(label="Find the frames that need a look", command=self._safe(self.find_problems),
                    annotation="Compares the rig with the footage on every frame and lists the worst places. Click a line to go there.")
        self.problems = cmds.textScrollList(height=92, allowMultiSelection=False, selectCommand=self._safe(self.go_problem), visible=False)
        self.tip = cmds.text(label="", align="left", visible=False)
        cmds.rowLayout(numberOfColumns=2, adjustableColumn=1, columnAttach=[(1, "both", 0), (2, "both", 0)])
        cmds.button(label="Pin tool", height=36, backgroundColor=(.62, .45, .14), command=self._safe(self.pin_tool),
                    annotation="Press on the rig, drag to where that spot is in the footage, let go. Drag a ring again to correct it.")
        cmds.button(label="Shot camera", width=110, height=36, command=self._safe(lambda: self._board().look()))
        cmds.setParent("..")
        cmds.text(label="Press on the rig, drag to where that spot is in the footage, let go.", align="left")
        self.see = cmds.checkBox(label="See the footage through the rig", value=True, changeCommand=self._safe(self.pin_see))
        self.pins = cmds.textScrollList(height=92, allowMultiSelection=False, selectCommand=self._safe(self.go_pin))
        cmds.rowLayout(numberOfColumns=2, adjustableColumn=1, columnAttach=[(1, "both", 0), (2, "both", 0)])
        cmds.button(label="Follow it through the video", command=self._safe(self.follow_pin),
                    annotation="From the frames you set, the pin follows that spot by itself, until it is hidden or blurred.")
        cmds.button(label="Remove", width=110, command=self._safe(self.remove_pin))
        cmds.setParent("..")
        cmds.rowLayout(numberOfColumns=2, adjustableColumn=1, columnAttach=[(1, "both", 0), (2, "both", 0)])
        cmds.button(label="This foot stands here (marked frames)", command=self._safe(self.pin_stand),
                    annotation="Mark the frames on the time slider first: hold Shift and drag over them.")
        self.foot = cmds.optionMenu(width=110)
        cmds.menuItem(label="foot")
        cmds.setParent("..")
        cmds.button(label="Nothing moves here (marked frames)", command=self._safe(self.pin_still))
        self.level = cmds.checkBox(label="The head stays level", value=False, changeCommand=self._safe(self.pin_options))
        self.whole = cmds.checkBox(label="The whole body may move, not only the part with pins", value=False, changeCommand=self._safe(self.pin_options))
        cmds.button(label="Solve the pins", height=36, backgroundColor=(.25, .45, .35), command=self._safe(self.solve_pins),
                    annotation="New motion on the same rig. Skin, texture and your keys on the tweak layer stay. Without pins: back to the motion from before.")

        self._section("5  AI texture (optional, with your own API key)")
        self.paint_setup = cmds.button(label="First time: install the picture tools for textures (opencv, about 60 MB)", height=30, backgroundColor=(.6, .4, .2),
                                       visible=not jobs.paint_ready(), command=self._safe(self.install_paint))
        self.service = self._menu("Service", list(SERVICES))
        self.subject = cmds.textFieldGrp(label="What is it?", text="", columnWidth2=(110, 200), annotation="Two or three words for the model, such as: bengal cat, white duck, man in an olive jacket")
        self.wish = cmds.textFieldGrp(label="Wishes", text="", columnWidth2=(110, 200), annotation="Added to the prompt, such as: longer fur, wet, older")
        self.colors = cmds.floatSliderGrp(label="New colours", field=True, minValue=0, maxValue=1, value=.5, precision=2, columnWidth3=(110, 50, 180),
                                          annotation="0 keeps the colours of the footage, 1 takes those of the new picture.")
        cmds.rowLayout(numberOfColumns=2, adjustableColumn=1, columnAttach=[(1, "both", 0), (2, "both", 0)])
        cmds.button(label="Make it realistic", height=36, backgroundColor=(.25, .45, .35), command=self._safe(self.ai_texture),
                    annotation="Sends six views of the textured mesh and one frame of your footage to the service, and paints the answer on the mesh.")
        cmds.button(label="API key...", width=110, height=36, command=self._safe(self.ai_key))
        cmds.setParent("..")
        cmds.rowLayout(numberOfColumns=3, adjustableColumn=1, columnAttach=[(1, "both", 0), (2, "both", 0), (3, "both", 0)])
        cmds.button(label="Without a key: make the sheet", command=self._safe(self.ai_sheet),
                    annotation="Writes ai_sheet.png, ai_frame.jpg and ai_prompt.txt: give them to any image model, 16:9, 4K.")
        cmds.button(label="Load its answer...", width=110, command=self._safe(self.ai_load))
        cmds.button(label="Footage / AI", width=90, command=self._safe(self.ai_switch), annotation="Shows one texture or the other.")
        cmds.setParent("..")

        self._section("6  Teach it: the more rigs you approve, the closer the next one starts")
        cmds.rowLayout(numberOfColumns=2, adjustableColumn=1, columnAttach=[(1, "both", 0), (2, "both", 0)])
        cmds.button(label="This rig is right: learn from it", height=36, backgroundColor=(.25, .45, .35), command=self._safe(self.teach),
                    annotation="Move its joints or paint its weights first. IZANAGI remembers what you changed, on this computer only.")
        cmds.button(label="Move the joints", width=110, height=36, command=self._safe(self.move_joints),
                    annotation="The skeleton as joints you can move, in a new scene. Then build again.")
        cmds.setParent("..")
        cmds.button(label="Feed it the selected rig (any skinned mesh)", command=self._safe(self.feed),
                    annotation="A finished rig that was made by hand or by another tool, Y up. Set Body above if it is not recognised by itself.")
        cmds.rowLayout(numberOfColumns=2, adjustableColumn=1, columnAttach=[(1, "both", 0), (2, "both", 0)])
        cmds.button(label="What has it learned?", command=self._safe(self.lessons))
        cmds.button(label="Forget the last one", width=140, command=self._safe(lambda: self.lessons("last")))
        cmds.setParent("..")

        cmds.separator(height=8)
        self.stop_button = cmds.button(label="Stop", enable=False, command=self._safe(self.stop))
        self.output = cmds.scrollField(editable=False, wordWrap=True, height=150)
        self.guide = guide.Guide(self)
        self.guide.show()

    def show_all(self):
        """Every option there is, in a window of its own."""
        cmds.showWindow(WINDOW)

    def close(self):
        """The simple window was closed: nothing stays behind."""
        if self.job:
            self.job.stop()
        if self.board:
            self.board.close()
        if cmds.window(WINDOW, exists=True):
            cmds.deleteUI(WINDOW)

    # ---------------------------------------------------------- widgets

    def _section(self, title):
        cmds.separator(height=8)
        cmds.text(label=title, align="left", font="boldLabelFont")

    def _menu(self, label, items):
        menu = cmds.optionMenuGrp(label=label, columnWidth=[(1, 110)])
        for item in items:
            cmds.menuItem(label=item)
        return menu

    def _path(self, label, key, files, keep=True):
        """A path field that remembers its value. files: a filter, or None for a folder."""
        value = cmds.optionVar(query=key) if keep and cmds.optionVar(exists=key) else ""
        field = cmds.textFieldButtonGrp(label=label, buttonLabel="...", text=value, adjustableColumn=2, columnWidth=[(1, 130)])

        def store(*_):
            cmds.optionVar(stringValue=(key, cmds.textFieldButtonGrp(field, query=True, text=True)))

        def browse(*_):
            options = dict(fileMode=1, fileFilter=files) if files else dict(fileMode=3)
            found = cmds.fileDialog2(dialogStyle=2, **options)
            if found:
                cmds.textFieldButtonGrp(field, edit=True, text=found[0])
                store()
        cmds.textFieldButtonGrp(field, edit=True, buttonCommand=browse, changeCommand=store)
        return field

    def _put(self, field, path):
        """Fills a path field as if it was chosen there."""
        cmds.textFieldButtonGrp(field, edit=True, text=path.replace("\\", "/"))
        key = {self.plate: "izanagi_plate", self.glb: "izanagi_glb"}[field]
        cmds.optionVar(stringValue=(key, path.replace("\\", "/")))

    def set_kind(self, kind):
        cmds.optionMenuGrp(self.kind, edit=True, value=kind)

    def _text(self, field):
        return cmds.textFieldButtonGrp(field, query=True, text=True).strip().strip('"')

    def log(self, message):
        print(message)
        if cmds.scrollField(self.output, exists=True):
            cmds.scrollField(self.output, edit=True, insertionPosition=0, insertText=message + "\n")
        if self.guide:
            self.guide.heard(message)

    def _safe(self, method):
        def run(*_):
            try:
                method()
            except Exception as error:  # shown in the window, with the details in the Script Editor
                traceback.print_exc()
                self.log("ERROR: %s" % error)
                cmds.warning("IZANAGI: %s" % error)
                if self.guide:
                    self.guide.sorry(error)
        return run

    # ---------------------------------------------------------- jobs

    def _start(self, command, env, then=None, cwd=None):
        if self.job:
            raise RuntimeError("Something is already running. Wait for it, or press Stop.")

        def done(ok):
            stopped = bool(self.job and self.job.stopped)
            self.job = None
            if cmds.button(self.stop_button, exists=True):
                cmds.button(self.stop_button, edit=True, enable=False)
            if ok and then:
                self._safe(then)()
            elif not ok:
                self.log("It did not finish: see the lines above.")
                if self.guide:
                    self.guide.failed(stopped)
        self.job = jobs.Job(command, env, self.log, done, cwd)
        cmds.button(self.stop_button, edit=True, enable=True)

    def stop(self):
        if self.job:
            self.job.stop()

    def _need_solver(self):
        if not jobs.ready():
            raise RuntimeError("Press the orange button first: the solver needs numpy and scipy.")

    def project(self):
        glb = self._text(self.glb)
        if not os.path.isfile(glb):
            raise RuntimeError("Pick an animated.glb first.")
        folder, name = os.path.split(os.path.abspath(glb))
        return os.path.join(folder, "izanagi_" + os.path.splitext(name)[0]).replace("\\", "/")

    def install(self, after=None):
        self.log("Downloading numpy and scipy into %s" % jobs.libraries())

        def then():
            cmds.button(self.setup, edit=True, visible=False)
            self.log("Ready.")
            if after:
                after()
        self._start(jobs.install_command(), jobs.clean_environment(), then)

    def install_footage(self, after=None):
        self.log("Downloading opencv, onnxruntime and torch into %s" % jobs.footage_libraries())

        def then():
            cmds.button(self.footage_setup, edit=True, visible=False)
            cmds.button(self.paint_setup, edit=True, visible=False)
            self.log("Ready.")
            if after:
                after()
        self._start(jobs.install_footage_command(), jobs.clean_environment(), then)

    def install_models(self, after):
        """The networks for the pins, together with the libraries. Without them everything else works."""
        self.log("Downloading TAPNext++, Depth Anything and SuperAnimal into %s" % jobs.models())
        self._start(jobs.footage_command("models.py", "--folder", jobs.models(), "--optional", "track", "depth", "animal"), jobs.footage_environment(), after)

    def cut(self, after=None, boxes=()):
        if not jobs.footage_ready():
            raise RuntimeError("Press the orange button of the footage part first.")
        video = self._text(self.plate)
        if not os.path.isfile(video):
            raise RuntimeError("Pick the footage first.")
        folder = os.path.splitext(os.path.abspath(video))[0] + "_izanagi"

        def then():
            glb = os.path.join(folder, "animated.glb").replace("\\", "/")
            self._put(self.glb, glb)
            if after:
                after()
            self.log("Look at check_every_frame.jpg in %s. Next: ActionMesh V2 with for_actionmesh.mp4, saved as %s" % (folder, glb))
        extra = ["--first", str(max(0, cmds.intFieldGrp(self.range, query=True, value1=True)))]
        last = cmds.intFieldGrp(self.range, query=True, value2=True)
        extra += ["--last", str(last)] if last > 0 else []
        extra += ["--backwards"] if cmds.checkBox(self.backwards, query=True, value=True) else []
        for box in boxes:  # where the animal is, when the cut-out took somebody else
            extra += ["--box", box]
        self._start(jobs.footage_command("footage.py", "cut", video, folder, *extra), jobs.footage_environment(), then)

    def mesh_tool(self, what, then=None, *extra):
        """tools/mesh.py on the animated mesh. Its file goes to `then`, or is shown."""
        glb = self._text(self.glb)
        if not os.path.isfile(glb):
            raise RuntimeError("Pick an animated.glb first.")
        out = os.path.join(os.path.dirname(os.path.abspath(glb)), {"look": "mesh_from_all_sides.jpg", "save": "mesh_to_repair.obj", "heal": "healed.obj", "use": "repaired.npz", "fit": "repaired.npz"}[what])

        def done():
            if then:
                then(out)
            else:
                jobs.show(os.path.join(os.path.dirname(out), "is_the_mesh_good.jpg") if what == "look" else os.path.dirname(out))
        extra += ("--short",) if what == "look" and then else ()  # the window needs the one with the clicks, at once
        self._start(jobs.footage_command("mesh.py", what, "--mesh", glb, "--out", out, *extra), jobs.footage_environment(), done)

    def carry_over(self, then):
        """The mesh that was closed with clicks (healed.obj) gets the motion of the old one, and takes its place."""
        def done(out):
            self._put(self.glb, out.replace("\\", "/"))
            then()
        self.mesh_tool("use", done, "--repaired", os.path.join(os.path.dirname(os.path.abspath(self._text(self.glb))), "healed.obj"))

    def new_body(self, clean, kind, picture, then):
        """The motion of the mesh on a clean body of the same kind of animal. The mesh of ActionMesh stays where it is."""
        glb = self._text(self.glb)
        if not os.path.isfile(glb):
            raise RuntimeError("Pick an animated.glb first.")
        out = os.path.join(os.path.dirname(os.path.abspath(glb)), "new_body.npz")
        self._start(jobs.footage_command("body.py", "--mesh", glb, "--clean", clean, "--type", kind, "--out", out, "--picture", picture), jobs.footage_environment(), lambda: then(out))

    def around(self, video, then):
        """A 360 video of the animal: cut out, with the one picture that ActionMesh makes the clean body from."""
        folder = os.path.join(os.path.dirname(os.path.abspath(self._text(self.glb))), "turntable")
        self._start(jobs.footage_command("turntable.py", "start", video, folder), jobs.footage_environment(), lambda: then(folder))

    def around_body(self, glb, kind, then):
        """What ActionMesh made of it, cleaned, with its joints, and with the camera of every frame for the texture."""
        folder = os.path.join(os.path.dirname(os.path.abspath(self._text(self.glb))), "turntable")
        name = kind if kind != "auto" else "quadruped"
        self._start(jobs.footage_command("turntable.py", "body", folder, glb, "--type", name, "--name", name), jobs.footage_environment(),
                    lambda: then(os.path.join(folder, name + ".body.npz")))

    def body(self, clean=None):
        """The clean body that was chosen for this mesh. It is written down next to it: Maya may be closed in between. "" takes it away."""
        glb = self._text(self.glb)
        note = os.path.join(os.path.dirname(os.path.abspath(glb)), "new_body.txt") if glb else ""
        if clean:
            with open(note, "w", encoding="utf-8") as f:
                f.write(clean)
        elif clean == "" and os.path.isfile(note):
            os.remove(note)
        if not os.path.isfile(note):
            return ""
        with open(note, encoding="utf-8") as f:
            clean = f.read().strip()
        return clean if os.path.isfile(clean) else ""

    def swap_body(self, clean, then):
        """The rig that was just locked to its footage gets the new body. The old shape came from the video and finds its place in it; a new one would not."""
        folder = os.path.dirname(os.path.abspath(self._text(self.glb)))

        def done():
            self._put(self.glb, os.path.join(folder, "new_body.npz").replace("\\", "/"))
            then()
        self.log("Putting the motion on the new body.")
        self._start(jobs.footage_command("body.py", "--onto", self.project(), "--clean", clean, "--out", os.path.join(folder, "izanagi_new_body")), jobs.footage_environment(), done)

    def keep_body(self, name, then):
        """The body of the finished rig goes on the shelf."""
        self._start(jobs.footage_command("body.py", "--keep", self.project(), "--name", name), jobs.footage_environment(), then)

    def use_repaired(self, then=None, clean=False):
        """The motion of the old mesh for a repaired one, or for a clean model that an AI made from the first picture."""
        folder = os.path.dirname(os.path.abspath(self._text(self.glb)))
        found = cmds.fileDialog2(fileMode=1, dialogStyle=2, caption="The clean model" if clean else "The mesh that you repaired",
                                 fileFilter="Model (*.glb *.obj)" if clean else "Repaired mesh (*.obj)",
                                 startingDirectory=os.path.join(os.path.expanduser("~"), "Downloads") if clean else folder)
        if not found:
            return False

        def done(out):
            self._put(self.glb, out.replace("\\", "/"))
            if then:
                then()
        # The motion comes from what ActionMesh made, also when this is the second repair.
        first = os.path.join(os.path.dirname(os.path.abspath(self._text(self.glb))), "animated.glb")
        if os.path.basename(self._text(self.glb)) in ("repaired.npz", "new_body.npz") and os.path.isfile(first):
            self._put(self.glb, first)
        self.mesh_tool(*(("fit", done, "--clean", found[0]) if clean else ("use", done, "--repaired", found[0])))
        return True

    def lock(self, after):
        """Bind, then follow the footage whose cut-out and camera lie next to the animated mesh."""
        folder, project = os.path.dirname(os.path.abspath(self._text(self.glb))), self.project()
        fit = jobs.footage_command("match_footage.py", "--project", project, "--camera", os.path.join(folder, "cam.npz"),
                                   "--masks", os.path.join(folder, "masks.npy"), "--frames", os.path.join(folder, "frames", "f_%04d.png"))
        pitch = cmds.textFieldGrp(self.pitch, query=True, text=True).strip()
        if pitch:
            fit += ["--pitch", str(float(pitch))]
        if os.path.isfile(os.path.join(project, "swap.npz")):  # a new body has its place in the footage from the old one
            self._start(jobs.solver_command("bind", "--project", project), jobs.solver_environment(),
                        lambda: self._start(jobs.footage_command("body.py", "--again", project), jobs.footage_environment(), after))
            return
        gone = [n for n in self.NETWORKS if not jobs.model(n)]
        if gone:
            fit += ["--without", ",".join(gone)]
            self.log("Without %s: this rig will follow the video less well." % ", ".join(self.NETWORKS[n].split(" (")[0] for n in gone))
        self.log("Locking the rig to the footage: 5 to 15 s for every frame.")
        self._start(jobs.solver_command("bind", "--project", project), jobs.solver_environment(),
                    lambda: self._start(fit, jobs.footage_environment(), after))

    def generate(self):
        video, repo, asset = self._text(self.video), self._text(self.repo), self._text(self.asset)
        script = os.path.join(repo, "inference", "video_to_4d.py")
        python = self._text(self.python) or "python"
        if not os.path.exists(video):
            raise RuntimeError("Pick a video first.")
        if not os.path.isfile(script):
            raise RuntimeError("The ActionMeshV2 folder must be the cloned repository.")
        output = os.path.join(os.path.dirname(os.path.abspath(video)), os.path.splitext(os.path.basename(video))[0] + "_actionmesh")
        command = [python, "-u", script, "--input", video, "--output", output]
        if asset:
            command += ["--asset", asset]
        if cmds.checkBox(self.low, query=True, value=True):
            command.append("--low_vram")

        def then():
            glb = os.path.join(output, "animated.glb").replace("\\", "/")
            cmds.textFieldButtonGrp(self.glb, edit=True, text=glb)
            self.log("Animated mesh ready: %s" % glb)
        self._start(command, jobs.clean_environment(), then, cwd=repo)

    # ---------------------------------------------------------- steps

    def everything(self):
        if not advanced_skeleton.find():
            raise RuntimeError("Choose the folder of Advanced Skeleton first.")
        build.delete_guides()
        folder = os.path.dirname(os.path.abspath(self._text(self.glb)))
        locked = all(os.path.isfile(os.path.join(folder, f)) for f in ("cam.npz", "masks.npy"))
        if locked and not jobs.footage_ready():
            raise RuntimeError("Press the orange button of the footage part first.")
        clean = self.body() if locked and os.path.basename(self._text(self.glb)).startswith("animated.") else ""
        last = (lambda: self.swap_body(clean, self.build_as)) if clean else self.build_as
        go = lambda: self.detect((lambda: self.lock(last)) if locked else last)
        self.whole_set(go) if locked else go()

    NETWORKS = dict(depth="Depth Anything V2 (what is in front), 100 MB", track="TAPNext++ (follows the skin), 2.5 GB, 1 GB stays", animal="SuperAnimal (nose, paws and joints), 160 MB, for research only")

    def whole_set(self, then):
        """All networks that hold a rig to its video, before the long step starts. A rig without one of them is weaker, and nobody should find that out afterwards."""
        need = [n for n in self.NETWORKS if not jobs.model(n) and n not in self.refused]
        if not need:
            return then()
        yes, no = "Download", "Go on without"
        text = "The rig needs %s to follow your video well:\n\n%s\n\nThis happens once. Without %s the rig is clearly weaker." % (
            "this" if len(need) == 1 else "these", "\n".join("- " + self.NETWORKS[n] for n in need), "it" if len(need) == 1 else "them")
        if cmds.confirmDialog(title="IZANAGI", message=text, button=[yes, no], defaultButton=yes, cancelButton=no, dismissString=no) != yes:
            self.refused.update(need)
            return then()
        self.log("Downloading: %s" % "; ".join(self.NETWORKS[n] for n in need))
        self._start(jobs.footage_command("models.py", "--folder", jobs.models(), "--optional", *need), jobs.footage_environment(), then)

    # ---------------------------------------------------------- pins

    def what_is_it(self):
        """(kind of animal, whether its rig is locked to footage) for the rig in the scene."""
        try:
            built, _ = self._as_rig()
            locked = all(os.path.isfile(os.path.join(built.project, f)) for f in ("camera.json", "match.npz", "solved.pkl"))
            return advanced_skeleton.Reader(built.project, "rig")["type"], locked
        except (RuntimeError, OSError):
            return "", False

    def _board(self):
        built, _ = self._as_rig()
        if not self.board or self.board.built is not built or not cmds.objExists(self.board.camera):
            if self.board:
                self.board.close()
            self.board = pins.Board(built, self.show_pins)
            self.board.see = cmds.checkBox(self.see, query=True, value=True)
            self.board.watch(WINDOW)
            for item in cmds.optionMenu(self.foot, query=True, itemListLong=True) or []:
                cmds.deleteUI(item)
            for foot in self.board.feet:
                cmds.menuItem(label=foot, parent=self.foot)
            cmds.checkBox(self.level, edit=True, value=self.board.data["level_head"])
            cmds.checkBox(self.whole, edit=True, value=self.board.data["whole"])
            self.board.draw()
            self.show_pins()
        return self.board

    def show_pins(self):
        if not cmds.textScrollList(self.pins, exists=True):
            return
        chosen = cmds.textScrollList(self.pins, query=True, selectIndexedItem=True)
        rows = [r[0] for r in self.board.rows()]
        cmds.textScrollList(self.pins, edit=True, removeAll=True)
        if rows:
            cmds.textScrollList(self.pins, edit=True, append=rows)
            cmds.textScrollList(self.pins, edit=True, selectIndexedItem=min(chosen[0], len(rows)) if chosen else len(rows))

    def _chosen(self):
        board, k = self._board(), cmds.textScrollList(self.pins, query=True, selectIndexedItem=True)
        rows = board.rows()
        if not rows or not k:
            raise RuntimeError("Choose a line in the list of pins first.")
        return rows[min(k[0], len(rows)) - 1]

    def pin_tool(self):
        self._board().tool()
        self.log("Press on the rig, drag to where that spot is in the footage, let go. Then 'Follow it through the video'.")

    def pin_see(self):
        board = self._board()
        board.see = cmds.checkBox(self.see, query=True, value=True)
        board.look()

    def go_pin(self):
        cmds.currentTime(self._board().time(self._chosen()[1]))

    def remove_pin(self):
        _, _, kind, item = self._chosen()
        self._board().remove(kind, item)

    def _model(self, name, question, then, otherwise=None):
        """A network that is downloaded once, after a yes. otherwise: what to do without it."""
        if jobs.model(name):
            then()
            return True
        no = "Without it" if otherwise else "Cancel"
        if name in self.refused or cmds.confirmDialog(title="IZANAGI", message=question, button=["Download it", no], defaultButton="Download it", cancelButton=no, dismissString=no) != "Download it":
            if otherwise:
                self.refused.add(name)
                otherwise()
            return bool(otherwise)
        self._start(jobs.footage_command("models.py", "--folder", jobs.models(), name), jobs.footage_environment(), then)
        return True

    def follow_pin(self, all_of_them=False):
        """Returns whether it started."""
        board = self._board()
        if all_of_them:
            if not board.data["pins"]:
                raise RuntimeError("Drag a spot first.")
            name, only = "your pins", []
        else:
            row = self._chosen()
            if row[2] != "pins":
                raise RuntimeError("Choose a pin in the list first.")
            name, only = row[3]["name"], ["--name", row[3]["name"]]
        if not jobs.paint_ready():
            raise RuntimeError("Press the orange button of the texture part first: it installs opencv.")

        def then():
            board.load()
            self.guide.followed()

        def follow():
            self.log("Following %s through the video" % name)
            self._start(jobs.footage_command("track.py", "--project", board.built.project, "--pins", board.file, *only), jobs.footage_environment(), then)
        if not jobs.footage_ready():
            follow()
            return True
        return self._model("track", "There is a better tracker: TAPNext++ by Google. It follows a spot through blur, and finds it again when it was hidden.\n\n"
                                    "It is downloaded once, 2.5 GB, and 1 GB of it stays. Free, also for paid work.", follow, follow)

    def auto_fix(self):
        """Pins that set themselves, for animals on four legs. Returns whether it started."""
        board = self._board()
        if board.kind != "quadruped":
            raise RuntimeError("This works for animals on four legs only. Use 'Fix it by hand'.")
        if not jobs.footage_ready():
            raise RuntimeError("Press the orange button of the footage part first: the pins need its libraries.")
        board.save()

        def then():
            board.load()
            if board.data["auto"] or board.data.get("apart"):
                self.solve_pins()
            else:
                self.guide.fixed("The AI agrees with your rig: nothing to correct.")

        def look():
            self._start(jobs.footage_command("auto.py", "--project", board.built.project, "--pins", board.file), jobs.footage_environment(), then)
        return self._model("animal", "An AI looks at the legs and the head: SuperAnimal by the Mathis Lab.\n\nIt is downloaded once, about 160 MB. "
                                     "Its makers allow it for research, not for paid work.", look)

    def clear_pins(self):
        """Back to the motion from before any pin. Returns whether it started."""
        board = self._board()
        if not any(board.data[k] for k in ("pins", "auto", "stands", "still")) and not os.path.isfile(os.path.join(board.built.project, "match.npz.before")):
            self.guide.fixed("There is nothing to undo.")
            return False
        for k in ("pins", "auto", "stands", "still", "apart"):
            board.data[k] = []
        self.solve_pins()
        return True

    def pin_stand(self):
        board = self._board()
        board.stand(cmds.optionMenu(self.foot, query=True, value=True), *board.range())

    def pin_still(self):
        board = self._board()
        board.still(*board.range())

    def pin_options(self):
        board = self._board()
        board.data["level_head"] = cmds.checkBox(self.level, query=True, value=True)
        board.data["whole"] = cmds.checkBox(self.whole, query=True, value=True)
        board.save()

    def solve_pins(self):
        board = self._board()
        if not jobs.footage_ready():
            raise RuntimeError("Press the orange button of the footage part first: the pins need its libraries.")
        board.save()
        project = board.built.project
        self.log("Solving the pins. The rig stays as it is until the new motion is ready.")

        def then():
            advanced_skeleton.update_motion(board.built, self.log)
            board.load()
            self.check()
            self.guide.fixed()
        self._start(jobs.footage_command("pins.py", "--project", project, "--pins", board.file), jobs.footage_environment(),
                    lambda: self._start(jobs.solver_command("match", "--keep", "--project", project), jobs.solver_environment(), then))

    def find_problems(self):
        board = self._board()
        if not jobs.paint_ready():
            raise RuntimeError("Press the orange button of the texture part first: it installs opencv.")

        def then():
            with open(os.path.join(board.built.project, "problems.json"), encoding="utf-8") as f:
                self.places = json.load(f)
            cmds.textScrollList(self.problems, edit=True, visible=True, removeAll=True)
            cmds.text(self.tip, edit=True, visible=True, label="Click a line to go there." if self.places else "Nothing stands out. Play it once and trust your eye.")
            for p in self.places:
                cmds.textScrollList(self.problems, edit=True, append="%g - %g   %s %s" % (board.time(p["from"]), board.time(p["to"]), p["name"], p["what"]))
            self.guide.places(self.places, board.time)
        self._start(jobs.footage_command("check.py", "--project", board.built.project), jobs.footage_environment(), then)

    def go_problem(self, k=None):
        p = self.places[cmds.textScrollList(self.problems, query=True, selectIndexedItem=True)[0] - 1 if k is None else k]
        cmds.currentTime(self._board().time(p["frame"]))
        cmds.text(self.tip, edit=True, label=p["tip"])

    # ---------------------------------------------------------- AI texture

    def _painted(self):
        built, _ = self._as_rig()
        if not jobs.paint_ready():
            raise RuntimeError("Press the orange button of the texture part first.")
        if not os.path.isfile(os.path.join(built.project, "texture.png")):
            raise RuntimeError("Paint the footage on the mesh first: build with 'painted from the footage' on.")
        return built

    def install_paint(self):
        self.log("Downloading opencv into %s" % jobs.footage_libraries())

        def then():
            cmds.button(self.paint_setup, edit=True, visible=False)
            self.log("Ready.")
        self._start(jobs.install_paint_command(), jobs.clean_environment(), then)

    def _ai(self, *args, **more):
        self._start(jobs.footage_command("ai_texture.py", *args), dict(jobs.footage_environment(), **more.get("env", {})), more["then"])

    def ai_key(self):
        service, _, title = SERVICES[cmds.optionMenuGrp(self.service, query=True, value=True)]
        if keys.ask(service, title):
            self.log("%s key %s" % (title, "stored on this computer" if keys.load(service) else "forgotten"))

    def ai_sheet(self, then=None):
        project, text = self._painted().project, lambda f: cmds.textFieldGrp(f, query=True, text=True).strip()
        self._ai("sheet", "--project", project, "--subject", text(self.subject), "--wish", text(self.wish), then=then or (
            lambda: self.log("Give ai_sheet.png and ai_frame.jpg with the text of ai_prompt.txt to an image model (16:9, 4K), then press 'Load its answer'.")))

    def ai_texture(self):
        service, model, title = SERVICES[cmds.optionMenuGrp(self.service, query=True, value=True)]
        project = self._painted().project
        if not keys.load(service) and not (keys.ask(service, title) and keys.load(service)):
            return False
        yes = cmds.confirmDialog(title="IZANAGI", message="This sends six views of the mesh and one frame of your footage to %s, and one 4K picture "
                                 "is charged to your API account.\n\nNot for footage under NDA without permission." % title,
                                 button=["Send", "Cancel"], defaultButton="Send", cancelButton="Cancel", dismissString="Cancel")
        if yes != "Send":
            return False
        self.ai_sheet(lambda: self._ai("ask", "--project", project, "--service", service, "--model", model,
                                       env=dict(IZANAGI_KEY=keys.load(service)), then=lambda: self._ai_paint(project)))
        return True

    def ai_load(self):
        project = self._painted().project
        found = cmds.fileDialog2(fileMode=1, caption="Picture made from ai_sheet.png", fileFilter="Pictures (*.png *.jpg *.jpeg *.webp)")
        if found:
            self._ai_paint(project, "--picture", found[0])

    def _ai_paint(self, project, *more):
        colors = "%.2f" % cmds.floatSliderGrp(self.colors, query=True, value=True)
        self._ai("paint", "--project", project, "--colors", colors, *more, then=lambda: self._show_texture("texture_ai.png"))

    def _show_texture(self, name):
        built = self._painted()
        texture.show(built.mesh, os.path.join(built.project, name))
        self.log("On the mesh: %s" % name)
        self.guide.fixed("On the skin now: %s." % ("the picture of the AI" if "ai" in name else "your video"))

    def ai_switch(self):
        built = self._painted()
        now = texture.shown(built.mesh)
        other = "texture.png" if now.endswith("texture_ai.png") else "texture_ai.png"
        if not os.path.isfile(os.path.join(built.project, other)):
            raise RuntimeError("There is no AI texture yet.")
        self._show_texture(other)

    def set_order(self):
        order = cmds.optionMenuGrp(self.order, query=True, value=True)
        nodes = [n for n in cmds.ls(selection=True, type="transform") or []]
        if not nodes:
            raise RuntimeError("Select the controls first.")
        for n in nodes:
            production.set_order(n, order)
        self.log("Rotation order %s on: %s" % (order, ", ".join(nodes)))

    def _backwards(self):
        """The footage part writes down when ActionMesh was given the clip backwards."""
        clip = os.path.join(os.path.dirname(os.path.abspath(self._text(self.glb))), "clip.json")
        return ["--backwards"] if os.path.isfile(clip) and json.load(open(clip)).get("backwards") else []

    def detect(self, after=None):
        self._need_solver()
        project, value = self.project(), lambda m: cmds.optionMenuGrp(m, query=True, value=True)
        command = jobs.solver_command("detect", "--glb", self._text(self.glb), "--project", project,
                                      "--type", value(self.kind), "--front=" + value(self.front),
                                      "--height", str(cmds.floatFieldGrp(self.height, query=True, value1=True)),
                                      "--detail", str(cmds.floatSliderGrp(self.detail, query=True, value=True)),
                                      "--first", str(max(0, cmds.intFieldGrp(self.first, query=True, value1=True))), *self._backwards())

        def then():
            if after:
                after()
                return
            top = build.create_guides(project)
            cmds.viewFit(top)
            self.log("Guides created. Adjust them if needed, then Build rig.")
        self._start(command, jobs.solver_environment(), then)

    # ---------------------------------------------------------- what it learns

    def teach(self, after=None):
        """The rig in the scene is right."""
        self._need_solver()
        built, _ = self._as_rig()
        project = teach.gather(built, self.log)
        self._start(teach.learn_command(project, cmds.textFieldGrp(self.name, query=True, text=True)), jobs.solver_environment(), after or (lambda: None))

    def feed(self, after=None):
        self._need_solver()
        chosen = cmds.ls(selection=True, long=True, type="transform") or []
        if not chosen:
            raise RuntimeError("Select the skinned mesh of a finished rig first.")
        kind = cmds.optionMenuGrp(self.kind, query=True, value=True)
        project = teach.feed(chosen, self.log)
        self._start(teach.feed_command(project, "auto" if kind in ("serpent", "generic") else kind), jobs.solver_environment(), after or (lambda: None))

    def lessons(self, forget=None):
        self._need_solver()
        self._start(teach.lessons_command(forget), jobs.solver_environment())

    def move_joints(self):
        """The skeleton of the rig in the scene, as joints to move, in a new scene."""
        built, _ = self._as_rig()
        project = built.project
        source = os.path.join(os.path.dirname(project), os.path.basename(project)[len("izanagi_"):])
        source += ".glb" if os.path.isfile(source + ".glb") else ".npz"
        if os.path.basename(project).startswith("izanagi_") and os.path.isfile(source):  # its own mesh, footage and camera again
            self._put(self.glb, source)
        cmds.file(new=True, force=True)
        self.built = None
        cmds.viewFit(build.create_guides(project))
        build.move_guides()
        self.log("Move the joints, then build again.")
        return project

    def rig_again(self):
        """With the joints that were moved."""
        if not cmds.objExists("|izanagi_guides"):
            raise RuntimeError("Press 'Move the joints' first.")
        project = cmds.getAttr("|izanagi_guides.project")
        build.read_guides(project)
        build.delete_guides()
        folder = os.path.dirname(os.path.abspath(self._text(self.glb))) if self._text(self.glb) else ""
        locked = os.path.isfile(self._text(self.glb)) and project == self.project() and all(os.path.isfile(os.path.join(folder, f)) for f in ("cam.npz", "masks.npy"))
        self.lock(self.build_as) if locked else self.build_as(project)

    def build(self):
        self._need_solver()
        project = self.project()
        if not os.path.isfile(os.path.join(project, "skeleton.json")):
            raise RuntimeError("Detect the skeleton first.")
        if cmds.objExists("|izanagi_guides") and cmds.getAttr("|izanagi_guides.project") == project:
            build.read_guides(project)
        name, step = self._name(), self._step(project)

        def then():
            self.built = build.build_rig(project, name)
            self.log("Rig built: %s" % self.built.top)
            self.check()
            cmds.viewFit(self.built.top)
        self._start(jobs.solver_command(step, "--project", project), jobs.solver_environment(), then)

    def _step(self, project):
        """A project matched to its footage keeps that motion, unless its guides are being edited."""
        guides = cmds.objExists("|izanagi_guides") and cmds.getAttr("|izanagi_guides.project") == project
        matched = all(os.path.isfile(os.path.join(project, f)) for f in ("match.npz", "solved.pkl"))
        return "match" if matched and not guides else "bind"

    def _name(self):
        name = "".join(c if c.isalnum() or c == "_" else "_" for c in cmds.textFieldGrp(self.name, query=True, text=True)) or "izanagi"
        return "_" + name if name[0].isdigit() else name

    def check(self):
        if isinstance(self.built, advanced_skeleton.Built) and cmds.objExists(self.built.mesh):
            for label, worst, mean, passed in advanced_skeleton.check_rig(self.built):
                self.log("%s  %s: skin %.2f cm from the solver's result on average, %.2f at worst" % ("PASS" if passed else "FAIL", label, mean, worst))
            return
        if not self.built or not cmds.objExists(getattr(self.built, "top", self.built.mesh)):
            raise RuntimeError("Build a rig in this session first.")
        for label, worst, passed in build.check_rig(self.built):
            self.log("%s  %s: worst point %.3f cm away from the solver's result" % ("PASS" if passed else "FAIL", label, worst))

    def _as_rig(self):
        if not isinstance(self.built, advanced_skeleton.Built) or not cmds.objExists(self.built.mesh):
            self.built = advanced_skeleton.adopt()  # a scene that was saved and opened again
            if not self.built:
                raise RuntimeError("Build with Advanced Skeleton first.")
        return self.built, advanced_skeleton.Reader(self.built.project, "standing")["size"]

    def audit(self):
        built, size = self._as_rig()
        production.audit(built, size, self.log)

    def reduce(self):
        built, size = self._as_rig()
        before, after = production.reduce_keys(size, built.start, built.start + (built.frames - 1) * built.step)
        self.log("Keys: %d, now %d" % (before, after))
        self.check()

    def pick_as(self):
        found = cmds.fileDialog2(fileMode=3, caption="Folder of AdvancedSkeleton.mel")
        if found:
            if not os.path.isfile(os.path.join(found[0], "AdvancedSkeleton.mel")):
                raise RuntimeError("AdvancedSkeleton.mel is not in that folder.")
            cmds.optionVar(stringValue=(advanced_skeleton.OPTION, found[0]))
            cmds.textFieldButtonGrp(self.as_folder, edit=True, text=found[0])

    def build_as(self, project=None):
        self._need_solver()
        project = project or self.project()
        if not advanced_skeleton.find():
            raise RuntimeError("Choose the folder of Advanced Skeleton first.")
        if not os.path.isfile(os.path.join(project, "skeleton.json")):
            raise RuntimeError("Detect the skeleton first.")
        if cmds.objExists("|izanagi_guides") and cmds.getAttr("|izanagi_guides.project") == project:
            build.read_guides(project)
        step = self._step(project)

        def then():
            if not os.path.isfile(os.path.join(project, "standing.json")):
                raise RuntimeError("This body has no symmetric standing pose: build the IZANAGI rig.")
            build.delete_guides()
            quads = max(0, cmds.intFieldGrp(self.quads, query=True, value1=True))
            if quads == 10000 and os.path.isfile(os.path.join(project, "turntable.json")):
                quads = 30000  # the locks of its fur are in this body: they need more
            self.built = advanced_skeleton.build_rig(project, self._name(), log=self.log, quads=quads,
                                                     preroll=max(0, cmds.intFieldGrp(self.before, query=True, value1=True)))
            self.check()
            cmds.viewFit(self.built.mesh)
            if not (cmds.checkBoxGrp(self.paint, query=True, value1=True) and self.texture()):
                self.guide.rig_done()
        self._start(jobs.solver_command(step, "--project", project), jobs.solver_environment(), then)

    def texture(self):
        built = self.built
        if not (os.path.isfile(os.path.join(built.project, "cut.npz")) and cmds.polyEvaluate(built.mesh, uvcoord=True)):
            return False  # not locked to footage, or not the clean mesh
        if not jobs.paint_ready():
            self.log("No texture yet: press the orange button of the texture part, then build again.")
            return False
        self.log("Painting the footage on the clean mesh")
        texture.export(built)

        def then():
            if cmds.objExists(built.mesh):
                texture.apply(built.mesh, os.path.join(built.project, "texture.png"), self._name())
                self.log("Textured. The picture is texture.png in %s" % built.project)
            self.guide.rig_done()
        self._start(jobs.footage_command("texture.py", "--project", built.project), jobs.footage_environment(), then)
        return True
