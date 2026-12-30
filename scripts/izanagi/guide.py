"""The window that opens first: five steps, one at a time, in plain words. One button is gold: that is the next one to
press. Every button calls the same functions as the full window behind 'All the options'."""
import glob
import json
import os
import re
import shutil
import subprocess
import time
import webbrowser

import maya.cmds as cmds
import maya.OpenMayaUI as omui1

from . import __author__, __version__, advanced_skeleton, agent, jobs, teach

try:
    from PySide6 import QtCore, QtGui, QtWidgets
    from shiboken6 import wrapInstance
except ImportError:  # Maya 2024 and older
    from PySide2 import QtCore, QtGui, QtWidgets
    from shiboken2 import wrapInstance

STEPS = ("Video", "Mesh", "Rig", "Check", "Skin")
KINDS = (("Find out by itself", "auto"), ("An animal on four legs", "quadruped"), ("A person", "biped"), ("A bird", "bird"),
         ("A dinosaur", "dinosaur"), ("A snake", "serpent"), ("A spider or an insect", "spider"), ("An octopus", "octopus"), ("Something else", "generic"))
WEBSITE = "https://huggingface.co/spaces/facebook/ActionMeshV2"
AS_WEBSITE = "https://animationstudios.com.au/advanced-skeleton/"

# What the tools print, what a person reads, and how far the bar is by then. (a, b): the bar moves on with the two numbers.
STORY = {
    "install": ((r"download (\d+)% of track", "Downloading the AI that follows a spot", (.4, .85)), (r"download (\d+)% of animal", "Downloading the AI that knows animals", (.85, .97)),
                (r"Installing collected", "Putting them in place", .3), (r"Collecting|Downloading .*whl", "Downloading the tools", .08)),
    "cut": ((r"Downloading the cut-out", "Downloading one more tool. This happens once", .01), (r"cut-out (\d+)/(\d+)", "Cutting out the animal", (.02, .5)), (r"background check (\d+)/(\d+)", "Looking at the edges again", (.5, .68)),
            (r"camera", "Reading how the camera moves", .75), (r"check_every_frame", "Done", 1.)),
    "mesh": ((r"from all sides", "Done", 1.), (r"^closed", "Closing it", .5), (r"^repaired:", "Reading your repaired mesh", .15), (r"moving the repaired mesh (\d+)/(\d+)", "Giving it the motion of the old one", (.2, .95)), (r"Saved", "Done", 1.)),
    "body": ((r"^the motion of the old", "Reading how your animal moves", .02), (r"Skin weights", "Reading how your animal moves", .15), (r"pass 1/3", "Reading how your animal moves", .25), (r"pass 2/3", "Reading how your animal moves", .4),
             (r"pass 3/3", "Reading how your animal moves", .55), (r"Animation:", "Reading how your animal moves", .7), (r"^the joints of the clean", "Finding the joints of the new body", .78),
             (r"^the feet", "Putting the feet on the ground", .92), (r"^Kept", "Keeping it for the next time", .9), (r"^The new body moves", "Done", 1.)),
    "around": ((r"Downloading the cut-out", "Downloading one more tool. This happens once", .01), (r"cut-out (\d+)/(\d+)", "Cutting out the animal", (.02, .7)), (r"best picture (\d+)/(\d+)", "Looking for the best picture", (.7, .97)), (r"^Give", "Done", 1.),
               (r"^cleaned", "Cleaning the mesh", .1), (r"looking around it (\d+)/(\d+)", "Finding out how the camera goes around it", (.12, .35)), (r"^camera (\d+)/(\d+)", "Finding out how the camera goes around it", (.35, .7)),
               (r"^the joints:", "Finding the joints", .72), (r"Skin weights", "Finding the joints", .8), (r"^The body", "Done", 1.)),
    "rig": ((r"download (\d+)% of depth", "Downloading one more tool. This happens once", (0., .02)), (r"triangles", "Reading the mesh", .02), (r"Body type: (\w+)", "Finding the skeleton", .05), (r"Skin weights", "Making the skin", .08),
            (r"pass 2/3", "Making the skin", .13), (r"pass 3/3", "Making the skin", .18), (r"Animation:", "Copying the motion", .24),
            (r"Locking the rig", "Sticking the rig to your video. This is the long part", .32), (r"reading the depth (\d+)/(\d+)", "Seeing how far everything is", (.33, .37)),
            (r"following the legs: frame (\d+)/(\d+)", "Following every leg through your video", (.40, .62)), (r"^round", "Putting the feet on the ground", .70), (r"^the feet are put", "Putting the new body on", .8), (r"^the new body covers", "Pulling the new body to your video", .84), (r"looking at the animal", "Looking where the paws are", .86), (r"template fitted", "Building the controls", .88),
            (r"Clean mesh", "Cleaning the mesh", .90), (r"Motion on the controls", "Putting the motion on the controls", .94),
            (r"Painting", "Painting your video on the skin", .97), (r"Textured", "Done", 1.)),
    "fix": ((r"download (\d+)%", "Downloading. This happens once", (0., .3)), (r"looking at the animal (\d+)/(\d+)", "Looking at the legs and the head", (.3, .5)),
            (r"^ *(\d+)  marks", "Correcting the motion", (.5, .85)), (r"Same body", "Putting it on your rig", .9), (r"New motion", "Done", 1.)),
    "follow": ((r"download (\d+)%", "Downloading. This happens once", (0., .5)), (r"^following (\d+)/(\d+)", "Following the spot through the video", (.05, .95)), (r"Following", "Following the spot through the video", .03), (r"followed on", "Done", 1.)),
    "learn": ((r"Reading the motion", "Reading how it moves", .3), (r"Body type", "Finding its own joints in your rig", .4), (r"This rig|Recognised", "Comparing", .8), (r"Lessons", "Done", 1.)),
    "look": ((r"places to look|Nothing stands", "Done", 1.),),
    "paint": ((r"sheet", "Taking pictures of your character", .1), (r"[Ss]end|[Aa]sk", "The AI is painting", .3), (r"[Pp]aint", "Putting it on the skin", .8), (r"On the mesh", "Done", 1.))}
# What went wrong, in plain words.
SORRY = (("Pick the footage", "Choose a video first."), ("Pick an animated.glb", "The moving mesh is missing. Go back to step 2."),
         ("not in the same place", "Your repaired mesh was moved or made larger or smaller. Leave it where it is, and save it again."), ("no skin at that place", "There is nothing at that place. Click on the body."), ("not for a snake", "A new body does not work for a snake, an octopus or an unknown creature yet. Close the holes with a click, or repair it yourself."), ("not the same kind of animal", "These two are not the same kind of animal. Pick another body."), ("holds no mesh", "There is no mesh in that file."),
         ("Advanced Skeleton first", "Advanced Skeleton is missing. See step 3."), ("already has an Advanced Skeleton", "This scene already has a rig. Start in a new scene."),
         ("Look through the shot camera", "Press 'Start dragging' again: it puts you back in the camera of the video."), ("locked to its footage", "This only works for a rig that was made from your own video, in step 1."),
         ("Select the skinned mesh", "Click the mesh of your finished rig in Maya first. Then press this again."), ("no skinCluster", "This mesh has no skin on it. Click the mesh of a finished rig."),
         ("too different", "This rig is too different from what IZANAGI makes. It learned nothing from it."), ("already running", "One moment, IZANAGI is still busy."), ("out of memory", "Your computer ran out of memory. Close other programs and try again."))


def plain(place, time):
    """A place that needs a look, as (line for the list, what to do)."""
    name = re.sub(r" \d+$", "", place["name"])
    a, b = "%g" % time(place["from"]), "%g" % time(place["to"])
    what, tip = place["what"], "Press <b>Fix it by hand</b>, and drag it on the frame before the jump and on the frame after it."
    if what.startswith("off"):
        what, tip = "is in the wrong place", "The rig sticks out of the animal here. Press <b>Fix it by hand</b>, and drag it to its place."
    elif what.startswith("leans"):
        tip = "Does the animal really do that? If not, press <b>Fix it by hand</b>, and drag the eye and the nose to their place."
    if place["part"] == "body":
        tip = "Is there a cut in your video here? If not, drag the chest and the hips to their place."
    return "%s   %s %s" % ("Frame " + a if a == b else "Frames %s to %s" % (a, b), name, what), tip


NAME = "izanagiGuide"
STYLE = """
QWidget#izanagiGuide { background: #29292c; }
QLabel { color: #d6d6d6; font-size: 14px; }
QLabel[kind="title"] { color: #ffffff; font-size: 24px; font-weight: 700; }
QLabel[kind="head"] { color: #ffffff; font-size: 16px; font-weight: 700; }
QLabel[kind="quiet"] { color: #969699; font-size: 12px; }
QLabel[kind="now"] { color: #e7b355; font-size: 13px; }
QLabel[kind="bad"] { color: #ff9a8a; font-size: 13px; }
QPushButton { background: #3c3c41; color: #ececec; border: none; border-radius: 8px; font-size: 14px; padding: 9px 14px; }
QPushButton:hover { background: #4a4a50; }
QPushButton:pressed { background: #323236; }
QPushButton:disabled { background: #303033; color: #6d6d70; }
QPushButton[main="true"] { background: #e7b355; color: #1b1b1b; font-weight: 700; font-size: 16px; padding: 13px 14px; }
QPushButton[main="true"]:hover { background: #f2c26a; }
QPushButton[main="true"]:disabled { background: #4b4230; color: #8d8573; }
QPushButton[kind="link"] { background: transparent; color: #a3a3a7; font-size: 12px; padding: 3px 0; text-align: left; }
QPushButton[kind="link"]:hover { color: #ffffff; }
QPushButton[kind="step"] { background: transparent; color: #7c7c80; font-size: 12px; padding: 6px 2px 7px 2px; border-radius: 0; border-bottom: 3px solid #3c3c41; }
QPushButton[kind="step"][state="now"] { color: #ffffff; font-weight: 700; border-bottom: 3px solid #e7b355; }
QPushButton[kind="step"][state="done"] { color: #8fce9c; border-bottom: 3px solid #5f9c6d; }
QLineEdit, QComboBox { background: #1e1e20; color: #e6e6e6; border: 1px solid #3c3c41; border-radius: 6px; padding: 8px; font-size: 14px; }
QListWidget { background: #1e1e20; color: #e6e6e6; border: 1px solid #3c3c41; border-radius: 6px; font-size: 13px; }
QListWidget::item { padding: 4px; }
QListWidget::item:selected { background: #6b5426; color: #ffffff; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: #55555b; border-radius: 3px; min-height: 24px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QProgressBar { background: #1e1e20; border: none; border-radius: 4px; }
QProgressBar::chunk { background: #e7b355; border-radius: 4px; }
QFrame[kind="line"] { background: #3a3a3e; max-height: 1px; min-height: 1px; }
"""


class Where(QtWidgets.QDialog):
    """Four pictures of the video, one after the other. A box is dragged around the animal on each."""

    def __init__(self, parent, frames, first=0):
        QtWidgets.QDialog.__init__(self, parent)
        self.setWindowTitle("Where is your animal?")
        self.frames, self.first, self.boxes, self.at, self.start, self.end = frames, first, [], 0, None, None
        self.words, self.view = QtWidgets.QLabel(), QtWidgets.QLabel()
        self.view.setCursor(QtCore.Qt.CrossCursor)
        page = QtWidgets.QVBoxLayout(self)
        page.addWidget(self.words)
        page.addWidget(self.view)
        self.view.mousePressEvent = self.press
        self.view.mouseMoveEvent = self.move_
        self.view.mouseReleaseEvent = self.release
        self.turn()

    def turn(self):
        T = len(self.frames)
        self.times = sorted({0, T // 3, 2 * T // 3, T - 1})
        self.picture = QtGui.QPixmap(self.frames[self.times[self.at]])
        self.scale = min(1., 900. / max(self.picture.width(), 1), 620. / max(self.picture.height(), 1))
        self.start = self.end = None
        self.words.setText("<span style='font-size:14px'>Drag a box around <b>your animal</b>, all of it, with its feet and tail. Picture %d of %d.</span>" % (self.at + 1, len(self.times)))
        self.paint()

    def paint(self):
        image = self.picture.scaled(self.picture.size() * self.scale, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
        if self.start is not None:
            painter = QtGui.QPainter(image)
            painter.setPen(QtGui.QPen(QtGui.QColor("#E7B355"), 3))
            painter.drawRect(QtCore.QRect(self.start, self.end).normalized())
            painter.end()
        self.view.setPixmap(image)
        self.view.setFixedSize(image.size())

    def press(self, event):
        self.start = self.end = event.pos()
        self.paint()

    def move_(self, event):
        if self.start is not None:
            self.end = event.pos()
            self.paint()

    def release(self, event):
        if self.start is None:
            return
        self.end = event.pos()
        box = QtCore.QRect(self.start, self.end).normalized().intersected(self.view.rect())
        if box.width() < 12 or box.height() < 12:  # a click, no box
            self.start = None
            return self.paint()
        self.boxes.append("%d:%d,%d,%d,%d" % ((self.first + self.times[self.at],) + tuple(round(v / self.scale) for v in (box.left(), box.top(), box.right(), box.bottom()))))
        self.at += 1
        self.turn() if self.at < len(self.times) else self.accept()


class Guide(QtWidgets.QWidget):
    def __init__(self, window):
        main = wrapInstance(int(omui1.MQtUtil.mainWindow()), QtWidgets.QWidget)
        for old in main.findChildren(QtWidgets.QWidget, NAME):
            old.setParent(None)
            old.deleteLater()
        QtWidgets.QWidget.__init__(self, main, QtCore.Qt.Window)
        self.setObjectName(NAME)
        self.setWindowTitle("IZANAGI %s, by %s" % (__version__, __author__))
        self.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        self.setStyleSheet(STYLE)
        self.setFixedWidth(440)
        self.w, self.task, self.began, self.share, self.now, self.why, self.step, self.reached = window, None, 0., 0., "", "", 1, 1
        self.asked = 0.  # when an agent got the mesh
        self.holes, self.side, self.big, self.trying = [], None, "", False
        page = QtWidgets.QVBoxLayout(self)
        page.setContentsMargins(22, 14, 22, 12)
        page.setSpacing(0)
        bar = QtWidgets.QHBoxLayout()
        bar.setSpacing(0)
        self.tabs = []
        for i, t in enumerate(STEPS, 1):
            b = self._button("%d  %s" % (i, t), lambda i=i: self.go(i), kind="step")
            bar.addWidget(b, 1)
            self.tabs.append(b)
        self.bar = QtWidgets.QWidget()
        bar.setContentsMargins(0, 0, 0, 0)
        self.bar.setLayout(bar)
        page.addWidget(self.bar)
        page.addSpacing(18)
        self.cards = [self._welcome(), self._video(), self._mesh(), self._rig(), self._check(), self._skin()]
        for c in self.cards:
            page.addWidget(c)
        page.addSpacing(14)
        self.words = self._label("", "now")
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(8)
        self.halt = self._button("Stop", window.stop, kind="link")
        for x in (self.words, self.progress, self.halt):
            page.addWidget(x)
            page.addSpacing(5)
        page.addStretch(1)
        page.addSpacing(8)
        page.addWidget(self._line())
        page.addSpacing(4)
        page.addWidget(self._box([self._button("Work with an AI agent", self.partner, kind="link", note="Claude Code, Codex and others: they do the steps with you."),
                                  self._button("All the options", window.show_all, kind="link", note="The full window, with every setting.")]))
        self.progress.hide()
        self.halt.hide()
        self.clock = QtCore.QTimer(self)
        self.clock.timeout.connect(self._tick)
        self.go(self._first() if jobs.ready() and jobs.footage_ready() else 0)

    # ---------------------------------------------------------- pieces

    def _label(self, text, kind="text"):
        x = QtWidgets.QLabel(text)
        x.setWordWrap(True)
        x.setTextFormat(QtCore.Qt.RichText)
        x.setProperty("kind", kind)
        return x

    def _line(self):
        x = QtWidgets.QFrame()
        x.setProperty("kind", "line")
        return x

    def _button(self, text, method, main=False, kind="", note=""):
        b = QtWidgets.QPushButton(text)
        b.setProperty("main", main)
        b.setProperty("kind", kind)
        b.setCursor(QtCore.Qt.PointingHandCursor)
        b.setToolTip(note)
        b.setFocusPolicy(QtCore.Qt.NoFocus)
        b.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        run = self.w._safe(method)
        b.clicked.connect(lambda *_: run())
        return b

    def _box(self, *things, **more):
        """Things below one another; a list goes side by side."""
        box = QtWidgets.QWidget()
        page = QtWidgets.QVBoxLayout(box)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(more.get("space", 10))
        for t in things:
            if isinstance(t, int):
                page.addSpacing(t)
            elif isinstance(t, list):
                row = QtWidgets.QHBoxLayout()
                row.setSpacing(8)
                for q in t:
                    row.addWidget(q, 1 if not isinstance(q, QtWidgets.QLabel) else 0)
                page.addLayout(row)
            else:
                page.addWidget(t)
        return box

    def _gold(self, button, among):
        """This one is next."""
        for b in among:
            b.setProperty("main", b is button)
            b.style().unpolish(b)
            b.style().polish(b)
        self._fit()

    def _fit(self):
        """As high as this step needs, words that take two lines included."""
        page = self.layout()
        page.activate()
        self.resize(440, max(420, page.totalHeightForWidth(440) if page.hasHeightForWidth() else page.totalSizeHint().height()))

    # ---------------------------------------------------------- the cards

    def _welcome(self):
        self.first = self._label("First it gets its tools. You do this <b>once</b>. It downloads about 3&nbsp;GB and takes a few minutes.")
        return self._box(self._label("Welcome", "title"),
                         self._label("IZANAGI turns a video into a character that you can animate."),
                         self.first, 4,
                         self._button("Get IZANAGI ready", self.install, True),
                         self._label("Three of the tools are AI models: TAPNext++ by Google, Depth Anything V2, and SuperAnimal by the Mathis Lab. SuperAnimal is for research, not for paid work.", "quiet"))

    def _video(self):
        self.film = self._label("", "head")
        self.film.hide()
        self.choose = self._button("Choose a video", self.pick_video, True)
        self.cutting = self._button("Cut it out", self.cut)
        self.cutting.setEnabled(False)
        self.picture = QtWidgets.QLabel()
        self.picture.setAlignment(QtCore.Qt.AlignCenter)
        self.fine = self._button("Yes, go on", lambda: self.go(2))
        self.look = self._box(self.picture, self._label("Is the <b>whole</b> animal in <b>every</b> picture, and nobody else? If not, press No and show it where your animal is."), [self.fine, self._button("No", self.bad_cut)])
        self.look.hide()
        return self._box(self._label("Choose your video", "title"),
                         self._label("One animal or one person, 3 to 6 seconds.<br>Sharp pictures. No motion blur. Nothing in front."), 2, self.film, self.choose, self.cutting,
                         self._label("Cutting out takes a few minutes. IZANAGI removes the background and reads how the camera moves.", "quiet"), self.look,
                         self._button("I already have a moving mesh (.glb)", self.have_mesh, kind="link"))

    def _mesh(self):
        self.three = [self._button("Open the website", self.website, True), self._button("Show me the file", self.show_file), self._button("Choose the result", self.pick_mesh)]
        self.making_mesh = self._box(self._label("The website of <b>ActionMesh V2</b>, by Meta, turns your video into a 3D body that moves."), 2,
                         self._label("1. &nbsp;Go there", "head"), self.three[0],
                         self._label("2. &nbsp;Give it the file <span style='color:#e7b355'>for_actionmesh.mp4</span>", "head"), self.three[1],
                         self._label("3. &nbsp;Download the result and show it to IZANAGI", "head"), self.three[2],
                         self._label("ActionMesh V2 is for non-commercial research only.", "quiet"))
        self.shape = QtWidgets.QLabel()
        self.shape.setAlignment(QtCore.Qt.AlignCenter)
        self.shape.mousePressEvent = lambda event: self.w._safe(lambda: self.pressed(event))()
        self.ask = self._label("")
        self.whole = self._button("Yes, go on", self.as_it_is, True)
        self.judge = self._box([self.whole, self._button("No, repair it", self.how_bad)],
                               [self._button("Make it bigger", lambda: jobs.show(self.big), kind="link"), self._button("Choose another mesh", self.other_mesh, kind="link")])
        self.how = self._box(self._button("Give it a new body", self.new_body, True, note="Only the motion of this mesh stays."),
                             self._button("Close a small hole", self.torn), self._button("I repair it myself", self.by_eye_too, kind="link"))
        self.shelf = QtWidgets.QListWidget()
        self.shelf.setViewMode(QtWidgets.QListView.IconMode)
        self.shelf.setMovement(QtWidgets.QListView.Static)
        self.shelf.setResizeMode(QtWidgets.QListView.Adjust)
        self.shelf.setIconSize(QtCore.QSize(112, 84))
        self.shelf.setGridSize(QtCore.QSize(122, 112))
        self.shelf.setFixedHeight(236)
        self.shelf.itemClicked.connect(lambda item: self.w._safe(lambda: self.dress(item.data(QtCore.Qt.UserRole)))())
        self.closet = self._box(self._label("Pick a good body of the <b>same kind</b> of animal. IZANAGI puts the motion of yours on it."), self.shelf,
                                self._button("Use a 360 video of it", self.all_around, note="Optional, if you have one: the camera goes around the animal while it stands still. Good for the shape and the skin."),
                                self._button("Use my own 3D model", self.own_body, note="Any clean model of the same kind of animal, standing or walking. GLB."),
                                [self._button("Let an AI agent rebuild it", self.agent, kind="link", note="Claude Code, Codex, or any other that can run programs and look at pictures."), self._button("Back to the picture", self.back_to_mesh, kind="link")])
        self.four = [self._button("Choose the 360 video", self.pick_around, True), self._button("Open the website", self.website_around), self._button("Show me the file", self.show_around), self._button("Choose the result", self.pick_around_mesh)]
        self.circle = self._box(self._label("The shape and the skin come from a video where the camera goes <b>around</b> your animal. The motion stays the one of your shot."),
                                self._label("1. &nbsp;The animal stands still, all of it in the picture", "head"), self.four[0],
                                self._label("2. &nbsp;Give the website the file <span style='color:#e7b355'>for_actionmesh_360.mp4</span>", "head"), [self.four[1], self.four[2]],
                                self._label("3. &nbsp;Download the result and show it to IZANAGI", "head"), self.four[3], self._button("Back", self.new_body, kind="link"))
        self.dressed = self._box([self._button("I like it, go on", self.keep_body, True), self._button("Another body", self.new_body)])
        self.closed = self._button("It is whole, go on", self.keep_healed)
        self.mend = self._box([self.closed, self._button("Undo", self.undo_heal)],
                              [self._button("Show the other sides", self.other_sides, kind="link"), self._button("Back", self.how_bad, kind="link")])
        self.by_eye = self._box(self._label("1. &nbsp;Repair it in ZBrush or Maya", "head"), self._label("Leave it in its place and at its size. Save it as OBJ."), self._button("Save it for repair", self.save_mesh),
                                self._label("2. &nbsp;Give it back", "head"), self._button("Use my repaired mesh", self.use_mesh), self._button("Back to the picture", self.back_to_mesh, kind="link"))
        self.seen = self._box(self.shape, self.ask, self.judge, self.how, self.mend, self.by_eye, self.closet, self.circle, self.dressed)
        self.seen.hide()
        return self._box(self._label("Make the moving mesh", "title"), self.making_mesh, self.seen)

    def _rig(self):
        self.kind = QtWidgets.QComboBox()
        for label, value in KINDS:
            self.kind.addItem(label, value)
        self.need = self._box(self._label("<b>One thing is missing: Advanced Skeleton.</b><br>It makes the controls. It is free for private use."),
                              [self._button("Open its website", lambda: webbrowser.open(AS_WEBSITE)), self._button("Show its folder", self.find_as)])
        self.making = self._button("Make my rig", self.rig, True)
        return self._box(self._label("Make the rig", "title"), self._label("IZANAGI finds the skeleton, makes the skin, copies the motion and builds the controls."), 2,
                         [self._label("What is it?"), self.kind], self.need, 2, self.making,
                         self._label("About 5 minutes, plus 10 seconds for every frame of your video. You can do something else meanwhile. It starts in a new scene.", "quiet"))

    def _check(self):
        self.two = [self._button("Play", self.play, True), self._button("I like it, go on", lambda: self.go(5))]
        self.list = QtWidgets.QListWidget()
        self.list.setFixedHeight(112)
        self.list.itemClicked.connect(lambda *_: self.w._safe(self.jump)())
        self.list.hide()
        self.auto = self._box(self._button("Fix it for me", self.auto_fix, note="An AI finds the legs and the head in your video and corrects the rig where it is off."),
                              self._label("An AI looks at the legs and the head. It takes a few minutes.", "quiet"), space=5)
        self.steps3 = [self._button("Start dragging", self.drag, True), self._button("Follow it", self.follow), self._button("Correct the rig", self.solve)]
        self.hand = self._box(self._label("1. &nbsp;Drag a spot to its place in the video", "head"), self._label("Press on the rig, drag, let go. Do it on two or three frames."), self.steps3[0],
                              self._label("2. &nbsp;Let it follow that spot", "head"), self.steps3[1], self._label("3. &nbsp;Correct the rig", "head"), self.steps3[2], space=7)
        self.hand.hide()
        self.repair = self._box(self._line(), 2, self._label("Does something jump, or sit in the wrong place?", "head"), self.auto,
                                [self._button("Show me where", self.where, note="Compares the rig with your video on every frame."), self._button("Fix it by hand", self.by_hand)],
                                self.list, self.hand, [self._button("See it from three sides", self.three_sides, kind="link", note="From the front, the side and the top, with its centre of gravity: what the camera of your video cannot see."),
                                                       self._button("Undo all fixes", self.undo, kind="link")])
        return self._box(self._label("Look at it", "title"), self._label("Play it a few times. If you like it, go on."), 2, self.two, self.repair)

    def _skin(self):
        self.subject = QtWidgets.QLineEdit()
        self.subject.setPlaceholderText("What is it? For example: brown dog")
        self.moving = self._button("Move the joints", self.move_joints, note="The skeleton as joints that you can move, in a new scene.")
        self.taught = self._label("", "quiet")
        self._count()
        return self._box(self._label("Your rig is ready", "title"),
                         self._label("<span style='color:#6aa0ff'><b>Blue</b></span> is the left side, <span style='color:#ff6a70'><b>red</b></span> is the right, "
                                     "<span style='color:#f0dc5a'><b>yellow</b></span> is the middle.<br>Grab a colour and move it."), 2,
                         self._button("Try it: turn the head", self.try_it, True),
                         self._label("Your changes go on the layer <b>tweaks</b>. Delete that layer and the original is back.", "quiet"), 4, self._line(), 2,
                         self._label("A sharper skin, if you want", "head"), self._label("It already wears the colours of your video. An AI can paint it again."), self.subject,
                         [self._button("Paint it with AI", self.paint), self._button("Video / AI", self.w.ai_switch, note="Shows one skin or the other.")],
                         self._label("The picture is charged to your own Google or OpenAI account.", "quiet"), 4, self._line(), 2,
                         self._label("Teach IZANAGI", "head"),
                         self._label("Not quite right? Move its joints, paint its weights, or correct its motion with pins and keys. Then say it is right. <b>The next one starts from what it learned.</b>"),
                         [self.moving, self._button("This rig is right", self.teach, note="IZANAGI remembers what you changed. It stays on this computer.")], self.taught,
                         self._button("Keep this body for the next video", self.shelve, kind="link", note="When a mesh comes out bad, its motion can go on this body."),
                         self._button("Feed it a rig I made before", self.feed, kind="link", note="Select the skinned mesh of any finished rig first."), self._button("Start with another video", self.again, kind="link"))

    # ---------------------------------------------------------- from step to step

    def _first(self):
        """The step to open with: a scene with a rig, a mesh that is there already, or the start."""
        try:
            if advanced_skeleton.adopt():
                return 4
        except Exception:  # a rig of an older version
            pass
        plate = self.w._text(self.w.plate)
        if plate and os.path.isfile(plate):
            self._chosen(plate)
            made = [f for f in (os.path.join(self.folder(), n) for n in ("animated.glb", "repaired.npz")) if os.path.isfile(f)]
            if made:
                self.w._put(self.w.glb, max(made, key=os.path.getmtime))
                return 3
            if os.path.isfile(os.path.join(self.folder(), "for_actionmesh.mp4")):
                return 2
        return 1

    def go(self, k):
        if k and not (jobs.ready() and jobs.footage_ready()):
            k = 0
            if os.path.isdir(os.path.join(jobs.footage_libraries(), "torch")):  # an earlier version left one small thing to get
                self.first.setText("One small tool is new: with it, IZANAGI uses your <b>graphics card</b>. 25&nbsp;MB, less than a minute.")
        self.step, self.reached = k, max(self.reached, k)
        for i, c in enumerate(self.cards):
            c.setVisible(i == k)
        self.bar.setVisible(k > 0)
        for i, b in enumerate(self.tabs, 1):
            b.setText(("%d  %s" if i >= self.reached or i == k else "\u2713 %s%s") % ((i, STEPS[i - 1]) if i >= self.reached or i == k else ("", STEPS[i - 1])))
            b.setProperty("state", "now" if i == k else "done" if i < self.reached else "later")
            b.style().unpolish(b)
            b.style().polish(b)
        if k == 3:
            missing = not advanced_skeleton.find()
            self.need.setVisible(missing)
            self.making.setEnabled(not missing)
        if k == 4:
            kind, locked = self.w.what_is_it()
            self.repair.setVisible(locked)
            self.auto.setVisible(kind == "quadruped")
        if not self.task:
            self.tell("")
        self._fit()

    def tell(self, text, bad=False):
        self.words.setText(text)
        self.words.setVisible(bool(text))
        self.words.setProperty("kind", "bad" if bad else "now")
        self.words.style().unpolish(self.words)
        self.words.style().polish(self.words)
        self._fit()

    # ---------------------------------------------------------- while something runs

    def start(self, task):
        self.task, self.began, self.share, self.now, self.why = task, time.time(), 0., "", ""
        self.progress.setValue(0)
        self.progress.show()
        self.halt.show()
        for c in self.cards:
            c.setEnabled(False)
        self.clock.start(1000)
        self._tick()
        self._fit()  # room for the bar, also when words were there already

    def heard(self, line):
        """Every line that the tools print comes by here."""
        if "ERROR: " in line:
            self.why = line.split("ERROR: ", 1)[1]
        for pattern, words, share in STORY.get(self.task, ()):
            m = re.search(pattern, line)
            if not m:
                continue
            if isinstance(share, tuple):
                n = float(m.group(1)) / float(m.group(2) if m.lastindex > 1 else 100 if "%" in pattern else 260)
                share = share[0] + (share[1] - share[0]) * min(1., n)
            self.now, self.share = words, max(self.share, share)
            self._tick()
            break

    def _tick(self):
        if not self.task:
            self.clock.stop()
            return
        s = int(time.time() - self.began)
        self.share = min(.97, self.share + .0004)  # it never stands still
        self.progress.setValue(int(1000 * self.share))
        text = "%s... &nbsp;<span style='color:#969699'>%d:%02d</span>" % (self.now or "Starting", s // 60, s % 60)
        if self.words.isVisible() and self.words.property("kind") == "now":
            self.words.setText(text)
        else:
            self.tell(text)

    def stop(self):
        self.task = None
        self.clock.stop()
        self.progress.hide()
        self.halt.hide()
        for c in self.cards:
            c.setEnabled(True)

    def failed(self, stopped=False):
        if self.trying:  # that click changed nothing
            self.trying = False
            self.holes.pop()
        if self.task:
            self.stop()
            known = next((words for part, words in SORRY if part in self.why), "That did not work. <b>All the options</b> shows why, at the bottom.")
            self.tell("Stopped." if stopped else known, not stopped)

    def sorry(self, error):
        """An error, in plain words."""
        text = str(error)
        if not self.w.job:
            self.stop()
        self.tell(next((words for part, words in SORRY if part in text), text), True)

    def fixed(self, text="Done. Play it again."):
        self.stop()
        self.tell(text)

    # ---------------------------------------------------------- what the buttons do

    def install(self):
        self.start("install")
        last = lambda: self.w.install_models(self.installed)
        rest = lambda: last() if jobs.footage_ready() else self.w.install_footage(last)
        rest() if jobs.ready() else self.w.install(rest)

    def installed(self):
        self.stop()
        self.go(self._first())
        self.tell("Ready.")

    def _chosen(self, path):
        self.film.setText(os.path.basename(path))
        self.film.show()
        self.choose.setText("Choose another video")
        self.cutting.setEnabled(True)
        self.look.hide()
        self.seen.hide()
        self.making_mesh.show()
        self._gold(self.cutting, (self.choose, self.cutting, self.fine))

    def pick_video(self):
        found = cmds.fileDialog2(fileMode=1, dialogStyle=2, caption="Your video", fileFilter="Video (*.mp4 *.mov *.avi *.mkv *.webm)")
        if found:
            self.w._put(self.w.plate, found[0])
            self._chosen(found[0])
            self.tell("")

    def folder(self):
        plate = self.w._text(self.w.plate)
        return os.path.splitext(os.path.abspath(plate))[0] + "_izanagi" if plate else ""

    def cut(self):
        self.look.hide()
        self.w.cut(self.cut_done)
        self.start("cut")

    def cut_done(self):
        self.stop()
        image = QtGui.QPixmap(os.path.join(self.folder(), "check_every_frame.jpg"))
        if not image.isNull():
            image = image.scaledToWidth(396, QtCore.Qt.SmoothTransformation)
            self.picture.setPixmap(image.copy(0, 0, 396, min(image.height(), 330)))
        self.look.show()
        self._gold(self.fine, (self.choose, self.cutting, self.fine))
        self.tell("Cut out. Have a look.")

    def bad_cut(self):
        frames = sorted(glob.glob(os.path.join(self.folder(), "frames", "f_*.png")))
        if len(frames) > 3:  # the cut-out takes what stands out most, and that may be somebody else
            where = Where(self, frames, max(0, cmds.intFieldGrp(self.w.range, query=True, value1=True)))
            if (where.exec_ if hasattr(where, "exec_") else where.exec)():
                self.look.hide()
                self.w.cut(self.cut_done, where.boxes)
                return self.start("cut")
        self._gold(self.choose, (self.choose, self.cutting, self.fine))
        self.tell("Then try another video: sharper, with a plain background, or with an animal that stands out more.", True)

    def have_mesh(self):
        found = cmds.fileDialog2(fileMode=1, dialogStyle=2, caption="A mesh that moves", fileFilter="Moving mesh (*.glb *.npz)")
        if found:
            self.w._put(self.w.glb, found[0])
            self.look_mesh()

    def website(self):
        webbrowser.open(WEBSITE)
        self._gold(self.three[1], self.three)
        try:
            with open(os.path.join(self.folder(), "clip.json"), encoding="utf-8") as f:
                most = 46 + 15 * max(0, -(-(json.load(f)["frames"] - 46) // 15))
        except (OSError, ValueError, KeyError):
            most = 46
        self.tell("There: click <b>Video \u2192 4D</b>, then <b>+ Your own video</b>. Give it the file, %s, press <b>Animate</b>, then <b>Download animated GLB</b>."
                  % ("pull <b>Max frames</b> to <b>%d</b>" % most if most > 46 else "leave the rest as it is")
                  + (" Only \"Error\"? <b>Sign in</b> at Hugging Face first: a long clip needs that." if most > 91 else ""))

    def show_file(self):
        file = os.path.join(self.folder(), "for_actionmesh.mp4")
        if not os.path.isfile(file):
            raise RuntimeError("That file is made in step 1. Cut out your video first.")
        self._show_in_folder(file)
        self._gold(self.three[2], self.three)

    def _show_in_folder(self, file):
        if os.name == "nt":
            subprocess.Popen(["explorer", "/select,", os.path.normpath(file)])
        else:
            webbrowser.open("file://" + os.path.dirname(file))

    def pick_mesh(self):
        found = cmds.fileDialog2(fileMode=1, dialogStyle=2, caption="What ActionMesh V2 gave you", fileFilter="Moving mesh (*.glb)",
                                 startingDirectory=os.path.join(os.path.expanduser("~"), "Downloads"))
        if not found:
            return
        target = os.path.join(self.folder(), "animated.glb") if os.path.isdir(self.folder()) else found[0]
        if os.path.normcase(os.path.abspath(found[0])) != os.path.normcase(os.path.abspath(target)):
            shutil.copyfile(found[0], target)  # next to the cut-out: there the lock to the footage finds its camera
        self.w._put(self.w.glb, target)
        self.look_mesh()

    def look_mesh(self):
        """A torn face costs an hour of rigging for nothing. It takes a second to see it here."""
        self.go(2)
        self.w.mesh_tool("look", self.mesh_seen)
        self.start("mesh")

    def mesh_seen(self, file):
        self.stop()
        self.big, self.holes, self.side = file, [], None
        self.w.body("")  # another mesh, another choice
        self._show_shape(file)
        self.making_mesh.hide()
        self._only(self.judge)
        self.ask.setText("Look at the <b>face</b>, the legs and the tail. Are they whole?")
        self.seen.show()
        self._gold(self.whole, (self.whole,))
        self.tell("This is your mesh, from four sides.")

    def _only(self, box):
        """What goes, goes first: the window measures what is there."""
        for b in (self.judge, self.how, self.mend, self.by_eye, self.closet, self.circle, self.dressed):
            b.hide()
        self.shape.setVisible(box not in (self.by_eye, self.closet, self.circle))
        self.ask.setVisible(box not in (self.by_eye, self.closet, self.circle))
        box.show()

    def _show_shape(self, file):
        """The four sides, or the one that was pressed."""
        image = QtGui.QPixmap(file)
        if not image.isNull():
            if self.side is not None:
                w, h = image.width() // 2, image.height() // 2
                image = image.copy(self.side % 2 * w, self.side // 2 * h, w, h)
            self.shape.setPixmap(image.scaledToWidth(396, QtCore.Qt.SmoothTransformation))
        self.shape.setCursor(QtCore.Qt.CrossCursor if self.mend.isVisible() else QtCore.Qt.ArrowCursor)

    def other_mesh(self):
        self.seen.hide()
        self.making_mesh.show()
        self._gold(self.three[2], self.three)
        self.tell("")

    def back_to_mesh(self):
        glb = self.w._text(self.w.glb)
        made = os.path.join(os.path.dirname(os.path.abspath(glb)), "repaired.npz") if glb else ""
        if self.asked and os.path.isfile(made) and os.path.getmtime(made) > self.asked:  # the agent is done
            self.asked = 0.
            self.w._put(self.w.glb, made.replace("\\", "/"))
            return self.look_mesh()
        self.side = None
        self._only(self.judge)
        self._show_shape(self.big)
        self.ask.setText("Look at the <b>face</b>, the legs and the tail. Are they whole?")
        self._gold(self.whole, (self.whole,))
        self.tell("")

    def as_it_is(self):
        self.w.body("")
        self.go(3)

    def how_bad(self):
        self.side = None
        self._only(self.how)
        self._show_shape(self.big)
        self.ask.setText("A torn face or a bad body? Give it a <b>new body</b>: only the motion of yours stays.")
        self.tell("")

    # a new body for the motion

    def new_body(self):
        self._only(self.closet)
        self.shelf.clear()
        for kind, name, file, image in jobs.shelf():
            item = QtWidgets.QListWidgetItem(QtGui.QIcon(image), name)
            item.setData(QtCore.Qt.UserRole, (file, kind))
            item.setTextAlignment(QtCore.Qt.AlignHCenter)
            self.shelf.addItem(item)
        self.tell("")

    def dress(self, choice):
        shutil.rmtree(os.path.join(os.path.dirname(self.big), "for_the_shelf"), ignore_errors=True)
        self.chosen = choice[0]
        self.w.new_body(choice[0], choice[1], os.path.join(os.path.dirname(self.big), "new_body.jpg"), self.body_there)
        self.start("body")

    # the shape from a 360 video, the motion from the shot

    def all_around(self):
        self._only(self.circle)
        ready = os.path.isfile(self._circle_file())
        for b in self.four[2:]:
            b.setEnabled(ready)
        self._gold(self.four[1 if ready else 0], self.four)
        self.tell("")

    def _circle_file(self):
        return os.path.join(os.path.dirname(os.path.abspath(self.w._text(self.w.glb))), "turntable", "for_actionmesh_360.mp4")

    def pick_around(self):
        found = cmds.fileDialog2(fileMode=1, dialogStyle=2, caption="The 360 video", fileFilter="Video (*.mp4 *.mov *.avi *.mkv *.webm)", startingDirectory=os.path.join(os.path.expanduser("~"), "Downloads"))
        if found:
            self.w.around(found[0], self.around_there)
            self.start("around")

    def around_there(self, folder):
        self.stop()
        self.all_around()
        self.tell("Cut out. Now the website: give it the file of step 2.")

    def website_around(self):
        webbrowser.open(WEBSITE)
        self._gold(self.four[2], self.four)

    def show_around(self):
        self._show_in_folder(self._circle_file())
        self._gold(self.four[3], self.four)

    def pick_around_mesh(self):
        found = cmds.fileDialog2(fileMode=1, dialogStyle=2, caption="What ActionMesh V2 made of the 360 video", fileFilter="Mesh (*.glb)", startingDirectory=os.path.join(os.path.expanduser("~"), "Downloads"))
        if found:
            kind = self.kind.itemData(self.kind.currentIndex())
            kind = kind if kind in ("quadruped", "dinosaur", "bird", "biped") else "quadruped"
            self.w.around_body(found[0], kind, lambda file: self.dress((file, kind)))
            self.start("around")

    def own_body(self):
        found = cmds.fileDialog2(fileMode=1, dialogStyle=2, caption="Your clean model", fileFilter="3D model (*.glb)", startingDirectory=os.path.join(os.path.expanduser("~"), "Downloads"))
        if found:
            self.dress((found[0], "auto"))

    def partner(self):
        """An agent does the whole way, and Maya builds what it asks for."""
        plate = self.w._text(self.w.plate)
        agent.link()
        QtWidgets.QApplication.clipboard().setText(agent.mission(os.path.abspath(plate) if plate else ""))
        self.tell("The mission is copied. <b>Paste it</b> to your agent on this computer: Claude Code, Codex, or another that can look at pictures. Leave Maya open: your rig comes in here."
                  + ("" if plate else " It will ask you which video."))

    def agent(self):
        """A program cannot see that a face is wrong. Something that looks at pictures can."""
        self.asked = time.time()
        QtWidgets.QApplication.clipboard().setText(agent.repair(os.path.dirname(os.path.abspath(self.w._text(self.w.glb))) if self.w._text(self.w.glb) else self.folder()))
        self.tell("The mission is copied. <b>Paste it</b> to your agent on this computer: Claude Code, Codex, or another that can look at pictures. When it is done, press <b>Back to the picture</b>.")

    def body_there(self, file):
        self.stop()
        self.new = file
        self.side = None
        self._only(self.dressed)
        self._show_shape(os.path.join(os.path.dirname(self.big), "new_body.jpg"))
        self.ask.setText("The motion of yours, on a clean body. It is not cut out of your video, so its shape may differ a little.")
        self._fit()
        self.tell("")

    def keep_body(self):
        mine = os.path.join(os.path.dirname(self.big), "for_the_shelf")  # a model of your own: it is there the next time
        for name in os.listdir(mine) if os.path.isdir(mine) else ():
            os.makedirs(jobs.bodies()[1], exist_ok=True)
            shutil.move(os.path.join(mine, name), os.path.join(jobs.bodies()[1], name))
            if name.endswith(".npz"):
                self.chosen = os.path.join(jobs.bodies()[1], name)
        kind = re.split("[_.]", os.path.basename(self.chosen))[0]
        if self.kind.findData(kind) >= 0:
            self.kind.setCurrentIndex(self.kind.findData(kind))
        if os.path.isfile(os.path.join(os.path.dirname(self.big), "cam.npz")):
            self.w.body(self.chosen)  # it is put on when the old one has found its place in the video
        else:
            self.w._put(self.w.glb, self.new.replace("\\", "/"))
        self.go(3)
        self.tell("Your animal has a new body. Go on.")

    def shelve(self):
        """The body of this rig, for the next video."""
        answer = cmds.promptDialog(title="IZANAGI", message="What do you call this body?", button=["Keep it", "Cancel"], defaultButton="Keep it", cancelButton="Cancel", dismissString="Cancel")
        if answer == "Keep it":
            self.w.keep_body(cmds.promptDialog(query=True, text=True) or "my animal", lambda: self.fixed("Kept. Next time you find it under <b>give it a new body</b>."))
            self.start("body")

    def torn(self):
        self._only(self.mend)
        self._gold(None, (self.closed,))
        self.closed.setEnabled(bool(self.holes))
        self.other_sides()

    def other_sides(self):
        self.side = None
        self.ask.setText("Click on the side where you see the torn place.")
        self._show_shape(self._healed_picture() if self.holes else self.big)
        self.tell("")

    def _healed_picture(self):
        return os.path.join(os.path.dirname(self.big), "mesh_healed.jpg")

    def pressed(self, event):
        """A click on the picture: first the side, then the torn place on it."""
        if not self.mend.isVisible() or self.task or not self.shape.pixmap():
            return
        size, at = self.shape.pixmap(), event.position() if hasattr(event, "position") else event.localPos()
        x, y = at.x() - (self.shape.width() - size.width()) / 2, at.y() - (self.shape.height() - size.height()) / 2
        x, y = min(max(x / size.width(), 0), .999), min(max(y / size.height(), 0), .999)
        if self.side is None:
            self.side = int(x * 2) + 2 * int(y * 2)
            self.ask.setText("Now click on the <b>torn place</b>. IZANAGI closes it.")
            self._show_shape(self._healed_picture() if self.holes else self.big)
            self._fit()
            return
        self.holes.append("%d,%.0f,%.0f" % (self.side, x * 640, y * 480))
        self.trying = True
        self._heal()

    def _heal(self):
        places = [a for p in self.holes for a in ("--at", p)]
        self.w.mesh_tool("heal", self.healed, "--picture", self._healed_picture(), *places)
        self.start("mesh")

    def healed(self, *_):
        self.trying = False
        self.stop()
        self._show_shape(self._healed_picture())
        self.ask.setText("Is it whole now? If something is still torn, click on it.")
        self.closed.setEnabled(True)
        self._gold(self.closed, (self.closed,))
        self.tell("")

    def undo_heal(self):
        if not self.holes:
            self.how_bad()
            return
        self.holes.pop()
        if self.holes:
            self._heal()
        else:
            self._show_shape(self.big)
            self.closed.setEnabled(False)
            self._gold(None, (self.closed,))

    def keep_healed(self):
        """The closed skin gets the motion of the old one."""
        self.w.carry_over(self.kept)
        self.start("mesh")

    def kept(self):
        self.stop()
        self.go(3)
        self.tell("The repaired mesh moves like the old one. Go on.")

    def by_eye_too(self):
        self._only(self.by_eye)
        self.tell("")

    def save_mesh(self):
        self.w.mesh_tool("save", self.mesh_saved)
        self.start("mesh")

    def mesh_saved(self, file):
        self.stop()
        if os.name == "nt":
            subprocess.Popen(["explorer", "/select,", os.path.normpath(file)])
        self.tell("Saved: <b>mesh_to_repair.obj</b>")

    def use_mesh(self):
        if self.w.use_repaired(self.look_mesh):
            self.start("mesh")

    def find_as(self):
        self.w.pick_as()
        self.go(3)

    def rig(self):
        if cmds.file(query=True, modified=True) and set(cmds.ls(assemblies=True)) - {"persp", "top", "front", "side"}:
            answer = cmds.confirmDialog(title="IZANAGI", message="IZANAGI starts in a new scene.\nSave the one that is open now?", button=["Save", "Don't save", "Cancel"],
                                        defaultButton="Save", cancelButton="Cancel", dismissString="Cancel")
            if answer == "Cancel":
                return
            if answer == "Save":
                if not cmds.file(query=True, sceneName=True):
                    where = cmds.fileDialog2(fileMode=0, dialogStyle=2, caption="Save the open scene", fileFilter="Maya Binary (*.mb)")
                    if not where:
                        return
                    cmds.file(rename=where[0])
                cmds.file(save=True)
        cmds.file(new=True, force=True)
        self.w.set_kind(self.kind.currentData())
        self.w.everything()
        self.start("rig")

    def rig_done(self):
        self.stop()
        self.go(4)
        self._gold(self.two[0], self.two)
        self.tell("Your rig is ready.")

    def play(self):
        on = not cmds.play(query=True, state=True)
        cmds.play(state=on)
        self.two[0].setText("Stop" if on else "Play")
        if not on:
            self._gold(self.two[1], self.two)

    def auto_fix(self):
        if self.w.auto_fix():
            self.start("fix")

    def three_sides(self):
        """The camera of the video sees one side. A leg that swings out shows from the front."""
        project = self.w.built.project if getattr(self.w, "built", None) else self.w.project()
        file = os.path.join(project, "three_views.jpg")
        if os.path.isfile(file):
            jobs.show(file)
        else:
            self.w.find_problems()
            self.start("look")
            self.tell("One moment. Then press it again.")

    def where(self):
        self.w.find_problems()
        self.start("look")

    def places(self, places, time):
        self.stop()
        rows, self.tips = zip(*[plain(p, time) for p in places[:8]]) if places else ((), ())
        self.list.clear()
        self.list.addItems(rows)
        self.list.setVisible(bool(rows))
        self.tell("Click a line to go there." if rows else "Nothing stands out.")

    def jump(self):
        self.w.go_problem(self.list.currentRow())
        self.tell(self.tips[self.list.currentRow()])

    def by_hand(self):
        self.hand.setVisible(not self.hand.isVisible())
        self.auto.setVisible(not self.hand.isVisible() and self.w.what_is_it()[0] == "quadruped")
        if self.hand.isVisible():  # one gold button at a time
            self._gold(None, self.two)
            self._gold(self.steps3[0], self.steps3)
        self._fit()

    def drag(self):
        self.w.pin_tool()
        self._gold(self.steps3[1], self.steps3)
        self.tell("Now press on the rig and drag. The gold ring is where the spot has to be.")

    def follow(self):
        if self.w.follow_pin(True):
            self.start("follow")

    def followed(self):
        self.stop()
        self._gold(self.steps3[2], self.steps3)
        self.tell("It follows. Now correct the rig.")

    def solve(self):
        self.w.solve_pins()
        self.start("fix")

    def undo(self):
        if self.w.clear_pins():
            self.start("fix")

    def try_it(self):
        head = next((c for c in ("FKHead_M", "FKNeck_M", "FKSpine1_M", "RootX_M") if cmds.objExists(c)), None)
        if not head:
            raise RuntimeError("Make a rig first, in step 3.")
        cmds.select(head)
        cmds.setToolTo("RotateSuperContext")
        self.tell("The head is selected. Pull one of the coloured circles around it. Ctrl + Z takes it back.")

    def _count(self):
        n = teach.count()
        self.taught.setText("It has learned from <b>%d</b> of your rigs." % n if n > 1 else "It has learned from <b>1</b> of your rigs." if n else "It has not learned from any rig yet.")

    def _save_first(self):
        """False when the person changed his mind."""
        if not cmds.file(query=True, modified=True):
            return True
        answer = cmds.confirmDialog(title="IZANAGI", message="The joints open in a new scene.\nSave the one that is open now?", button=["Save", "Don't save", "Cancel"],
                                    defaultButton="Save", cancelButton="Cancel", dismissString="Cancel")
        if answer == "Save":
            if not cmds.file(query=True, sceneName=True):
                where = cmds.fileDialog2(fileMode=0, dialogStyle=2, caption="Save the open scene", fileFilter="Maya Binary (*.mb)")
                if not where:
                    return False
                cmds.file(rename=where[0])
            cmds.file(save=True)
        return answer != "Cancel"

    def move_joints(self):
        if cmds.objExists("|izanagi_guides"):  # they are open: the same button makes the rig again
            self.w.rig_again()
            self.moving.setText("Move the joints")
            self.start("rig")
            return
        if self._save_first():
            self.w.move_joints()
            self.moving.setText("Make the rig again")
            self.tell("Pick a joint and drag it: the ones below it stay where they are. Then press <b>Make the rig again</b>.")

    def teach(self):
        self.w.teach(self.learned)
        self.start("learn")

    def feed(self):
        self.w.feed(self.learned)
        self.start("learn")

    def learned(self):
        self.stop()
        self._count()
        self.tell("Learned. The next rig starts from here.")

    def paint(self):
        cmds.textFieldGrp(self.w.subject, edit=True, text=self.subject.text())
        if self.w.ai_texture():
            self.start("paint")

    def again(self):
        self.w._put(self.w.plate, "")
        self.w._put(self.w.glb, "")
        self.film.hide()
        self.look.hide()
        self.seen.hide()
        self.making_mesh.show()
        self.choose.setText("Choose a video")
        self.cutting.setEnabled(False)
        self._gold(self.choose, (self.choose, self.cutting, self.fine))
        self.reached = 1
        self.go(1)

    def here(self):
        """Brings the window forward if it is still there."""
        try:
            if not self.isVisible():
                return False
        except RuntimeError:  # Qt has deleted it
            return False
        self.showNormal()
        self.raise_()
        self.activateWindow()
        return True

    def closeEvent(self, event):
        self.clock.stop()
        self.w.close()
        event.accept()
