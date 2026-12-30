"""TAPNext++ on the graphics card, through DirectX (onnxruntime-directml): any card of the last years does it. Without one,
tap.py uses tapnext.py on the processor, which is slow. tapnextpp.onnx is the network of tapnext.py, one frame per call and
without its weights; those come from the file that models.py downloads."""
import json, os
import numpy as np

HERE, POINTS, SIZE, WIDTH, DEPTH, TOKENS = os.path.dirname(os.path.abspath(__file__)), 16, 256, 768, 12, 1024 + 16


def _part(v, how, shape):
    """One weight, or the part of it that the network asks for, the way it wants to have it."""
    if how == "decay":
        v = -8 * np.log1p(np.exp(v))
    elif how == "+1":
        v = v + 1
    elif how.startswith("row"):
        v = v[int(how[3])]
    elif how.startswith("third"):
        v = np.split(v, 3)[int(how[5])]
    return (v.T if how.endswith("T") else v).reshape(shape)


def prepare(weights):
    """The weights as onnxruntime wants them, next to the file that was downloaded. Returns the network's file."""
    folder = os.path.dirname(weights)
    data, graph, note = (os.path.join(folder, "tapnextpp." + e) for e in ("data", "onnx", "json"))
    with open(os.path.join(HERE, "tapnextpp.json")) as f:
        plan = f.read()
    table = json.loads(plan)
    if not (os.path.isfile(data) and os.path.isfile(note) and open(note).read() == plan):
        import dlls, torch
        net = torch.load(weights, map_location="cpu", weights_only=True, mmap=True)
        net = {k[len("tapnext."):] if k.startswith("tapnext.") else k: v for k, v in net.get("state_dict", net).items()}
        with open(data + ".part", "wb") as f:
            for at, name, how, shape in table["at"].values():
                f.seek(at)
                f.write(np.ascontiguousarray(_part(net[name].float().numpy(), how, shape), np.float32).tobytes())
            f.truncate(table["size"])
        os.replace(data + ".part", data)
        with open(note, "w") as f:
            f.write(plan)
    with open(os.path.join(HERE, "tapnextpp.onnx"), "rb") as a, open(graph, "wb") as b:
        b.write(a.read())
    return graph


class Net:
    """step(picture, points, state), as tapnext.py's network: returns the places, how sure, seen or not, and the new state."""
    def __init__(self, weights, card=True):
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        if card and "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("no DirectML here")
        how = ort.SessionOptions()
        how.enable_mem_pattern = not card
        self.ort, self.card = ort, card
        self.net = ort.InferenceSession(prepare(weights), how, providers=["DmlExecutionProvider"] if card else ["CPUExecutionProvider"])
        if card and self.net.get_providers()[0] != "DmlExecutionProvider":
            raise RuntimeError("the graphics card is not used")
        w = 1. / 10000. ** (np.arange(WIDTH // 4) / (WIDTH // 4 - 1))
        self.wave = np.arange(SIZE)[:, None] * w

    def _here(self, y, x):
        """What the network adds for a place in the picture: waves, blended between the four pixels around it."""
        def at(v):
            v = np.clip(v - .5, 0, SIZE - 1)
            a = np.minimum(np.floor(v).astype(int), SIZE - 2)
            s = (v - a)[:, None]
            return np.concatenate([np.sin(self.wave[a]) * (1 - s) + np.sin(self.wave[a + 1]) * s, np.cos(self.wave[a]) * (1 - s) + np.cos(self.wave[a + 1]) * s], 1)
        return np.concatenate([at(x), at(y)], 1).astype(np.float32)

    def step(self, picture, points, state=None):
        """picture: (3, 256, 256), -1..1. points: (n, 3), n up to 16: how many frames until it is given, y, x."""
        n = len(points)
        p = np.concatenate([points, np.tile([[1e4, 0, 0]], (POINTS - n, 1))]).astype(np.float32)
        feed = dict(picture=picture[None].astype(np.float32), here=self._here(p[:, 1], p[:, 2])[None], now=(p[None, :, :1] == 0).astype(np.float32),
                    later=(p[None, :, :1] > 0).astype(np.float32), first=np.full((1, 1, 1), state is None, np.float32))
        state = np.zeros((4 * DEPTH, TOKENS, WIDTH), np.float32) if state is None else state
        if self.card:  # what the network remembers stays on the card
            io = self.net.io_binding()
            for k, v in feed.items():
                io.bind_cpu_input(k, v)
            io.bind_cpu_input("state", state) if isinstance(state, np.ndarray) else io.bind_ortvalue_input("state", state)
            io.bind_output("logits", "cpu")
            io.bind_output("visible", "cpu")
            io.bind_output("state_", "dml")
            self.net.run_with_iobinding(io)
            logits, visible, state = io.get_outputs()
            logits, visible = logits.numpy(), visible.numpy()
        else:
            logits, visible, state = self.net.run(["logits", "visible", "state_"], dict(feed, state=state))
        logits, visible = logits.reshape(POINTS, 2, SIZE), visible.reshape(POINTS)
        z, i = logits[:n].astype(np.float64), np.arange(SIZE)
        soft = lambda v: np.exp(v - v.max(-1, keepdims=True)) / np.exp(v - v.max(-1, keepdims=True)).sum(-1, keepdims=True)
        q = soft(z * .5) * (np.abs(i - z.argmax(-1)[..., None]) <= 20)
        at = (q * i).sum(-1) / q.sum(-1) + .5
        sure = (soft(z) * (np.abs(i + .5 - at[..., None]) <= 8)).sum(-1).prod(-1)
        return at, sure, 1 / (1 + np.exp(-visible[:n])), state
