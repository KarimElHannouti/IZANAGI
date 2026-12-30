"""How far away everything is in a single picture: Depth Anything V2 Small (Apache 2.0), through onnxruntime. About a second
a frame without a graphics card. Its depth has no unit: tools/manylegs.py reads it against the empty ground."""
import os
import cv2
import pictures  # noqa: F401, E402  (folders with accents)
import numpy as np
import models


def disparity(files, log=print):
    """(T, h, w) near is large, far is small. files: the frames."""
    import onnxruntime as ort
    file = models.path("depth") or models.path("depth", os.path.expanduser("~")) or models.download("depth", os.environ.get("IZANAGI_MODELS") or os.path.expanduser("~"))
    net, out = None, []
    for providers in (ort.get_available_providers(), ["CPUExecutionProvider"]):
        try:
            how = ort.SessionOptions()
            how.add_session_config_entry("session.intra_op.allow_spinning", "0")  # threads that wait must not keep the processor busy
            net = ort.InferenceSession(file, how, providers=providers)
            out = []
            for i, name in enumerate(files):
                im = cv2.imread(name)
                h, w = im.shape[:2]
                k = 770 / max(h, w)
                h, w = max(14, round(h * k / 14) * 14), max(14, round(w * k / 14) * 14)
                x = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)[..., ::-1] / 255.
                x = ((x - [.485, .456, .406]) / [.229, .224, .225]).transpose(2, 0, 1)[None].astype(np.float32)
                out.append(np.squeeze(net.run(None, {net.get_inputs()[0].name: x})[0]).astype(np.float32))
                if not np.isfinite(out[-1]).all():
                    raise RuntimeError("no depth")
                if i % 24 == 23:
                    log("reading the depth %d/%d" % (i + 1, len(files)))
            return np.stack(out)
        except Exception as error:  # some graphics cards give up on it: the processor never does
            if providers == ["CPUExecutionProvider"]:
                raise
            log("Depth on the processor instead (%s)" % str(error).split("\n")[0][:80])
