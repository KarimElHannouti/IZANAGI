"""The networks IZANAGI asks for help. They are not part of it: this downloads them, once, from their makers.
python models.py --folder F track       TAPNext++ (Google DeepMind), follows a point through a video. Apache 2.0.
python models.py --folder F depth       Depth Anything V2 Small, how far everything is. Which way an animal faces, where its tail goes, how high a spider's legs are. Apache 2.0.
python models.py --folder F animal      SuperAnimal-Quadruped (Mathis Lab, EPFL), finds the joints of an animal. For research, not for commercial use."""
import argparse, os, sys, time, urllib.request

MODELS = {
    "track": dict(file="tapnextpp.pt", least=300e6, title="TAPNext++ by Google DeepMind",
                  urls=["https://storage.googleapis.com/dm-tapnet/tapnextpp/tapnextpp_ckpt.pt"]),
    "depth": dict(file="depth_anything_v2_vits_dynamic.onnx", least=90e6, title="Depth Anything V2 Small",
                  urls=["https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vits_dynamic.onnx"]),
    "animal": dict(file="superanimal_quadruped_hrnet_w32.pt", least=50e6, title="SuperAnimal by the Mathis Lab",
                   urls=["https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped/resolve/main/superanimal_quadruped_hrnet_w32.pt",
                         "https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped/resolve/main/pose_model.pth"])}


def path(name, folder=None):
    """Where it is, or None."""
    folder = folder or os.environ.get("IZANAGI_MODELS", "")
    file = os.path.join(folder, MODELS[name]["file"])
    return file if folder and os.path.isfile(file) and os.path.getsize(file) > MODELS[name]["least"] else None


def slim(name, folder):
    """TAPNext++ comes with everything that was needed to train it: 2.5 GB. Only the network itself stays, a third of that."""
    file = os.path.join(folder, MODELS[name]["file"])
    if name != "track" or os.path.getsize(file) < 1.5e9:
        return
    print("Making it smaller", flush=True)
    try:
        import dlls, gc, torch
        data = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
        net = {k: v.clone() for k, v in data["state_dict"].items()}
        del data
        gc.collect()
        torch.save(dict(state_dict=net), file + ".part")
        os.replace(file + ".part", file)
    except Exception as error:  # it works as it is, too
        print("It stays as it is (%s)" % error, flush=True)
        if os.path.isfile(file + ".part"):
            os.remove(file + ".part")


def download(name, folder):
    m, last = MODELS[name], None
    file = os.path.join(folder, m["file"])
    os.makedirs(folder, exist_ok=True)
    for url in m["urls"]:
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "IZANAGI"}), timeout=60) as r, open(file + ".part", "wb") as f:
                size, got, told = int(r.headers.get("Content-Length") or 0), 0, time.time()
                print("Downloading %s, %.0f MB" % (m["title"], size / 1e6), flush=True)
                while True:
                    block = r.read(1 << 20)
                    if not block:
                        break
                    f.write(block)
                    got += len(block)
                    if time.time() - told > 1 and size:
                        told = time.time()
                        print("download %d%% of %s" % (100 * got / size, name), flush=True)
            if size and got < size or got < m["least"]:
                raise OSError("the download stopped half way")
            os.replace(file + ".part", file)
            slim(name, folder)
            print("%s is ready" % m["title"], flush=True)
            return file
        except OSError as error:
            last = error
            if os.path.isfile(file + ".part"):
                os.remove(file + ".part")
    raise OSError("could not download %s: %s" % (m["title"], last))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default=os.environ.get("IZANAGI_MODELS"), required=not os.environ.get("IZANAGI_MODELS"))
    ap.add_argument("name", nargs="+", choices=list(MODELS))
    ap.add_argument("--optional", action="store_true", help="a network that cannot be downloaded is no error: IZANAGI asks again when it needs it")
    args = ap.parse_args()
    for n in args.name:
        if path(n, args.folder):
            slim(n, args.folder)
        else:
            try:
                download(n, args.folder)
            except OSError as error:
                print("%s: %s" % ("Later" if args.optional else "ERROR", error), flush=True)
                if not args.optional:
                    sys.exit(1)
