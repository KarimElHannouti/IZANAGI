"""Project files shared by the solver and Maya: JSON plus raw little-endian arrays.
Standard library only, so that Maya needs no extra package to read them."""
import array
import json
import os
import sys

_CODES = {"f": "f", "d": "d", "i": "i"}


class Writer:
    def __init__(self, folder, name):
        self.folder, self.name, self.data, self.arrays, self.chunks, self.offset = folder, name, {}, {}, [], 0

    def add(self, key, values, code):
        """values: a numpy array, or a list from Maya."""
        if isinstance(values, list):
            raw, count = array.array(_CODES[code], values), len(values)
            if sys.byteorder == "big":
                raw.byteswap()
            raw = raw.tobytes()
        else:
            raw, count = values.astype({"f": "<f4", "d": "<f8", "i": "<i4"}[code]).tobytes(), int(values.size)
        self.arrays[key] = dict(offset=self.offset, count=count, code=code)
        self.chunks.append(raw)
        self.offset += len(raw)

    def save(self):
        os.makedirs(self.folder, exist_ok=True)
        with open(os.path.join(self.folder, self.name + ".bin"), "wb") as f:
            f.write(b"".join(self.chunks))
        with open(os.path.join(self.folder, self.name + ".json"), "w", encoding="utf-8") as f:
            json.dump(dict(self.data, arrays=self.arrays), f, indent=1)


class Reader:
    def __init__(self, folder, name):
        self.folder = folder
        with open(os.path.join(folder, name + ".json"), encoding="utf-8") as f:
            self.data = json.load(f)
        self.path = os.path.join(folder, name + ".bin")

    def __getitem__(self, key):
        return self.data[key]

    def get(self, key, default=None):
        return self.data.get(key, default)

    def array(self, key):
        info = self.data["arrays"][key]
        out = array.array(_CODES[info["code"]])
        with open(self.path, "rb") as f:
            f.seek(info["offset"])
            out.frombytes(f.read(info["count"] * out.itemsize))
        if sys.byteorder == "big":
            out.byteswap()
        return out
