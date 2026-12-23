"""Write web/weights.js, the trained network for playground.html.

Run from the project folder after training a new model:

    python tools/export_weights.py model/wafer_defect_model.keras   # needs only numpy
    python tools/export_weights.py model/wafer_defect_model_v2.pt   # needs PyTorch

The small reader below understands the HDF5 files Keras writes.
"""
import base64
import json
import struct
import sys
import zipfile

import numpy as np

TARGET = "web/weights.js"
LAYERS = ("conv2d", "conv2d_1", "conv2d_2", "conv2d_3", "dense", "dense_1")
DEFECTS = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
NUMBER_TYPES = {(1, 4): "<f4", (1, 8): "<f8", (0, 4): "<i4", (0, 8): "<i8"}


class Hdf5Reader:
    """Old-style groups and contiguous arrays only."""

    def __init__(self, data):
        self.data = data
        if data[:8] != b"\x89HDF\r\n\x1a\n" or data[8] != 0:
            raise ValueError("Not an HDF5 file this reader understands")
        self.root = self.unpack("<Q", 64)[0]

    def unpack(self, layout, at):
        return struct.unpack_from(layout, self.data, at)

    def messages(self, at):
        """{type: offset} of one object header, following its continuations."""
        _, _, count, _, size = self.unpack("<BBHII", at)
        found, blocks, seen = {}, [(at + 16, size)], 0
        while blocks and seen < count:
            here, length = blocks.pop(0)
            end = here + length
            while here < end and seen < count:
                kind, size, _ = self.unpack("<HHB", here)
                if kind == 0x10:
                    blocks.append(self.unpack("<QQ", here + 8))
                found[kind] = here + 8
                here += 8 + size
                seen += 1
        return found

    def children(self, at):
        messages = self.messages(at)
        if 0x11 in messages:
            tree, heap = self.unpack("<QQ", messages[0x11])
            yield from self.entries(tree, self.unpack("<Q", heap + 24)[0])

    def entries(self, node, names):
        level, count = self.data[node + 5], self.unpack("<H", node + 6)[0]
        for i in range(count):
            child = self.unpack("<Q", node + 32 + 16 * i)[0]
            if level:
                yield from self.entries(child, names)
                continue
            for j in range(self.unpack("<H", child + 6)[0]):
                name, header = self.unpack("<QQ", child + 8 + 40 * j)
                start = names + name
                yield self.data[start:self.data.index(b"\0", start)].decode(), header

    def array(self, path):
        at = self.root
        for part in path.split("/"):
            at = dict(self.children(at))[part]
        messages = self.messages(at)
        shape_at, type_at, place = messages[1], messages[3], messages[8]
        version, rank = self.data[shape_at], self.data[shape_at + 1]
        shape = self.unpack(f"<{rank}Q", shape_at + (8 if version == 1 else 4))
        kind = NUMBER_TYPES[self.data[type_at] & 15, self.unpack("<I", type_at + 4)[0]]
        if self.data[place] != 3 or self.data[place + 1] != 1:
            raise ValueError(f"{path} is not stored in one piece")
        offset = self.unpack("<Q", place + 2)[0]
        return np.frombuffer(self.data, kind, int(np.prod(shape)), offset).reshape(shape)


def from_keras(path):
    with zipfile.ZipFile(path) as archive:
        reader = Hdf5Reader(archive.read("model.weights.h5"))
    arrays = [reader.array(f"layers/{layer}/vars/{i}") for layer in LAYERS for i in (0, 1)]
    convs = [[a.shape[0], a.shape[2], a.shape[3], 1] for a in arrays if a.ndim == 4]
    return {"classes": DEFECTS, "convs": convs, "hidden": arrays[-4].shape[1]}, arrays


def from_torch(path):
    """Batch normalisation is a fixed scale and shift after training: fold it in."""
    import torch

    state = {k: v.double().numpy() for k, v in torch.load(path, weights_only=True).items()}
    places = sorted({int(k.split(".")[1]) for k in state if k.startswith("features.")})
    arrays, convs = [], []
    for at in places[::2]:
        kernel, norm = state[f"features.{at}.weight"], f"features.{at + 1}."
        scale = state[norm + "weight"] / np.sqrt(state[norm + "running_var"] + 1e-5)
        arrays += [(kernel * scale[:, None, None, None]).transpose(2, 3, 1, 0),
                   state[norm + "bias"] - state[norm + "running_mean"] * scale]
        convs.append([kernel.shape[2], kernel.shape[1], kernel.shape[0], 0])
        # Conv, norm and ReLU take three places; a pooling makes it four.
        if at + 3 not in places:
            convs[-1][3] = 1
    classes = DEFECTS + ["none"] * (state["out.bias"].size - len(DEFECTS))
    return {"classes": classes, "convs": convs, "hidden": 0}, arrays + [state["out.weight"].T, state["out.bias"]]


def main():
    path = sys.argv[1]
    model, arrays = (from_torch if path.endswith(".pt") else from_keras)(path)
    values = np.concatenate([array.astype("<f2").ravel() for array in arrays])
    model["weights"] = base64.b64encode(values.tobytes()).decode()
    with open(TARGET, "w") as handle:
        handle.write(f"// Generated by tools/export_weights.py from {path} "
                     "(16-bit numbers, base64). Do not edit.\n"
                     f"window.WAFER_MODEL = {json.dumps(model)};\n")
    print(f"{TARGET}: {values.size:,} weights, {model['convs']}")


if __name__ == "__main__":
    main()
