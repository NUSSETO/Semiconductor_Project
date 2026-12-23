"""Train the second model (PyTorch): eight defect patterns plus normal wafers.

Run from the project folder with data/LSWMD.pkl in place:

    python tools/train.py prepare    # once: read the dataset, shrink every wafer to 64 x 64
    python tools/train.py train      # about 25 minutes on an Apple M4
    python tools/train.py test       # the final numbers, on lots no step above has used

Differences from main.ipynb:
- Wafers of one lot look alike, so lots are never shared between training, choosing and testing.
- The dataset's Training and Test parts hold very different mixes of wafers. 40% of the lots of
  the Test part are kept for the final numbers and 15% for choosing; the rest is trained on.
- "none" (a normal wafer) is a class of its own.
- A wafer is shrunk by averaging, so that a thin scratch on a large wafer does not vanish.
"""
import json
import pickle
import sys
import time
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn

SOURCE = "data/LSWMD.pkl"
PREPARED = "data/prepared_64"
MODEL = "model/wafer_defect_model_v2.pt"
RESULTS = "model/wafer_defect_model_v2.json"
CLASSES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch", "none"]
SIZE = 64
TRAIN, CHOOSE, FINAL = 0, 1, 2
WIDTHS = (32, 64, 96, 160)  # two convolutions of each, halving the map between the pairs


class OnlyData(pickle.Unpickler):
    """The dataset is a pickle, which can run code. Allow only the names a table needs."""

    MOVED = {"pandas.indexes.base": "pandas.core.indexes.base",
             "pandas.indexes.range": "pandas.core.indexes.range",
             "pandas.core.index": "pandas.core.indexes.base",
             "copy_reg": "copyreg", "__builtin__": "builtins"}
    ALLOWED = {
        "builtins": {"slice", "object", "bytes", "str", "set", "list", "tuple", "dict"},
        "copyreg": {"_reconstructor"},
        "_codecs": {"encode"},
        "numpy": {"ndarray", "dtype"},
        "numpy.core.multiarray": {"_reconstruct", "scalar"},
        "numpy._core.multiarray": {"_reconstruct", "scalar"},
        "numpy.core.numeric": {"_frombuffer"},
        "numpy._core.numeric": {"_frombuffer"},
        "pandas.core.frame": {"DataFrame"},
        "pandas.core.internals": {"BlockManager"},
        "pandas.core.internals.managers": {"BlockManager"},
        "pandas._libs.internals": {"_unpickle_block"},
        "pandas.core.indexes.base": {"Index", "_new_Index"},
        "pandas.core.indexes.range": {"RangeIndex"},
    }

    def find_class(self, module, name):
        module = self.MOVED.get(module, module)
        if name not in self.ALLOWED.get(module, ()):
            raise pickle.UnpicklingError(f"Not plain data: {module}.{name}")
        return super().find_class(module, name)


def first(value):
    """The labels are stored as [['Center']], or as an empty list without one."""
    flat = np.asarray(value).ravel()
    return str(flat[0]) if flat.size else ""


@lru_cache(None)
def shares(count):
    """How much of each of the count rows falls into each of the SIZE new ones."""
    edges = np.linspace(0, count, SIZE + 1)
    ends = np.minimum(edges[1:, None], np.arange(count) + 1)
    starts = np.maximum(edges[:-1, None], np.arange(count))
    return (np.maximum(0, ends - starts) * SIZE / count).astype(np.float32)


def shrink(wafer):
    """Two maps of 0 to 255: the share of passing and of failing dies in each cell."""
    rows, cols = shares(wafer.shape[0]), shares(wafer.shape[1]).T
    return np.stack([np.rint(rows @ (wafer == die).astype(np.float32) @ cols * 255) for die in (1, 2)]).astype(np.uint8)


def load_table():
    """The labelled wafers, each with its role: training, choosing, or the final test."""
    with open(SOURCE, "rb") as handle:
        table = OnlyData(handle, encoding="latin1").load()
    table = pd.DataFrame({"map": table["waferMap"], "lot": table["lotName"],
                          "kind": table["failureType"].map(first),
                          "part": table["trianTestLabel"].map(first)})
    table = table[table["kind"].isin(CLASSES) & table["part"].isin(["Training", "Test"])].copy()

    lots = np.sort(table.loc[table["part"] == "Test", "lot"].unique())
    np.random.default_rng(2026).shuffle(lots)
    final, choose = np.split(lots, [int(len(lots) * 0.40), int(len(lots) * 0.55)])[:2]
    table["role"] = np.select([table["lot"].isin(final), table["lot"].isin(choose)], [FINAL, CHOOSE], TRAIN)
    return table


def prepare():
    table = load_table()
    np.save(PREPARED + "_maps.npy", np.stack([shrink(wafer) for wafer in table["map"]]))
    np.savez(PREPARED + ".npz", labels=table["kind"].map(CLASSES.index).to_numpy(np.int64), role=table["role"].to_numpy())
    print(pd.crosstab(table["kind"], table["role"]))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        layers, inputs = [], 2
        for width in WIDTHS:
            for _ in range(2):
                layers += [nn.Conv2d(inputs, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU()]
                inputs = width
            layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers[:-1])     # the average follows the last pair
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(inputs, len(CLASSES))

    def forward(self, x):
        return self.out(self.drop(self.features(x).mean((2, 3))))


def views(x):
    """The eight ways to turn and mirror a square."""
    return [torch.rot90(side, k, (2, 3)) for side in (x, x.flip(3)) for k in range(4)]


def vary(x):
    """Turn and mirror by random amounts, scale and move a little, and add noise dies."""
    count, device = len(x), x.device
    x = torch.cat([view[i::8] for i, view in enumerate(views(x))])
    order = torch.cat([torch.arange(count)[i::8] for i in range(8)])
    angle = torch.rand(count) * 2 * np.pi
    zoom = 1 + (torch.rand(count) - 0.5) * 0.2
    turn = torch.zeros(count, 2, 3)
    turn[:, 0, 0], turn[:, 0, 1] = angle.cos() * zoom, -angle.sin() * zoom
    turn[:, 1, 0], turn[:, 1, 1] = angle.sin() * zoom, angle.cos() * zoom
    turn[:, :, 2] = (torch.rand(count, 2) - 0.5) * 0.06
    grid = F.affine_grid(turn, x.shape, align_corners=False).to(device)
    turned = F.grid_sample(x, grid, mode="bilinear", align_corners=False)
    # A real wafer is never turned by 13 degrees inside its grid, so leave half as they are.
    x = torch.where((torch.rand(count) < 0.5).to(device)[:, None, None, None], x, turned)
    rate = (torch.rand(count) ** 2 * 0.05).to(device)[:, None, None]
    swap = (torch.rand((count, SIZE, SIZE), device=device) < rate)[:, None]
    return torch.where(swap, x.flip(1), x), order


def to_device(maps, pick, device):
    return torch.from_numpy(np.ascontiguousarray(maps[pick])).to(device).float() / 255


@torch.no_grad()
def predict(net, maps, picks, device, batch=512):
    net.eval()
    chances = []
    for i in range(0, len(picks), batch):
        x = to_device(maps, picks[i:i + batch], device)
        chances.append(net(x).softmax(1).cpu())
    return torch.cat(chances).numpy()


def even_out(labels):
    """Chances to pick each wafer: rare kinds more often, by the square root of how rare."""
    counts = np.bincount(labels, minlength=len(CLASSES))
    return torch.from_numpy(1 / np.sqrt(np.maximum(counts, 1))[labels])


def train(device, epochs=14, steps=400, batch=128):
    maps, labels, role = load()
    inside, choose = np.flatnonzero(role == TRAIN), np.flatnonzero(role == CHOOSE)
    chances = even_out(labels[inside])
    net = Net().to(device)
    average = torch.optim.swa_utils.AveragedModel(net, use_buffers=True, avg_fn=lambda old, new, seen: (
        old + (new - old) * max(0.002, 9 / (10 + float(seen)))).to(old.dtype))
    optimiser = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 3e-3, total_steps=epochs * steps)
    best = -1
    for epoch in range(epochs):
        net.train()
        began, total = time.time(), 0.0
        order = inside[torch.multinomial(chances, steps * batch, replacement=True).numpy()]
        for i in range(0, len(order), batch):
            pick = np.sort(order[i:i + batch])
            x, target = to_device(maps, pick, device), F.one_hot(torch.from_numpy(labels[pick]), len(CLASSES)).float()
            target = target * 0.95 + 0.05 / len(CLASSES)
            x, places = vary(x)
            loss = F.cross_entropy(net(x), target[places].to(device))
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
            average.update_parameters(net)
            if i % (batch * 25) == 0:
                total += loss.item() * 25
        answers = predict(average.module, maps, choose, device)
        score = report(labels[choose], answers)
        if score["all_macro_f1"] + score["defects_only_macro_f1"] > best:
            best = score["all_macro_f1"] + score["defects_only_macro_f1"]
            torch.save({k: v.detach().cpu().clone() for k, v in average.module.state_dict().items()}, MODEL)
        print(f"epoch {epoch + 1:2}  loss {total / steps:.3f}  {time.time() - began:.0f} s ", *(
            f"{k} {score[k]:.3f}" for k in list(score)[:6]), flush=True)


def load():
    data = np.load(PREPARED + ".npz")
    return np.load(PREPARED + "_maps.npy", mmap_mode="r"), data["labels"], data["role"]


def report(labels, chances):
    answers, defects = chances.argmax(1), labels < 8
    # The first model only knew the eight defects, so compare on those alone, too.
    eight = chances[defects, :8].argmax(1)
    return {
        "defects_only_accuracy": round(float((eight == labels[defects]).mean()), 4),
        "defects_only_macro_f1": round(float(f1_score(labels[defects], eight, average="macro")), 4),
        "all_accuracy": round(float((answers == labels).mean()), 4),
        "all_macro_f1": round(float(f1_score(labels, answers, average="macro")), 4),
        "defects_found": round(float((answers[defects] < 8).mean()), 4),
        "normals_kept": round(float((answers[~defects] == 8).mean()), 4),
        "tested": {"defects": int(defects.sum()), "normal": int((~defects).sum())},
    }


def test(device):
    maps, labels, role = load()
    final = np.flatnonzero(role == FINAL)
    net = Net().to(device)
    net.load_state_dict(torch.load(MODEL, weights_only=True))
    chances = predict(net, maps, final, device)
    print(classification_report(labels[final], chances.argmax(1), target_names=CLASSES, digits=3))
    print(confusion_matrix(labels[final], chances.argmax(1)))
    result = {"classes": CLASSES, **report(labels[final], chances)}
    print(json.dumps(result, indent=1))
    with open(RESULTS, "w") as handle:
        json.dump(result, handle, indent=1)


def main():
    torch.manual_seed(2026)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    step = sys.argv[1]
    if step == "prepare":
        prepare()
    elif step == "train":
        train(device)
    elif step == "test":
        test(device)


if __name__ == "__main__":
    main()
