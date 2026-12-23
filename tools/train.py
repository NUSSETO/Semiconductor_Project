"""Train the second model (PyTorch): eight defect patterns plus normal wafers.

Run from the project folder with data/LSWMD.pkl in place:

    python tools/train.py            # prepare the data once, train, test
    python tools/train.py --test     # only repeat the test of the saved model

Differences from main.ipynb:
- Wafers of one lot look alike, so the validation part holds whole lots that the
  training part never sees. Splitting at random gave 95% there and 78% on the test.
- "none" (a normal wafer) is a class of its own.
- Every wafer is turned, mirrored and given noise while training.
- The network ends in an average over the map instead of a large dense layer.
The dataset's own Test part is used once, for the final numbers.
"""
import argparse
import json
import pickle
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn

SOURCE = "data/LSWMD.pkl"
PREPARED = "data/prepared_96.npz"
MODEL = "model/wafer_defect_model_v2.pt"
RESULTS = "model/wafer_defect_model_v2.json"
CLASSES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch", "none"]
SIZE = 96
TEST_NORMALS = 20000        # of 110,701: enough for a stable number
WIDTHS = (24, 48, 96, 128)  # two convolutions of each, halving the map after each pair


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


def resize(wafer):
    """The same rounding as cv2.INTER_NEAREST and web/model.js."""
    rows = np.arange(SIZE) * wafer.shape[0] // SIZE
    cols = np.arange(SIZE) * wafer.shape[1] // SIZE
    return wafer[np.ix_(rows, cols)].astype(np.uint8)


def load_table():
    """Every labelled wafer: its map, lot, kind and part (Training or Test)."""
    with open(SOURCE, "rb") as handle:
        table = OnlyData(handle, encoding="latin1").load()
    table = pd.DataFrame({"map": table["waferMap"], "lot": table["lotName"],
                          "kind": table["failureType"].map(first),
                          "part": table["trianTestLabel"].map(first)})
    return table[table["kind"].isin(CLASSES) & table["part"].isin(["Training", "Test"])]


def prepare():
    table = load_table()
    normal_tests = table.index[(table["kind"] == "none") & (table["part"] == "Test")]
    extra = max(0, len(normal_tests) - TEST_NORMALS)
    table = table.drop(np.random.default_rng(2026).choice(normal_tests, extra, replace=False))
    np.savez(PREPARED, maps=np.stack([resize(m) for m in table["map"]]),
             labels=table["kind"].map(CLASSES.index).to_numpy(np.int64),
             lots=table["lot"].astype("category").cat.codes.to_numpy(np.int64),
             test=(table["part"] == "Test").to_numpy())


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        layers, inputs = [], 3
        for width in WIDTHS:
            for _ in range(2):
                layers += [nn.Conv2d(inputs, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU()]
                inputs = width
            layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(inputs, len(CLASSES))

    def forward(self, x):
        return self.out(self.drop(self.features(x).mean((2, 3))))


def one_hot(maps, device):
    return F.one_hot(maps.to(device).long(), 3).permute(0, 3, 1, 2).float().contiguous()


def vary(maps):
    """Turn and mirror by random amounts, scale a little, and add noise dies."""
    count = len(maps)
    angle = torch.rand(count) * 2 * np.pi
    zoom = 1 + (torch.rand(count) - 0.5) * 0.16
    flip = torch.where(torch.rand(count) < 0.5, -1.0, 1.0)
    turn = torch.zeros(count, 2, 3)
    turn[:, 0, 0], turn[:, 0, 1] = angle.cos() * zoom * flip, -angle.sin() * zoom
    turn[:, 1, 0], turn[:, 1, 1] = angle.sin() * zoom * flip, angle.cos() * zoom
    grid = F.affine_grid(turn, (count, 1, SIZE, SIZE), align_corners=False).to(maps.device)
    turned = F.grid_sample(maps[:, None].float(), grid, mode="nearest", align_corners=False)[:, 0]
    # A real wafer is never turned by 13 degrees inside its grid, so leave half as they are.
    keep = (torch.rand(count) < 0.5).to(maps.device)[:, None, None]
    quarter = torch.stack([torch.rot90(m, int(k)) for m, k in zip(maps, torch.randint(4, (count,)))])
    maps = torch.where(keep, quarter.float(), turned)
    rate = (torch.rand(count) ** 2 * 0.05).to(maps.device)[:, None, None]
    chance = torch.rand(maps.shape, device=maps.device)
    return torch.where((chance < rate) & (maps > 0), 3 - maps, maps)


@torch.no_grad()
def predict(net, maps, device, batch=512):
    net.eval()
    return torch.cat([net(one_hot(maps[i:i + batch], device)).softmax(1).cpu()
                      for i in range(0, len(maps), batch)]).numpy()


def train(maps, labels, lots, device, epochs, batch):
    inside, outside = next(GroupShuffleSplit(1, test_size=0.15, random_state=2026).split(maps, labels, lots))
    print(f"{len(inside):,} wafers to train on, {len(outside):,} from other lots to validate")
    counts = np.bincount(labels[inside], minlength=len(CLASSES))
    weights = torch.tensor(np.sqrt(counts.max() / np.maximum(counts, 1)), dtype=torch.float32)
    chances = weights[labels[inside]].double()
    net = Net().to(device)
    # A running average of the weights; it starts short, so the first epochs count too.
    average = torch.optim.swa_utils.AveragedModel(net, use_buffers=True, avg_fn=lambda old, new, seen: (
        old + (new - old) * max(0.002, 9 / (10 + float(seen)))).to(old.dtype))
    optimiser = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.02)
    steps = len(inside) // batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 3e-3, total_steps=epochs * steps)
    best, kept = -1, None
    for epoch in range(epochs):
        net.train()
        began, total = time.time(), 0.0
        order = inside[torch.multinomial(chances, steps * batch, replacement=True).numpy()]
        for i in range(0, len(order), batch):
            pick = order[i:i + batch]
            inputs = one_hot(vary(torch.from_numpy(maps[pick]).to(device)), device)
            loss = F.cross_entropy(net(inputs), torch.from_numpy(labels[pick]).to(device), label_smoothing=0.05)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
            average.update_parameters(net)
            total += loss.item()
        answers = predict(average.module, torch.from_numpy(maps[outside]), device).argmax(1)
        score = f1_score(labels[outside], answers, average="macro")
        if score > best:
            best = score
            kept = {k: v.detach().cpu().clone() for k, v in average.module.state_dict().items()}
        print(f"epoch {epoch + 1:2}  loss {total / steps:.3f}  other lots: accuracy "
              f"{(answers == labels[outside]).mean():.4f}  macro F1 {score:.4f}  {time.time() - began:.0f} s", flush=True)
    return kept


def test(maps, labels, device):
    net = Net().to(device)
    net.load_state_dict(torch.load(MODEL, weights_only=True))
    chances = predict(net, torch.from_numpy(maps), device)
    answers = chances.argmax(1)
    print(classification_report(labels, answers, labels=range(len(CLASSES)), target_names=CLASSES, digits=3, zero_division=0))
    print(confusion_matrix(labels, answers, labels=range(len(CLASSES))))
    # The first model only knew the eight defects, so compare on those alone.
    defects = labels < 8
    eight = chances[defects, :8].argmax(1)
    result = {
        "classes": CLASSES,
        "defects_only_accuracy": round(float((eight == labels[defects]).mean()), 4),
        "defects_only_macro_f1": round(float(f1_score(labels[defects], eight, average="macro")), 4),
        "all_accuracy": round(float((answers == labels).mean()), 4),
        "all_macro_f1": round(float(f1_score(labels, answers, average="macro")), 4),
        "defects_found": round(float((answers[defects] < 8).mean()), 4),
        "normals_kept": round(float((answers[~defects] == 8).mean()), 4),
        "tested": {"defects": int(defects.sum()), "normal": int((~defects).sum())},
    }
    print(json.dumps(result, indent=1))
    with open(RESULTS, "w") as handle:
        json.dump(result, handle, indent=1)


def main():
    options = argparse.ArgumentParser()
    options.add_argument("--test", action="store_true")
    options.add_argument("--epochs", type=int, default=30)
    options.add_argument("--batch", type=int, default=128)
    options = options.parse_args()
    torch.manual_seed(2026)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        data = np.load(PREPARED)
    except FileNotFoundError:
        prepare()
        data = np.load(PREPARED)
    maps, labels, lots, is_test = (data[k] for k in ("maps", "labels", "lots", "test"))
    if not options.test:
        torch.save(train(maps[~is_test], labels[~is_test], lots[~is_test], device, options.epochs, options.batch), MODEL)
    test(maps[is_test], labels[is_test], device)


if __name__ == "__main__":
    main()
