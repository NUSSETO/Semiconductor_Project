"""Train the third model (PyTorch): the second one, which also learns to name several patterns on one wafer.

Run from the project folder, after "python tools/train.py prepare", with MixedWM38 in data/Wafer_Map_Datasets.npz:

    python tools/train_several.py prepare    # once: shrink the wafers, find identical pictures
    python tools/train_several.py train      # about 25 minutes on an Apple M4
    python tools/train_several.py test       # the final numbers, on wafers no step above has used

The network gets eight more outputs, one yes or no for each pattern. The nine old ones stay as they are.
Two kinds of wafers with several patterns are added to those of WM-811K:
- MixedWM38 (Wang et al., IEEE Transactions on Semiconductor Manufacturing, 2020,
  doi 10.1109/TSM.2020.3020985; licence Creative Commons Attribution). Its Near-full, Random and
  normal wafers are left out: they are WM-811K wafers, some of them from the lots kept for the test.
- Two or three real WM-811K wafers of the same outline laid over each other.
"""
import json
import sys
import time
import zlib

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import train as single
from train import CHOOSE, CLASSES, FINAL, PREPARED, SIZE, TRAIN

SOURCE = "data/Wafer_Map_Datasets.npz"
PREPARED_38 = "data/mixed38_64"
MODEL = "model/wafer_defect_model_v3.pt"
RESULTS = "model/wafer_defect_model_v3.json"
PATTERNS = CLASSES[:8]
COLUMNS_38 = [0, 1, 2, 3, 4, 5, 7, 6]           # where each of PATTERNS stands in MixedWM38
MIXABLE = [0, 1, 2, 3, 4, 7]                    # Near-full and Random hide everything else
NEVER = [{0, 1}, {2, 3}]                        # Center with Donut, Edge-Loc with Edge-Ring
IDENTICAL = 9                                   # role of a wafer that is not used


def prepare():
    data = np.load(SOURCE, allow_pickle=False)
    wafers, labels = data["arr_0"], data["arr_1"].astype(np.uint8)[:, COLUMNS_38]
    valid = np.isin(wafers, (0, 1, 2)).reshape(len(wafers), -1).all(1)      # a few hold another value
    wafers = wafers.astype(np.uint8)
    _, firsts = np.unique(wafers.reshape(len(wafers), -1), axis=0, return_index=True)
    keep = np.intersect1d(firsts, np.flatnonzero(valid))
    part = np.random.default_rng(2026).choice(3, len(keep), p=(0.7, 0.1, 0.2))
    np.save(PREPARED_38 + "_maps.npy", np.stack([single.shrink(wafer) for wafer in wafers[keep]]))

    maps = np.load(PREPARED + "_maps.npy", mmap_mode="r")
    pictures, outlines = np.zeros(len(maps), np.int64), np.zeros(len(maps), np.int64)
    for i, wafer in enumerate(maps):
        pictures[i] = zlib.crc32(wafer.tobytes()) << 30 ^ zlib.adler32(wafer.tobytes())
        outlines[i] = zlib.crc32(np.packbits(wafer.astype(np.uint16).sum(0) > 127).tobytes())
    np.savez(PREPARED_38 + ".npz", labels=labels[keep], part=part, pictures=pictures, outlines=outlines)
    print(len(keep), "wafers of MixedWM38; by number of patterns:", np.bincount(labels[keep].sum(1).astype(int)))


class Data:
    def __init__(self):
        self.maps, self.labels, role = single.load()
        extra = np.load(PREPARED_38 + ".npz")
        # Some wafers of different lots are the very same picture: train on none that is tested.
        tested = np.isin(extra["pictures"], extra["pictures"][role != TRAIN])
        self.role = np.where(tested & (role == TRAIN), IDENTICAL, role)
        self.outlines = extra["outlines"]
        self.maps_38 = np.load(PREPARED_38 + "_maps.npy", mmap_mode="r")
        self.labels_38 = extra["labels"].astype(np.float32)
        near_full, random = PATTERNS.index("Near-full"), PATTERNS.index("Random")
        usable = self.labels_38.any(1) & (self.labels_38[:, [near_full, random]] == 0).all(1)
        self.part_38 = np.where(usable, extra["part"], IDENTICAL)


def yes_or_no(labels):
    """One row of eight for each wafer; a normal one has none of the patterns."""
    return np.eye(len(CLASSES), dtype=np.float32)[labels][:, :8]


def network(path=None):
    """The second model with eight more outputs, which start as "this pattern rather than normal"."""
    net = single.Net()
    old = torch.load(single.MODEL, weights_only=True)
    net.load_state_dict(old)
    net.out = nn.Linear(net.out.in_features, len(CLASSES) + len(PATTERNS))
    with torch.no_grad():
        for new, before in ((net.out.weight, old["out.weight"]), (net.out.bias, old["out.bias"])):
            new.copy_(torch.cat([before, before[:8] - before[8]]))
    if path:
        net.load_state_dict(torch.load(path, weights_only=True))
    return net


def lay_over(parts):
    """parts: wafers x layers x 2 x SIZE x SIZE. A die passes only if it passes in every layer."""
    on = parts.sum(2)                           # how much of the cell is wafer
    passing = torch.where(on > 0.02, parts[:, :, 0] / on.clamp(min=0.02), torch.ones_like(on)).prod(1)
    return torch.stack([on[:, 0] * passing, on[:, 0] * (1 - passing)], 1)


class Mixer:
    """Lays wafers over each other. Only those of the same outline, so that no pattern is cut off."""

    def __init__(self, data, role, seed):
        self.data, self.random, self.sources = data, np.random.default_rng(seed), {}
        self.groups = {}                        # outline -> pattern -> wafers
        for i in np.flatnonzero((data.role == role) & np.isin(data.labels, MIXABLE)):
            self.groups.setdefault(data.outlines[i], {}).setdefault(data.labels[i], []).append(i)

    def outlines_with(self, kinds):
        """The outlines on which all these patterns occur, and the chance to pick each."""
        if kinds not in self.sources:
            size = {o: min(len(group.get(kind, ())) for kind in kinds) for o, group in self.groups.items()}
            found = [o for o in size if size[o]]
            weight = np.sqrt([size[o] for o in found])
            self.sources[kinds] = found, weight / weight.sum() if found else None
        return self.sources[kinds]

    def pick(self, count):
        """Rows of three wafers (-1 stands for none), and which patterns they show."""
        rows, labels = np.full((count, 3), -1), np.zeros((count, 8), np.float32)
        for row, label in zip(rows, labels):
            found = []
            while not found:
                many = 3 if self.random.random() < 0.35 else 2
                kinds = tuple(sorted(self.random.choice(MIXABLE, many, replace=False).tolist()))
                if not any(pair <= set(kinds) for pair in NEVER):
                    found, chances = self.outlines_with(kinds)
            group = self.groups[found[self.random.choice(len(found), p=chances)]]
            for layer, kind in enumerate(kinds):
                row[layer] = group[kind][self.random.integers(len(group[kind]))]
            label[list(kinds)] = 1
        return rows, labels

    def maps(self, rows, device, varied=False):
        used = np.flatnonzero(rows.ravel() >= 0)
        layers = single.to_device(self.data.maps, rows.ravel()[used], device)
        if varied:                              # each layer is turned by itself
            layers, order = single.vary(layers)
            used = used[order.numpy()]
        parts = torch.zeros(rows.size, 2, SIZE, SIZE, device=device)
        parts[torch.from_numpy(used).to(device)] = layers
        return lay_over(parts.view(len(rows), 3, 2, SIZE, SIZE))


@torch.no_grad()
def answers(net, batches):
    net.eval()
    return torch.cat([net(x).cpu() for x in batches])


def several(labels, said):
    """How well all the patterns of a wafer are named, and only those."""
    truth = labels > 0.5
    f1 = 2 * (said & truth).sum(0) / np.maximum(1, said.sum(0) + truth.sum(0))
    return {"all_exactly_right": round(float((said == truth).all(1).mean()), 3),
            "macro_f1": round(float(f1[MIXABLE].mean()), 3), "tested": len(labels)}


def examine(net, data, role, device, batch=512):
    def parts(picks):
        return (picks[i:i + batch] for i in range(0, len(picks), batch))

    wafers = np.flatnonzero(data.role == role)
    given = answers(net, (single.to_device(data.maps, pick, device) for pick in parts(wafers)))
    labels, said = data.labels[wafers], given[:, 9:].numpy() > 0
    defects = labels < 8
    result = single.report(labels, given[:, :9].softmax(1).numpy())
    result["yes_or_no"] = {
        "one_defect_exactly_right": round(float((said == (yes_or_no(labels) > 0)).all(1)[defects].mean()), 4),
        "normals_without_any": round(float((~said.any(1))[~defects].mean()), 4)}

    wafers = np.flatnonzero(data.part_38 == role)
    given = answers(net, (single.to_device(data.maps_38, pick, device) for pick in parts(wafers)))
    result["mixed_wm38"] = several(data.labels_38[wafers], given[:, 9:].numpy() > 0)

    mixer = Mixer(data, role, seed=5 if role == CHOOSE else 9)
    rows, labels = mixer.pick(3000)
    given = answers(net, (mixer.maps(pick, device) for pick in parts(rows)))
    result["real_wafers_laid_over"] = several(labels, given[:, 9:].numpy() > 0)
    return result


def train(device, epochs=16, steps=300, single_ones=128, each_mixed=48, rate=1e-3):
    data = Data()
    net = network().to(device)
    average = torch.optim.swa_utils.AveragedModel(net, use_buffers=True, avg_fn=lambda old, new, seen: (
        old + (new - old) * max(0.003, 9 / (10 + float(seen)))).to(old.dtype))
    optimiser = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, rate, total_steps=epochs * steps, pct_start=0.15)
    inside, inside_38 = np.flatnonzero(data.role == TRAIN), np.flatnonzero(data.part_38 == TRAIN)
    chances = single.even_out(data.labels[inside])
    random, mixer = np.random.default_rng(1), Mixer(data, TRAIN, seed=2)
    for epoch in range(epochs):
        net.train()
        began = time.time()
        order = inside[torch.multinomial(chances, steps * single_ones, replacement=True).numpy()]
        for i in range(0, len(order), single_ones):
            pick = order[i:i + single_ones]
            one, places = single.vary(single.to_device(data.maps, pick, device))
            labels = data.labels[pick][places.numpy()]
            pick = random.choice(inside_38, each_mixed)
            theirs, places = single.vary(single.to_device(data.maps_38, pick, device))
            rows, ours = mixer.pick(each_mixed)

            given = net(torch.cat([one, theirs, mixer.maps(rows, device, varied=True)]))
            kinds = F.one_hot(torch.from_numpy(labels), len(CLASSES)).float() * 0.95 + 0.05 / len(CLASSES)
            patterns = np.concatenate([yes_or_no(labels), data.labels_38[pick][places.numpy()], ours])
            patterns = torch.from_numpy(patterns) * 0.98 + 0.01
            loss = (F.cross_entropy(given[:single_ones, :9], kinds.to(device))
                    + 2 * F.binary_cross_entropy_with_logits(given[:, 9:], patterns.to(device)))
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
            average.update_parameters(net)
        print(f"epoch {epoch + 1:2}  {time.time() - began:.0f} s", flush=True)
        if (epoch + 1) % 4 == 0:
            print(json.dumps(examine(average.module, data, CHOOSE, device)), flush=True)
    # The last epoch counts; none is picked by its score.
    torch.save({k: v.detach().cpu().clone() for k, v in average.module.state_dict().items()}, MODEL)


def test(device):
    result = {"classes": CLASSES, "patterns": PATTERNS,
              **examine(network(MODEL).to(device), Data(), FINAL, device)}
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
