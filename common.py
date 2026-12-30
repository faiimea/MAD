import csv, json, os, random
from pathlib import Path
import cv2, numpy as np, torch
from transforms import create_data_transforms

ROOT = Path(__file__).resolve().parent
R = Path(os.getenv("MAD_DATA", ROOT / "data" / "frames")).resolve()
rows = list(csv.DictReader((ROOT / "data/clips.csv").open()))
SIGMA = 8
TASKS = {"muse": "cost1", "mimic": "cost2", "animate": "cost3"}
ONLY = {"muse": 1, "mimic": 2, "animate": 3}


def videos(split):
    return [(r["path"], int(r["label"])) for r in rows if r["split"] == split]


def schedule(name):
    return json.loads((ROOT / "data" / (name + ".json")).read_text())


def seed():
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)


cv2.setNumThreads(0)
torch.set_num_threads(2)
tf = create_data_transforms({"datasets": {"image_size": 299}})


def loader(ds, b):
    return torch.utils.data.DataLoader(
        ds,
        batch_size=b,
        num_workers=5,
        pin_memory=True,
        generator=torch.Generator().manual_seed(416),
    )


def tensor(x):
    return x.cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 127.5 - 1


class Native:
    def __init__(self, items, mode, second=False):
        self.items = items
        self.mode = mode
        self.second = second

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, k = self.items[i]
        x = cv2.cvtColor(cv2.imread(str(R / path)), cv2.COLOR_BGR2RGB)
        assert x.shape == (384, 384, 3), path
        if self.mode == "train":
            g = random.Random(i + (11194 if self.second else 194))

            g.randrange(86)
            g.randrange(86)
            if g.random() < 0.5:
                x = cv2.flip(x, 1)
            if g.random() < 0.3:
                x = cv2.convertScaleAbs(
                    x, alpha=g.uniform(0.91, 1.08), beta=g.uniform(-6, 6)
                )
        return x.copy(), k


class Frames:
    def __init__(self, items, mode, off=0):
        self.items = items
        self.mode = mode
        self.off = off

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, k = self.items[i]
        mode = self.mode
        size = 299
        rng = random.Random(41580 + self.off + i)
        if mode == "train":
            mode = rng.choice(["clean"] * 4 + ["PN", "LIC", "VE", "joint"])
        if mode == "val":
            mode = "clean" if (i % 4) < 2 else ("joint" if i % 4 == 2 else "VE")
        random.seed(4300 + self.off + i)
        np.random.seed(4300 + self.off + i)
        x = cv2.cvtColor(cv2.imread(str(R / p)), cv2.COLOR_BGR2RGB)
        if self.mode == "train" and rng.random() < 0.5:
            x = cv2.flip(x, 1)
        if mode == "clean":
            x = cv2.resize(x, (size, size))
        else:
            ops = (
                tf[mode].transforms[:-2]
                if mode != "joint"
                else tf["PN"].transforms[:-3]
                + tf["LIC"].transforms[:-3]
                + [tf["PN"].transforms[-3]]
            )
            for op in ops:
                x = op(image=x)["image"]
        return x, k


def noise(x, g=None):
    return (x + torch.empty_like(x).normal_(generator=g) * (2 * SIGMA / 255)).clamp(
        -1, 1
    )


def augment_noise(x):
    sigma = torch.empty((len(x), 1, 1, 1), device=x.device).uniform_(0, 2 * SIGMA)
    return (x + torch.randn_like(x) * sigma * (2 / 255)).clamp(-1, 1)
