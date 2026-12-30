import argparse, json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from common import ROOT, ONLY, Native, Frames, seed, videos, loader, tensor, noise
from models import build, load_weights, VARIANTS


def evaluate(tasks, mode, folder):
    seed()
    tr = tasks == ["trace"]
    vs = videos("test")
    files = [(f"{p}/{j:04}.png", k) for p, k in vs for j in range(1, 49)]
    dataset = Native(files, "test") if tr else Frames(files, mode)
    models = {
        t: load_weights(build(t), folder / (t + ".pt"))
        .cuda()
        .to(memory_format=torch.channels_last)
        .eval()
        for t in tasks
    }
    scores = {t: [] for t in tasks}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i, (x, k) in enumerate(loader(dataset, 48)):
            assert (k == vs[i][1]).all()
            torch.manual_seed(7781 + i * 48)
            z = tensor(x)
            if not tr or mode != "no_noise":
                z = noise(z)
            for t, m in models.items():
                scores[t].append(
                    torch.cat(
                        [
                            m(b).float().softmax(1).cpu()
                            for b in z.split(24 if tr else 48)
                        ]
                    ).numpy()
                )
    for t in tasks:
        y = np.array([k for _, k in vs])
        p = np.stack(scores[t])
        assert np.isfinite(p).all() and p.shape == (len(y), 48, 4 if tr else 2)
        yield t, y, p


def metrics(task, y, p):
    tr = task == "trace"
    pred = np.eye(4)[p.argmax(2)].sum(1).argmax(1) if tr else p[:, :, 1].mean(1) > 0.5
    ok = pred == (y if tr else y > 0)
    recalls = {
        key: 100 * ok[y == i].mean()
        for i, key in enumerate(["real", *ONLY])
        if (y == i).any()
    }
    acc = 100 * ok.mean()
    if tr:
        return dict(acc=acc, **recalls)
    fake = 100 * ok[y > 0].mean()
    result = dict(acc=acc, bacc=(recalls["real"] + fake) / 2)
    if task == "ablation":
        return result
    return dict(
        **result, auc=roc_auc_score(y > 0, p[:, :, 1].mean(1)), **recalls, fake=fake
    )


def run(group, folder):
    tasks = {
        "detect": ["full"],
        "cross": list(ONLY),
        "ablation": [*VARIANTS, "full"],
        "trace": ["trace"],
    }[group]
    modes = {
        "detect": ["clean", "PN", "LIC", "VE"],
        "trace": ["no_noise", "noise_sigma8"],
    }.get(group, ["clean"])
    for mode in modes:
        for t, y, p in evaluate(tasks, mode, folder):
            valid = y != ONLY[t] if t in ONLY else np.ones(len(y), dtype=bool)
            scores = metrics(group, y[valid], p[valid])
            if t in ONLY:
                scores[t] = 100 * (p[~valid, :, 1].mean(1) > 0.5).mean()
                scores["unseen"] = scores.pop("fake")
            print(
                json.dumps(
                    dict(
                        group=group,
                        task=t,
                        mode=mode,
                        n=int(valid.sum()),
                        frames=p.shape[1],
                        **{k: round(float(v), 4) for k, v in scores.items()},
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    groups = ["detect", "cross", "ablation", "trace"]
    ap.add_argument("group", choices=groups + ["all"])
    ap.add_argument("--weights", type=Path, default=ROOT / "weights")
    args = ap.parse_args()
    for g in groups if args.group == "all" else [args.group]:
        run(g, args.weights)
