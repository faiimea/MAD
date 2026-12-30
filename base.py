import random, torch, numpy as np
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from common import (
    noise,
    augment_noise,
    ROOT,
    Frames,
    Native,
    seed,
    schedule,
    loader,
    tensor,
    videos,
)
from models import MoDA, Ablation, VARIANTS

INIT = ROOT / "weights/init"


def state(path):
    return torch.load(path, map_location="cpu", weights_only=True)["state_dict"]


def initialize(task, stage, parent):
    m = MoDA(classes=4 if task == "trace" else 2, wide=False)
    if task == "trace":
        h = state(parent)
        if stage == "trace_color":
            missing, extra = m.load_state_dict(
                {k: v for k, v in h.items() if not k.startswith("head.")}, strict=False
            )
            assert not extra and all(k.startswith("head.") for k in missing)
        else:
            m.load_state_dict(h)
        return m
    with torch.no_grad():
        box = torch.full((5, 5), -1 / 24.0)
        box[2, 2] = 1.0
        m.hp.mix.weight.zero_()
        for j in range(3):
            m.hp.w[3 * j, 0].copy_(box)
            m.hp.w[3 * j + 1, 0].copy_(m.hp.w[3 * j + 2, 0].clone().T)
            m.hp.mix.weight[j, 3 * j : 3 * j + 3, 0, 0] = torch.tensor(
                [1.0, -0.25, -0.25]
            )
    for key in ("rgb", "srm"):
        h = state(INIT / (key + ".pt"))
        prefix = "xception_" + key + "."
        getattr(m, "xception_" + key).load_state_dict(
            {k[len(prefix) :]: v for k, v in h.items() if k.startswith(prefix)}
        )
    return Ablation(task, m) if task in VARIANTS else m


def optimizer(m, steps, stage):
    groups = [
        [p for k, p in m.named_parameters() if k.startswith("xception") == b]
        for b in [False, True]
    ]
    opt = torch.optim.AdamW([dict(params=g) for g in groups], weight_decay=0.015)
    rates = {
        "trace_color": [0.00023, 0.00005],
        "trace_cost": [0.00012, 0.000008],
        "detect": [0.00028, 0.000018],
    }[stage]
    return opt, torch.optim.lr_scheduler.OneCycleLR(
        opt, rates, steps, pct_start=0.12, final_div_factor=5
    )


def validation(m, vd, y, tr):
    g = torch.Generator(device="cuda").manual_seed(7781) if tr else None
    m.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        q = np.concatenate(
            [
                m(noise(tensor(part), g) if tr else tensor(part))
                .float()
                .softmax(1)
                .cpu()
                .numpy()
                for x, _ in vd
                for part in x.split(12 if tr else 48)
            ]
        ).reshape(len(y), 8 if tr else 4, -1)
    if tr:
        z = np.eye(4)[q.argmax(-1)].sum(1).argmax(1)
        r = [(z[y == k] == k).mean() for k in range(4)]
        return (
            0.5 * min(r[1], r[3])
            + 0.5 * np.mean(r)
            + 0.15 * np.log(q.mean(1)[np.arange(len(y)), y].clip(1e-7)).mean()
        )
    score = 0.0
    for p in [q[:, :2, 1].mean(1), q[:, 2:, 1].mean(1)]:
        score += 0.2 * (
            (p[y == 0] <= 0.5).mean() + (p[y > 0] > 0.5).mean()
        ) + 0.1 * roc_auc_score(y > 0, p)
    return score


def fit(task, stage, parent, out):
    seed()
    tr = task == "trace"
    second = stage == "trace_cost"
    m = initialize(task, stage, parent).cuda().to(memory_format=torch.channels_last)
    torch.manual_seed(625)
    data = schedule(stage)
    bs = 12 if tr else 24
    steps = len(data) // bs
    interval = 204 if tr else 102
    val = videos("val")
    frames = [4, 10, 16, 22, 28, 34, 40, 46] if tr else [7, 19, 31, 43]
    items = [(p + f"/{j:04}.png", k) for p, k in val for j in frames]
    vd = list(loader(Native(items, "val") if tr else Frames(items, "val", 400000), 48))
    y = np.array([k for p, k in val])
    opt, sch = optimizer(m, steps, stage)
    ds = Native(data, "train", second) if tr else Frames(data, "train", 618000)
    best = -float("inf")
    dest = out / ((task if stage == "detect" else stage) + "_stage.pt")
    for i, (x, k) in enumerate(loader(ds, bs), 1):
        m.train()
        if second:
            for layer in m.modules():
                if isinstance(layer, torch.nn.BatchNorm2d):
                    layer.eval()
        x = tensor(x)
        k = k.cuda()
        if tr and random.random() < (0.45 if second else 0.25):
            u = F.avg_pool2d(x, 17, 1, 8, count_include_pad=False)
            x = (x + random.uniform(0.1, 0.5) * (u[torch.randperm(len(x))] - u)).clamp(
                -1, 1
            )
        if random.random() < 0.25:
            h = random.randrange(304 if tr else 219)
            w = random.randrange(219)
            x[:, :, h : h + 80, w : w + 80] = x.mean((2, 3), keepdim=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = m(augment_noise(x) if tr else x).float()
            if tr:
                loss = F.cross_entropy(
                    z, k, weight=z.new_tensor([1.0, 8.0, 1.0, 1.0]) if second else None
                )
            else:
                loss = F.binary_cross_entropy_with_logits(
                    z[:, 1] - z[:, 0],
                    (k > 0).float(),
                    weight=torch.where(k == 0, 3.0, 1.0),
                )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i % interval:
            continue
        score = float(validation(m, vd, y, tr))
        print(stage, i, "loss", loss.item(), "validation", score, flush=True)
        if not np.isfinite(score):
            raise ValueError("invalid validation")
        if score > best:
            best = score
            torch.save(dict(state_dict=m.state_dict(), step=i, score=score), dest)

    return dest


def pretrain(task, out, target=None):
    if task == "trace":
        h = fit(task, "trace_color", out / "full_stage.pt", out)
        h = fit(task, "trace_cost", h, out)
    else:
        h = fit(task, "detect", None, out)
    net = initialize(task, "trace_cost" if task == "trace" else "detect", h)
    net.load_state_dict(state(h))
    if task in ("full", "trace", "cdfa_krfm"):
        MoDA.expand_inputs(net)
    target = target or out / (task + ".pt")
    torch.save(dict(state_dict=net.state_dict()), target)
    return target
