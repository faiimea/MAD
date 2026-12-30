import argparse, random

import torch
from torch.nn import functional as F

from pathlib import Path
from common import (
    ROOT,
    ONLY,
    TASKS,
    Frames,
    seed,
    schedule,
    loader,
    tensor,
    augment_noise,
)
from models import MoDA, build, load_weights, VARIANTS

INIT = ROOT / "weights/init"


def state(path):
    return torch.load(path, map_location="cpu", weights_only=True)["state_dict"]


def initialize(task):
    m = MoDA(wide=False)
    h = state(INIT / f"equal{ONLY[task]}.pt")
    for branch in ("xception_rgb", "xception_srm"):
        getattr(m, branch).load_state_dict(
            {
                k[len(branch) + 1 :]: v
                for k, v in h.items()
                if k.startswith(branch + ".")
            }
        )
    with torch.no_grad():
        m.alpha.fill_(1.0)
        m.mid.bias.fill_(0.4)
        m.mid.weight.mul_(0.3)
        m.last.weight[:, :2048].mul_(0.12)
    return MoDA.convert(m, shared=True)


def optimizer(m, steps):
    def group(k):
        return (
            0
            if k.startswith(("mid", "last", "head"))
            else 1 if k.startswith(("alpha", "hp", "focus")) else 2
        )

    opt = torch.optim.AdamW(
        [
            dict(params=[p for k, p in m.named_parameters() if group(k) == i], lr=lr)
            for i, lr in enumerate([0.00018, 0.000012, 0.000004])
        ],
        weight_decay=0.015,
    )
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, steps, eta_min=0.0000005
    )


def fit(task, out):
    seed()
    stage = TASKS[task]
    m = initialize(task).cuda().to(memory_format=torch.channels_last)
    data = schedule(stage)
    bs = 32
    steps = len(data) // bs
    opt, sch = optimizer(m, steps)
    ds = Frames(data, "train", 4000000)
    for i, (x, k) in enumerate(loader(ds, bs), 1):
        if i % 50 == 0:
            print(stage, i, flush=True)
        m.train()
        x = tensor(x)
        k = k.cuda()
        x = augment_noise(x)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = m(x).float()
            loss = F.binary_cross_entropy_with_logits(
                z[:, 1] - z[:, 0], (k > 0).float(), pos_weight=z.new_tensor([3.0])
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        sch.step()
    torch.save(dict(state_dict=m.state_dict(), step=i), out / (task + ".pt"))


def adapt(task, out, path):
    seed()
    m = load_weights(build(task, initial=True), path)
    if task == "cdfa":
        MoDA.expand_inputs(m)
        m.wide = True
    m = m.cuda().to(memory_format=torch.channels_last)
    steps = 204
    bs = 24
    opt = torch.optim.AdamW(
        [
            dict(
                params=[
                    p for n, p in m.named_parameters() if n.startswith("xception") == b
                ]
            )
            for b in [False, True]
        ],
        weight_decay=0.015,
    )
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, [0.00004, 0.000006], steps, pct_start=0.12, final_div_factor=5
    )
    data = schedule("detect")[bs * 204 : bs * 408]
    assert len(data) == bs * steps
    for i, (im, k) in enumerate(
        loader(Frames(data, "train", 618000 + bs * 204), bs), 1
    ):
        x = tensor(im)
        k = k.cuda()
        m.train()
        x = augment_noise(x)
        if random.random() < 0.65:
            size = random.randint(140, 272)
            x = F.interpolate(
                F.interpolate(
                    x,
                    size=(size, size),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                ),
                size=(299, 299),
                mode="bilinear",
                align_corners=False,
            )
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = m(x).float()
            loss = F.binary_cross_entropy_with_logits(
                z[:, 1] - z[:, 0], (k > 0).float(), weight=torch.where(k == 0, 2.0, 1.0)
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 2, error_if_nonfinite=True)
        opt.step()
        sch.step()
        if i % 51 == 0:
            print(task, i, loss.item(), flush=True)
    torch.save(dict(state_dict=m.cpu().state_dict(), step=i), out / (task + ".pt"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["full", "cross", "ablation", "trace", "all"])
    p.add_argument("--out", type=Path, default=ROOT / "runs")
    args = p.parse_args()
    out = args.out.resolve()
    if out.is_relative_to((ROOT / "weights").resolve()):
        p.error("Use a separate output directory")
    out.mkdir(parents=True, exist_ok=True)

    from base import pretrain

    stage = out / "base"
    stage.mkdir(exist_ok=True)
    if args.task in ("full", "all"):
        adapt("full", out, pretrain("full", stage))
    if args.task in ("cross", "all"):
        for task in ONLY:
            fit(task, out)
    if args.task in ("ablation", "all"):
        for task in VARIANTS:
            adapt(task, out, pretrain(task, stage))
    if args.task in ("trace", "all"):
        if not (stage / "full_stage.pt").exists():
            pretrain("full", stage)
        pretrain("trace", stage, out / "trace.pt")
