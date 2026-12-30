import csv
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
GROUPS = [
    ("Real", "Real", "#1f77b4", "-"),
    ("Deepfake", "Deepfake", "#ff7f0e", "--"),
    ("MAD", "MAD", "#d62728", "-"),
]

def main():
    with (ROOT/'yaw.csv').open() as f:
        rows=list(csv.DictReader(f))
    tracks={}
    for row in rows:tracks.setdefault((row['group'],row['file']),[]).append(float(row['yaw_deg']))
    stats=[['group','time_s','mean_abs_delta_deg','sample_sd_deg','n']]

    mpl.rcParams.update({"font.family":"DejaVu Serif", "font.size":14,
                         "pdf.fonttype":42, "axes.linewidth":1.3})
    fig, ax = plt.subplots(figsize=(9, 6))
    t = np.arange(30) / 15
    peak = 0.0
    for folder, label, color, style in GROUPS:
        paths = sorted(p for g,p in tracks if g==folder)
        yaw = np.stack([tracks[folder, p] for p in paths]).astype(np.float64)
        if yaw.shape != (30, 30) or not np.isfinite(yaw).all():
            raise ValueError(folder)
        delta = np.abs(yaw - yaw[:, :1])
        mean = delta.mean(axis=0)
        sd = delta.std(axis=0, ddof=1)
        stats.extend((folder,time,m,d,len(paths)) for time,m,d in zip(t,mean,sd))
        peak = max(peak, float((mean + sd).max()))
        print(label, (mean + sd).max())
        ax.fill_between(t, np.maximum(0, mean-sd), mean+sd, color=color, alpha=.17, lw=0)
        ax.plot(t, mean, color=color, ls=style, lw=3.5, label=label)
    upper = 2 * np.ceil(peak * 1.05 / 2)
    ax.set(ylim=(0, upper), yticks=np.arange(0, upper+1, 2), xlim=(-.08, 2.04), xticks=[0, 1, 2])
    ax.set_xlabel("Time (s)", fontsize=23)
    ax.set_ylabel("|Δ Gaze Yaw| (°)", fontsize=21)
    ax.minorticks_on()
    ax.tick_params(length=6, width=1.2)
    ax.tick_params(which="minor", length=3)
    ax.legend(loc="upper center", ncol=3, fancybox=False, framealpha=.9,
              edgecolor="#888", fontsize=11.5, handlelength=3)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        try:
            fig.savefig(ROOT / ("Figure2b." + ext), dpi=240)
        except PermissionError:
            fig.savefig(ROOT / ("Figure2b_updated." + ext), dpi=240)
    plt.close(fig)
    with (ROOT/'summary.csv').open('w',newline='') as f:csv.writer(f).writerows(stats)

if __name__ == "__main__":
    main()
