"""Compact Figure 3b. Axes use scene-centered log features standardized on development data."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
with (root / "results/points.csv").open() as f:
    data = list(csv.DictReader(f))
    rows = [r for r in data if
            (r["method"],r["split"],r["paired"]) == ("band","test","1")]
assert len(rows) == 297
mpl.rcParams.update({"pdf.fonttype":42, "font.size":8, "mathtext.fontset":"stix"})
fig = plt.figure(figsize=(3.5,3.35))
ax = fig.add_axes([0,0,1,1],projection="3d")
ax.view_init(elev=27,azim=-62)
ax.set_box_aspect((1.17,1,.95),zoom=1.02)
palette = [("MimicMotion","#ed2528"),("MusePose","#2679b7"),("Animate Anyone","#44a64c")]
for name,color in palette:
    z = np.array([[float(r[k]) for k in ("zT","zE","zH")] for r in rows if r["model"]==name])
    assert len(z)==99
    ax.scatter(*z.T,s=10,c=color,alpha=.88,lw=0,depthshade=False,label=name)
for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
    axis.set_pane_color((.975,.975,.975,1))
    axis._axinfo["grid"].update(color="#b0b0b0",linewidth=.55)
    axis.set_label_text("")
    axis.labelpad=-4
    axis.line.set_linewidth(.7)
    axis.set_tick_params(pad=-2,labelsize=7)
ax.set_xticks(range(-2,3))
ax.set_yticks(range(-2,4))
ax.set_zticks(range(-3,5))
ax.legend(loc="upper right",bbox_to_anchor=(.98,.991),fontsize=7.5,
          labelspacing=.24,handletextpad=.2,borderpad=.4,framealpha=.95)
for x,y,label,angle in [
    (.33,.052,r"Dominant period $T$",-14),
    (.90,.133,r"$E_{\mathrm{low}}\,/\,E_{\mathrm{high}}$",45),
    (1.024,.57,r"$H_{\mathrm{low}}$",90)]:
    fig.text(x,y,label,ha="center",va="center",rotation=angle,fontsize=9.5)
for ext in ("png","pdf"):
    fig.savefig(root / ("Figure3b."+ext),dpi=500,bbox_inches="tight",pad_inches=.02)


plt.close(fig)

import plotly.graph_objects as go
interactive = go.Figure()
for name,color in palette:
    pts = [r for r in rows if r["model"] == name]
    x,y,z = np.array([[float(r[k]) for k in ("zT","zE","zH")] for r in pts]).T
    tips = [f"{name} · ref {r['ref']} · action {r['action']}<br>T {float(r['T']):.4f} px · ratio {float(r['E']):.5f} · H_low {float(r['H']):.5f}<br>Mapped cluster: {r['pred']}" for r in pts]
    interactive.add_trace(go.Scatter3d(x=x,y=y,z=z,name=name,mode="markers",text=tips,
        hovertemplate="%{text}<extra></extra>",marker=dict(color=color,size=4,opacity=.88)))
interactive.update_layout(template="plotly_white",margin=dict(l=0,r=0,t=10,b=0),
    legend=dict(x=.98,xanchor="right",y=.98,borderwidth=1,bordercolor="#ccc"),
    scene=dict(xaxis_title="Dominant period T",yaxis_title="E_low / E_high",zaxis_title="H_low",
               aspectmode="manual",aspectratio=dict(x=1.17,y=1,z=.95),
               camera=dict(eye=dict(x=.84,y=-1.57,z=.91))))
interactive.write_html(root/"Figure3b.html",include_plotlyjs=True)

fig = plt.figure(figsize=(7.4,3.6))
for i,(split,title) in enumerate([("matched","Natural background"),("white","White background")]):
    ax = fig.add_subplot(1,2,i+1,projection="3d")
    ax.view_init(elev=27,azim=-62)
    ax.set_title(title,pad=1)
    for name,color in palette:
        pts = [r for r in data if (r["method"],r["split"],r["paired"],r["model"])==("band",split,"1",name)]
        assert len(pts)==30
        z = np.array([[float(r[k]) for k in ("zT","zE","zH")] for r in pts])
        ax.scatter(*z.T,s=11,c=color,alpha=.88,lw=0,depthshade=False,label=name)
    if i==0:
        first=ax
    else:
        for a,b in zip((first.xaxis,first.yaxis,first.zaxis),(ax.xaxis,ax.yaxis,ax.zaxis)):
            lo,hi = np.stack([a.get_view_interval(),b.get_view_interval()]).T
            for axis in (a,b):
                axis.set_view_interval(min(lo),max(hi),ignore=True)
    for axis,label in zip((ax.xaxis,ax.yaxis,ax.zaxis),["T","E_low / E_high","H_low"]):
        axis.set_tick_params(pad=-2,labelsize=7)
        axis.set_label_text(label)
        axis.labelpad=-4
fig.legend(*ax.get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False)
for ext in ("png","pdf"):
    fig.savefig(root/("Background."+ext),dpi=320,bbox_inches="tight",pad_inches=.15)
