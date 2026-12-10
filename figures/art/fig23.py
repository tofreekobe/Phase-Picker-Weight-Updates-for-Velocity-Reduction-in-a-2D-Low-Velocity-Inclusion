"""Redraw Figures 2 and 3 from the portable path and waveform arrays alongside this file."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUTPUT = HERE.parent / "figures"
INK = "#202B33"
GRAY = "#59656C"
TEAL = "#126C71"
RUST = "#A54F2D"
GRID = "#DCE1E2"
P_BAND = "#E7ECEC"
MM = 1 / 25.4
WIDTH = 170
DASH = (0, (3.5, 2.0))

def configure():
    for fp in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc"):
        if Path(fp).is_file():
            font_manager.fontManager.addfont(fp)
    available = {item.name for item in font_manager.fontManager.ttflist}
    cjk = next((n for n in ("Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei") if n in available), None)
    if not cjk:
        raise RuntimeError("需要 Microsoft YaHei、Noto Sans CJK SC、Source Han Sans SC 或 SimHei 字体。")
    mpl.rcParams.update({"font.family": [cjk, "DejaVu Sans"], "font.size": 8.0,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRAY,
        "xtick.color": GRAY, "ytick.color": GRAY, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": .58, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "xtick.major.width": .6,
        "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.unicode_minus": True, "legend.frameon": False, "legend.fontsize": 7.5,
        "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "phys-v13",
        "savefig.facecolor": "white", "figure.facecolor": "white", "path.simplify": False})

def panel(fig, height, x, y, w, h):
    return fig.add_axes([x/WIDTH, 1-(y+h)/height, w/WIDTH, h/height])

def text(fig, height, x, y, label, **kwargs):
    return fig.text(x/WIDTH, 1-y/height, label, va="center", **kwargs)

def header(fig, height, x, y, letter, title):
    text(fig,height,x,y,letter,weight="bold",size=10.4)
    text(fig,height,x+5.4,y,title,weight="bold",size=9.0)

def export(fig, number):
    OUTPUT.mkdir(parents=True,exist_ok=True)
    stem = OUTPUT / f"Fig{number}"
    fig.savefig(stem.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None, "Creator": "Matplotlib"})
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    plt.close(fig)

def count_map(ax, counts, cmap, ylabel):
    ax.pcolormesh(np.arange(7)-.5,np.arange(5)-.5,counts, cmap=cmap, vmin=0,vmax=28,
                  edgecolors="white", linewidth=.75, shading="flat",rasterized=False)
    for (dep,rad), value in np.ndenumerate(counts):
        c = cmap(value / 28)
        rgb = np.array(c[:3])
        rgb = np.where(rgb <= .04045, rgb / 12.92, ((rgb+.055)/1.055)**2.4)
        luminance = rgb @ np.array([.2126,.7152,.0722])
        ax.text(rad,dep,str(value),ha="center",va="center",size=8.1,
                color="white" if luminance < .177 else "#05090B")
    ax.set(xlim=(-.5,5.5),ylim=(3.5,-.5),xticks=range(6),xticklabels=["0.4","0.6","0.9","1.2","1.8","2.6"],
           yticks=range(4),yticklabels=["3","5","7","9"], xlabel="半径 / km", ylabel=ylabel)
    ax.xaxis.labelpad=1
    ax.yaxis.labelpad=1
    ax.tick_params(length=0,pad=2.5)
    for spine in ax.spines.values():
        spine.set_visible(False)

def figure2():
    h = 106
    fig = plt.figure(figsize=(WIDTH*MM,h*MM))
    cmap = LinearSegmentedColormap.from_list("counts",["#F2F5F4","#D1E1E0","#8DBBBA","#428D90","#195C62"])
    with np.load(DATA / "fig2_physical.npz") as d:
        assert d["ids"].tolist() == [f"{c}{r}{z}{v}" for c in "CX" for r,z,v in np.ndindex(6,4,3)]
        assert d["geom_delay_ms"].shape == (144,8,12)
        mats = []
        for s,sl in enumerate((slice(0,72),slice(72,144))):
            geometry = d["reference_index_velocity"][sl].reshape(6,4,3,8,12)
            counts = np.count_nonzero(geometry[:,:,1]!=geometry[:,:,2],axis=(-2,-1)).T
            mats.append(counts)
            x = 4+86*s
            header(fig,h,x,4.0,"ab"[s],["居中模型","横移模型"][s])
            text(fig,h,x+35,4.1,f"{(counts==0).sum()}/24 组全道重合",size=8,color=GRAY)
            ax=panel(fig,h,16+82*s,11.4,67,26.5)
            count_map(ax,counts,cmap,"圆心深度 / km" if s==0 else "")
        assert [int(np.max(m)) for m in mats] == [28,23]
        assert [int(np.sum(m==0)) for m in mats] == [11,9]
        text(fig,h,16,51.7,"格内计数为 5% 与 9% 降幅之间参考样点不同的源检对数，每格共 96 对。",size=7.6,color=GRAY)
        header(fig,h,4,60.0,"c","速度样点的量化误差")
        header(fig,h,90,60.0,"d","阈值初动与几何时差")
        a = panel(fig,h,16,70.8,64,23.7)
        a.axvline(0,ls=(0,(1.3,1.8)),lw=.8,color="#9AA5A7",zorder=1)
        for clock,color,style,lab in [("array",GRAY,DASH,"原索引"),("velocity",TEAL,"-","校准索引")]:
            raw = d["reference_index_"+clock].astype(float) * 10 - 2.5 - 1000*d["p_time_s"]
            res = d["quantization_ms_"+clock] - (2.5 if clock=="array" else 0)
            np.testing.assert_allclose(raw,res,atol=3e-12,rtol=0)
            x,n = np.unique(res.ravel(),return_counts=True)
            a.step(np.r_[-8,x,5.5],np.r_[0,100*n.cumsum()/n.sum(),100],where="post",
                   color=color,ls=style,lw=1.25,label=lab)
        a.grid(axis="y",color=GRID,lw=.55,zorder=0);a.set_axisbelow(True)
        a.set(xlim=(-8,5.5),ylim=(-2,103),xticks=[-7.5,-5,-2.5,0,2.5,5],yticks=[0,50,100],
              xlabel="所选样点时刻减去 P 参考 / ms",ylabel="累计比例 / %")
        a.legend(loc="lower left",bbox_to_anchor=(0,1.035),ncol=2,borderaxespad=0,
                 handlelength=2.2,handletextpad=.5,columnspacing=1.0)
        b = panel(fig,h,110,70.8,54,23.7)
        for i,(sl,kind) in enumerate([(slice(0,72),0),(slice(72,144),0),(slice(0,72),1),(slice(72,144),1)]):
            g = d["geom_delay_ms"][sl]
            m = g>1e-7 if kind else g<=1e-7
            assert m.sum()==(5448,5499,1464,1413)[i]
            y = (3.2,2.37,.92,.09)[i]
            med,q95 = np.quantile(np.abs(d["onset_delay_ms_velocity"][sl]-g)[m],[.5,.95])
            b.plot(med,y,"o",ms=4.6,color=INK,label="中位数" if i==0 else None)
            b.plot(q95,y,"D",ms=4.5,color=GRAY,mfc="white",mew=.95,label="95%分位数" if i==0 else None)
        b.grid(axis="x",color=GRID,lw=.55);b.set_axisbelow(True);b.spines["left"].set_visible(False)
        b.tick_params(axis="y",length=0,pad=3)
        b.set(xlim=(-1.4,28.2),xticks=[0,10,20],ylim=(-.45,3.7),yticks=[3.2,2.37,.92,.09],
              yticklabels=["零延迟 · 居中","零延迟 · 横移","非零延迟 · 居中","非零延迟 · 横移"],xlabel="时差的绝对偏差 / ms")
        b.legend(loc="lower left",bbox_to_anchor=(-.07,1.035),ncol=2,handlelength=1.1,
                 borderaxespad=0,columnspacing=.8,handletextpad=.35)
    export(fig,2)

def reference_lines(ax, s, show_p=True):
    if show_p:
        ax.axvspan(-.2,.5,facecolor=P_BAND,lw=0,zorder=0)
        ax.axvline(0,color=GRAY,lw=.8,ls=(0,(1.3,2.0)),zorder=1)
    ax.axvline(s,color=GRAY,lw=.9,ls=(0,(4.2,2.0)),zorder=1)
    ax.axhline(0,color=GRID,lw=.55,zorder=0)
    ax.yaxis.labelpad=2

def figure3():
    h = 101
    fig = plt.figure(figsize=(WIDTH*MM,h*MM))
    data = np.load(DATA / "fig3_trace.npz")
    t = data["velocity_time_s"]-float(data["p_s"])
    s = float(data["s_s"])-float(data["p_s"])
    w5,w9 = data["C321_mm_s"],data["C322_mm_s"]
    delta = w9-w5
    assert np.isclose(s,1.82622317754256)
    assert np.argmax(abs(delta),axis=1).tolist()==[504,503]
    legend = [Line2D([],[],color=GRAY,ls=DASH,lw=1.05,label="降幅 5%"),
              Line2D([],[],color=TEAL,lw=1.10,label="降幅 9%"),
              Patch(facecolor=P_BAND,edgecolor="none",label="P 属性窗")]
    fig.legend(handles=legend,loc="upper center",bbox_to_anchor=(.5,1.003),ncol=3,
               handlelength=2.5,handletextpad=.45,columnspacing=1.6,borderpad=.2)
    complete = (t[0], t[-1])
    for comp,x in [(0,0),(1,84)]:
        header(fig,h,4+x,10.7,"ab"[comp],["北向速度 N","向上速度 Z"][comp])
        ax = panel(fig,h,16+x,20.3,65,21.5)
        reference_lines(ax,s)
        ax.plot(t,w9[comp],color=TEAL,lw=1.12,zorder=2)
        ax.plot(t,w5[comp],color=GRAY,ls=DASH,lw=1.00,zorder=3)
        ax.set(xlim=complete,ylim=(-46,46),yticks=[-40,0,40],xticks=[-2,0,2,4,6],
               xlabel="相对 P 参考时刻 / s",ylabel="速度 / (mm/s)" if comp==0 else "")
        for value,title in ((0,"P 参考"),(s,"S 参考")):
            ax.text(value,1.04,title,transform=ax.get_xaxis_transform(),ha="center",va="bottom",size=7.35,color=GRAY)
    header(fig,h,4,58.4,"c","两分量的速度差")
    header(fig,h,88,58.4,"d","S 参考附近的速度差")
    c=panel(fig,h,16,68.6,65,20.5)
    e=panel(fig,h,100,68.6,65,20.5)
    reference_lines(c,s)
    reference_lines(e,s,show_p=False)
    for ax in (c,e):
        ax.plot(t,delta[0],color=INK,lw=1.05,label="N",zorder=2)
        ax.plot(t,delta[1],color=RUST,lw=1.05,ls=(0,(3.5,1.6)),label="Z",zorder=3)
        ax.set(ylim=(-17,17),yticks=[-15,0,15],xlabel="相对 P 参考时刻 / s")
    c.set(xlim=complete,xticks=[-2,0,2,4,6],ylabel="9% − 5% / (mm/s)")
    c.legend(loc="upper left",bbox_to_anchor=(0,1.33),ncol=2,handlelength=2.3,handletextpad=.4,
             borderaxespad=0,columnspacing=1.2)
    zoom = (1.36,2.28)
    c.plot(zoom,[15.4,15.4],color=GRAY,lw=.8,clip_on=False)
    for t0 in zoom:
        c.plot([t0,t0],[14.1,15.4],color=GRAY,lw=.8,clip_on=False)
    c.text(np.mean(zoom),1.045,"d",ha="center",transform=c.get_xaxis_transform(),size=7.5)
    e.set(xlim=zoom,xticks=[1.4,1.6,1.8,2.0,2.2])
    e.text(s,1.04,"S 参考",ha="center",va="bottom",transform=e.get_xaxis_transform(),size=7.35,color=GRAY)
    for i, (col, label) in enumerate([(INK,"N"),(RUST,"Z")]):
        j=int(np.argmax(abs(delta[i])))
        e.plot(t[j],delta[i,j],marker="o" if i==0 else "D",ms=3.7,mec=col,mfc="white",mew=.85,zorder=4)
        e.annotate(f"{label}  {delta[i,j]:+.2f}".replace("-","−"),xy=(t[j],delta[i,j]),
                   xytext=(1.40,-12.9 if i==0 else 13.2),ha="left",va="center",fontsize=7.5,
                   color=col,arrowprops={"arrowstyle":"-","color":col,"lw":.65,"shrinkA":1.5,"shrinkB":3})
    export(fig,3)

if __name__=="__main__":
    configure()
    figure2()
    figure3()



