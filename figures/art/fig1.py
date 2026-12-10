"""Acquisition, data reuse, readout and genuine paired-window example for Figure 1.

Run without arguments to render from the portable data extract. Pass --refresh in the
original research workspace to rebuild the extract and verify it against the raw arrays.
"""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = HERE/"data"
INK, GRAY, TEAL, RUST = "#202B33", "#59656C", "#126C71", "#A54F2D"
RULE, GRID = "#A8B2B5", "#D7DEDF"
WIDTH, HEIGHT = 170, 126

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def csvrows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def extract():
    calibration=ROOT/"revision_v12"/"calibration"
    intervention=ROOT/"revision_v12"/"intervention"
    g=read(ROOT/"assets/synthetic/geometry.json")
    centered=read(ROOT/"assets/synthetic/cloud_continuous/manifest.json")["media"]
    shifted=read(ROOT/"revision_20261208/new_media/manifest.json")["media"]
    centered=[r for r in centered if r["medium_id"].startswith("C")]
    assert len(centered)==len(shifted)==72
    def layout(media,mid):
        row=next(r for r in media if r["medium_id"]==mid)
        return [row["center_x_km"],row["depth_km"],row["radius_km"]]
    def coords(records):
        return [[r["x_m"]/1000,r["depth_m"]/1000] for r in records]
    data={k:coords([s for s in g["sources"] if s["group"]==k]) for k in ("A","B")}
    data.update(receivers=coords(g["receivers"]),C321=layout(centered,"C321"),X321=layout(shifted,"X321"))
    data["ray"]=[[float(r["x_km"]),float(r["depth_km"])] for r in csvrows(calibration/"figure3_geometric_path.csv")]
    assert data["A"]==[[x,12.] for x in (3.,7.,15.,19.)]
    assert data["B"]==[[x,12.] for x in (5.,9.,17.,21.)]
    assert data["receivers"]==[[float(x),1.] for x in range(1,24,2)]
    assert data["C321"]==[12.,7.,1.2] and data["X321"]==[14.,7.,1.2]
    assert [data["ray"][0],data["ray"][-1]]==[[7.,12.],[17.,1.]]
    windows=csvrows(intervention/"selection.csv")
    active=[r for r in windows if r["geometry"]=="X32" and r["selected"]=="1"]
    assert len(active)==8 and all(r["equal_label"]=="1" for r in active)
    assert any((r["source_idx"],r["receiver_idx"])==("3","9") for r in active)
    phys=[r for r in csvrows(calibration/"physical_paths.csv") if r["medium_id"] in ("X321","X322")
          and r["source_id"]=="S03" and r["receiver_id"]=="R09"]
    assert len(phys)==2
    # Acquisition order is (source, receiver, E/N/Z, sample). Odd source IDs form set A.
    path = (3-1)*12+9-1
    within_a = 12+9-1
    with np.load(intervention/"data/X32_0.npz") as pairs:
        k=pairs["chosen"].tolist().index(within_a)
        p,q=pairs["picks"][:,path]
        c=pairs["centers"][k]
        o=pairs["offsets"][path]
        assert p==q and p==o+round((float(phys[0]["p_time_s"])+.0025)*100)
        assert c==o+round((np.mean([float(v["s_time_s"]) for v in phys])+.0025)*100)
        raw=pairs["raw"][:,path,2,:]
        delta=pairs["deltas"][0,:2,k,2,:]
        samples=np.arange(p-35,c+42)
        taper=np.ones(41,dtype="f4")
        taper[:6]=(1.-np.cos(np.pi*np.arange(6)/5))/2
        taper[-6:]=taper[:6][::-1]
        curves=[]
        for i,center in enumerate((c,c-60)):
            cut=np.arange(center-20,center+21)
            np.testing.assert_array_equal(delta[i],(raw[1,cut]-raw[0,cut])*taper)
            perturb=np.zeros(raw.shape[-1],dtype=np.float32)
            perturb[cut]=delta[i]
            curves.append(1000.*perturb[samples].astype(float))
        data.update(center_rel_s=float((c-p)/100),p_index=int(p),s_index=int(c),
                    example="X321 and X322 / repetition 0 / S03-R09 / Z",
                    t=((samples-p)/100).tolist(),host=(1000.*raw[0,samples].astype(float)).tolist(),
                    donor=(1000.*raw[1,samples].astype(float)).tolist(),
                    candidate=curves[0].tolist(),adjacent=curves[1].tolist())
    DATA.mkdir(parents=True,exist_ok=True)
    (DATA/"fig1.json").write_text(json.dumps(data,ensure_ascii=False,separators=(",",":"))+"\n",encoding="utf8")

def setup():
    for filename in ("C:/Windows/Fonts/msyh.ttc","C:/Windows/Fonts/msyhbd.ttc"):
        if Path(filename).exists():font_manager.fontManager.addfont(filename)
    names={f.name for f in font_manager.fontManager.ttflist}
    cjk=next(n for n in ("Microsoft YaHei","Noto Sans CJK SC","Source Han Sans SC","SimHei") if n in names)
    mpl.rcParams.update({"font.family":[cjk,"DejaVu Sans"],"font.size":8,"text.color":INK,
        "axes.labelcolor":INK,"xtick.color":GRAY,"ytick.color":GRAY,"axes.edgecolor":RULE,"axes.linewidth":.6,
        "xtick.major.size":2.6,"ytick.major.size":2.6,"xtick.major.width":.55,"ytick.major.width":.55,
        "xtick.labelsize":7.25,"ytick.labelsize":7.25,"axes.labelsize":7.8,
        "xtick.major.pad":2.5,"ytick.major.pad":2.5,"legend.frameon":False,
        "pdf.fonttype":42,"svg.fonttype":"none","svg.hashsalt":"v13-fig1","savefig.facecolor":"white"})

def render(out):
    d=read(DATA/"fig1.json")
    f=plt.figure(figsize=(WIDTH/25.4,HEIGHT/25.4))
    def txt(x,y,s,size=8,**kw):
        return f.text(x/WIDTH,1-y/HEIGHT,s,ha=kw.pop("ha","left"),va="center",fontsize=size,**kw)
    def line(x0,y0,x1,y1,**kw):
        f.add_artist(Line2D([x0/WIDTH,x1/WIDTH],[1-y0/HEIGHT,1-y1/HEIGHT],transform=f.transFigure,**kw))
    def axes(x,y,w,h):
        return f.add_axes([x/WIDTH,1-(y+h)/HEIGHT,w/WIDTH,h/HEIGHT])
    def head(x,y,letter,title):
        txt(x,y,letter,9.2,weight="bold");txt(x+5.8,y,title,9.1,weight="bold")
    def key(x,y,m,size,face,edge,title):
        line(x,y,x,y,marker=m,markersize=size,markerfacecolor=face,markeredgecolor=edge,markeredgewidth=.7,lw=0)
        txt(x+2.5,y,title,7.6)
    head(1.5,3.0,"a","居中与横移的低速体")
    ax=axes(10.5,9,62.5,41.67)
    ax.set(xlim=(0,24),ylim=(16,0),xticks=[0,6,12,18,24],yticks=[0,4,8,12,16])
    ax.set_aspect("equal")
    ax.set_ylabel("深度 / km",labelpad=1)
    ax.set_xlabel("水平距离 / km",labelpad=0.5)
    for label,ec,fc,ls in (("C321",TEAL,"#E3EFEE","-"),("X321",RUST,"none",(0,(3,1.5)))):
        x,z,r=d[label];ax.add_patch(Circle((x,z),r,ec=ec,fc=fc,lw=.95,ls=ls,zorder=3))
    ray=np.array(d["ray"])
    ax.plot(*ray.T,c=GRAY,lw=.75,ls=(0,(1.6,1.7)),zorder=1)
    rx=np.array(d["receivers"]);ax.scatter(*rx.T,marker="v",s=17,c=INK,zorder=5)
    for group,m,s,face in (("A","*",37,INK),("B","D",15,"white")):
        ax.scatter(*np.array(d[group]).T,marker=m,s=s,edgecolors=INK,facecolors=face,linewidths=.7,zorder=5)
    def leader(text,xy,pos,color,ha="left"):
        ax.annotate(text,xy=xy,xytext=pos,ha=ha,va="center",size=7.5,color=color,
                    arrowprops=dict(arrowstyle="-",lw=.6,shrinkA=1,shrinkB=1,color=color))
    leader("居中",(10.9,7.3),(5.1,7),TEAL)
    leader("横移",(15,7.4),(17.2,7.0),RUST)
    ax.text(7,13.8,"S03",ha="center",va="center",fontsize=7.05)
    ax.text(17.5,2.9,"R09",ha="left",va="center",fontsize=7.05)
    key(13,63,"*",6.7,INK,INK,"A 组震源");key(36,63,"D",4.0,"white",INK,"B 组震源")
    key(59,63,"v",4.5,INK,INK,"接收器")
    head(82.5,3,"b","同批记录的降幅估计")
    txt(83,10,"每个介质各取 48 道 A 组记录及 P 参考",8.3,weight="bold")
    txt(83,17,"波形摘要",7.7,color=GRAY)
    txt(100.5,17,"按 P 对齐叠加，汇总逐道属性",7.8)
    txt(166.5,17,r"$X_A$",8.5,ha="right")
    txt(83,23,"微调权重",7.7,color=GRAY)
    txt(100.5,23,"从家族父本微调 60 步",7.8)
    txt(166.5,23,r"$W_A$",8.5,ha="right")
    line(83,28,168,28,color=RULE,lw=.55)
    txt(83,33,"比较",7.7,color=GRAY);txt(102,33,"参照输入",7.7,color=GRAY);txt(133.5,33,"比较输入",7.7,color=GRAY)
    txt(83,39,"同一批 A",7.8);txt(102,39,r"$X_A$",8.3);txt(133.5,39,r"$X_A + W_A$",8.3)
    txt(83,45,"跨震源",7.8);txt(102,45,r"$X_B + X_A$",8.3);txt(133.5,45,r"$X_B + W_A$",8.3)
    line(83,49,168,49,color=RULE,lw=.55)
    txt(83,54.5,"居中库拟合",8.15,weight="bold");txt(135,54.5,"横移库检验",8.15,weight="bold")
    line(107.8,54.5,130.8,54.5,lw=.72,c=GRAY)
    line(130.8,54.5,130.8,54.5,marker=">",markersize=3.6,markerfacecolor=GRAY,markeredgecolor=GRAY,lw=0)
    txt(83,61,"72 个介质 · 八维读出",7.75);txt(135,61,"72 个 · 系数固定",7.75)
    head(1.5,70,"c","同路径的双向局部替换")
    txt(58,70,"X321 / X322，S03–R09",7.6,color=GRAY)
    c=d["center_rel_s"];time=np.array(d["t"])
    w1=axes(12,77,88,14.8);w2=axes(12,98,88,12)
    for a in (w1,w2):
        a.set_xlim(time[0],time[-1]);a.spines[["top","right"]].set_visible(False)
        a.axvspan(c-.8,c-.4,facecolor="#F1E9DE",zorder=-2,lw=0)
        a.axvspan(c-.2,c+.2,facecolor="#DFEEEC",zorder=-2,lw=0)
        a.axvline(0,ls=(0,(1,1.6)),c=GRAY,lw=.6,zorder=0)
        a.axhline(0,c=RULE,lw=.45,zorder=0)
    w1.plot(time,d["host"],c=GRAY,ls=(0,(3,1.5)),lw=1.0)
    w1.plot(time,d["donor"],c=TEAL,lw=.75)
    w1.set(ylim=(-31,30),yticks=[-20,0,20],xticks=[])
    w1.text(0,1.06,"P",transform=w1.get_xaxis_transform(),ha="center",size=7.2)
    w1.text(c-.60,1.06,"邻窗",transform=w1.get_xaxis_transform(),ha="center",size=7.4)
    w1.text(c,1.06,"候选窗",transform=w1.get_xaxis_transform(),ha="center",size=7.4)
    w2.plot(time,np.where((time >= c-.805)&(time<=c-.395),d["adjacent"],np.nan),c=RUST,ls=(0,(3,1.3)),lw=1.0)
    w2.plot(time,np.where((time >= c-.205)&(time<=c+.205),d["candidate"],np.nan),c=TEAL,lw=1.05)
    w2.set(ylim=(-1.6,2.25),yticks=[-1,0,2],xticks=[0,.5,1.,1.5,2.])
    w2.set_xlabel("相对量化 P 参考的时间 / s",labelpad=.9)
    w1.set_ylabel("Z 速度",labelpad=.55,fontsize=7.6)
    w2.set_ylabel("施加增量",labelpad=.6,fontsize=7.6)
    txt(108,79,"原始 Z 速度（mm/s）",8.0,weight="bold")
    line(108,85.0,115,85.0,c=GRAY,ls=(0,(3,1.5)),lw=1.0);txt(116.5,85.0,"5% 宿主",7.65)
    line(139.5,85.0,146.5,85.0,c=TEAL,lw=.9);txt(148,85.0,"9% 供体",7.65)
    txt(108,94,"换入 5% 宿主的增量（mm/s）",8.0,weight="bold")
    line(108,100,115,100,c=RUST,ls=(0,(3,1.3)),lw=1.0);txt(116.5,100,"邻窗",7.65)
    line(139.5,100,146.5,100,c=TEAL,lw=1);txt(148,100,"候选窗",7.65)
    txt(108,109,"每次替换 A 组 8 道，重新微调",7.8)
    txt(108,114.3,"比较按供、宿主降幅定向的预测差",7.65)
    txt(108,119.6,"B 组 48 道始终保留宿主记录",7.65)
    out.mkdir(exist_ok=True,parents=True)
    f.savefig(out/"Fig1.pdf",metadata={"CreationDate":None,"Creator":"Matplotlib"})
    f.savefig(out/"Fig1.svg",metadata={"Date":None})
    f.savefig(out/"Fig1.png",dpi=600)
    plt.close(f)

if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--refresh",action="store_true",help="Extract and verify from the original research workspace.")
    cli.add_argument("--out",type=Path,default=HERE.parent/"figures")
    args=cli.parse_args()
    if args.refresh:extract()
    setup()
    render(args.out)
