"""Rebuild manuscript Figures 4 and 5 from per-medium predictions and verify archived estimates."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
W = 170
INK, MUTED, HAIR, TEAL, RUST = '#202B33','#59656C','#BAC2C5','#126C71','#A54F2D'
ARCH = ('eqtransformer','phasenet')
RADII, DEPTHS = (.4,.6,.9,1.2,1.8,2.6), (3,5,7,9)
LEVELS = np.array([2.,5.,9.])
SEEDS = ('20261115','20261116','20261117')
STYLES = ((TEAL,'o',TEAL),(RUST,'D','white'))
MM = 1/25.4

def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def recompute(data):
    ids = [f'X{i}{j}{k}' for i in range(6) for j in range(4) for k in range(3)]
    y = np.tile(LEVELS,24)
    pred = {}
    for r in rows(data/'fig4_predictions.csv'):
        g = (r['arch'],r['clock'],r['band'],r['route'])
        med = r['mid']
        assert med not in pred.setdefault(g,{}) and float(r['truth']) == y[ids.index(med)]
        pred[g][med] = [float(r[k]) for k in SEEDS]
    pred = {key:np.array([group[i] for i in ids]) for key,group in pred.items()}
    gs = {(r['arch'],float(r['radius']),int(r['depth'])):r
          for r in rows(data/'fig5_archived_geometry.csv')}
    side = np.array([int(gs[ARCH[0],r,z]['side']) for r in RADII for z in DEPTHS])
    assert np.unique(side,return_counts=True)[1].tolist() == [12,12]
    rng = np.random.default_rng(20261208)
    draw = np.concatenate([rng.choice(np.flatnonzero(side==s),(4000,12)) for s in sorted(set(side))],axis=1)
    points, gains, predictions = {}, {}, {}
    for r in rows(data/'fig4_archived_effects.csv'):
        basekey = (r['arch'],r['clock'],r['band'])
        b, p = (pred[(*basekey,r[v])] for v in ('baseline','route'))
        eb,ep = np.abs(b-y[:,None]), np.abs(p-y[:,None])
        d = (eb-ep).reshape(24,3,3).mean((1,2))
        ci = np.quantile(d[draw].mean(axis=1),[.025,.975])
        ref = [float(r[v]) for v in ('base_mae','mae','delta','lo','hi')]
        np.testing.assert_allclose([eb.mean(),ep.mean(),d.mean(),*ci],ref,atol=1e-12,rtol=0)
        points[(*basekey,r['baseline'],r['route'])] = (d.mean(),*ci)
        if (*basekey[1:],r['baseline'],r['route']) == ('velocity','edges','XA','XA+W'):
            arch = r['arch']
            a = p.mean(1).reshape(24,3)
            gains[arch] = d.reshape(6,4).T
            predictions[arch] = a
            if 'baseline' in predictions:
                np.testing.assert_array_equal(predictions['baseline'],b.mean(1).reshape(24,3))
            else:
                predictions['baseline'] = b.mean(1).reshape(24,3)
            for n,(rad,dep) in enumerate((rad,dep) for rad in RADII for dep in DEPTHS):
                held = gs[arch,rad,dep]
                np.testing.assert_allclose([d[n],*a[n]],
                                           [float(held[k]) for k in ('delta','pred2','pred5','pred9')],
                                           rtol=0,atol=1e-12)
    assert len(points)==18
    # Both architectures use the same frozen PhaseNet features in this comparison.
    common_rows=rows(data/'common_frozen_predictions.csv')
    for arch in ARCH:
        sub=[row for row in common_rows if row['family']==arch]
        assert [r['medium'] for r in sub]==ids
        base=np.array([float(r['frozen']) for r in sub])
        new=np.array([[float(r['batch_'+str(i)]) for i in (1,2,3)] for r in sub])
        paired=(np.abs(base-y)[:,None]-np.abs(new-y[:,None])).reshape(24,3,3).mean((1,2))
        result=(paired.mean(),*np.quantile(paired[draw].mean(axis=1),[.025,.975]))
        points[arch,'velocity','edges','commonF','commonF+W']=result
        expected=(.02980,-.06311,.12853) if arch=='eqtransformer' else (.02749,-.02108,.07899)
        np.testing.assert_allclose(result,expected,atol=5.1e-6,rtol=0)
    assert [int((gains[k]>0).sum()) for k in ARCH] == [16,18]
    assert [int((np.diff(predictions[k],axis=1)>0).all(1).sum()) for k in ('baseline',*ARCH)] == [21,18,21]
    return points,gains,predictions

def configure():
    for file in ('msyh.ttc','msyhbd.ttc'):
        path = Path('C:/Windows/Fonts')/file
        if path.exists():
            font_manager.fontManager.addfont(path)
    available = {f.name for f in font_manager.fontManager.ttflist}
    cn = next((f for f in ('Microsoft YaHei','Noto Sans CJK SC','Source Han Sans SC','SimHei') if f in available),None)
    if not cn:
        raise RuntimeError('Install Noto Sans CJK SC or Microsoft YaHei to reproduce the Chinese labels.')
    mpl.rcParams.update({'font.family':[cn,'DejaVu Sans'],'font.size':8.2,'text.color':INK,
                         'axes.labelcolor':INK,'axes.edgecolor':MUTED,'axes.linewidth':.62,
                         'xtick.color':INK,'ytick.color':INK,'xtick.labelsize':7.7,'ytick.labelsize':7.7,
                         'xtick.major.width':.58,'ytick.major.width':.58,'xtick.major.size':2.8,
                         'ytick.major.size':2.8,'axes.spines.top':False,'axes.spines.right':False,
                         'legend.frameon':False,'savefig.facecolor':'white','svg.fonttype':'none',
                         'pdf.fonttype':42,'svg.hashsalt':'velocity-summary-v13'})

def label(fig,x,y,txt,**kw):
    height = fig.get_figheight()/MM
    return fig.text(x/W,1-y/height,txt,ha=kw.pop('ha','left'),va='center',**kw)

def axes(fig,x,y,w,h):
    height = fig.get_figheight()/MM
    return fig.add_axes([x/W,(height-y-h)/height,w/W,h/height])

def heading(fig,x,y,letter,title):
    label(fig,x,y,letter,fontsize=10,weight='bold')
    label(fig,x+6,y,title,fontsize=9.4,weight='bold')

def key(fig,x,y,style,text):
    c,m,fc=style
    h=fig.get_figheight()/MM
    fig.add_artist(Line2D([x/W],[1-y/h],transform=fig.transFigure,ls='none',
                          marker=m,ms=4.4,mew=.92,mec=c,mfc=fc))
    label(fig,x+2.8,y,text,fontsize=7.9)

def write(fig,name,out):
    out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/(name+'.svg'),metadata={'Date':None,'Creator':'Matplotlib'})
    fig.savefig(out/(name+'.pdf'),metadata={'CreationDate':None,'Creator':'Matplotlib'})
    fig.savefig(out/(name+'.png'),dpi=600)
    plt.close(fig)

def draw_forest(ax, rows_in, points, labels, mark_primary, ticks, xlim):
    n=len(rows_in)
    ax.set(xlim=xlim,ylim=(-.48,n-.42),xticks=ticks)
    ax.axvline(0,color=MUTED,lw=.8,zorder=0)
    ax.axvline(.30,color=MUTED,lw=.8,ls=(0,(4,2.3)),zorder=0)
    ax.spines['left'].set_visible(False)
    ax.set_yticks(range(n-1,-1,-1),labels=labels)
    ax.tick_params(axis='y',length=0,pad=7,labelsize=8.1)
    ax.tick_params(axis='x',pad=2.2)
    ax.set_xlabel('MAE 减少量 / 百分点',fontsize=8.3,labelpad=2.4)
    for i,rc in enumerate(rows_in):
        ref_y=n-1-i
        for j,(arch,(c,m,fc)) in enumerate(zip(ARCH,STYLES,strict=True)):
            avg,lo,hi=points[(arch,*rc)]
            yy=ref_y+(.17 if j==0 else -.17)
            ax.plot([lo,hi],[yy,yy],color=c,lw=1.1,marker='|',mew=.85,ms=3.4,zorder=2)
            ax.plot(avg,yy,ls='none',marker=m,mfc=fc,mec=c,ms=4.4,mew=.92,zorder=3)
            if mark_primary and i==0:
                ax.annotate(f'均值 {avg:.4f}',(hi,yy),xytext=(4,0),textcoords='offset points',
                            ha='left',va='center',color=INK,size=7.9)
    if mark_primary:
        ax.get_yticklabels()[0].set_weight('bold')

def fig4(data,out):
    fig=plt.figure(figsize=(W*MM,136*MM))
    heading(fig,2,4.3,'a','A 组波形摘要的四种校准组合')
    key(fig,113,4.3,STYLES[0],'EQTransformer')
    key(fig,149,4.3,STYLES[1],'PhaseNet')
    a=axes(fig,55,11.1,108,32.8)
    combos=[('velocity','edges'),('velocity','grid'),('array','edges'),('array','grid')]
    labels=['物理时钟 · 补足端点','物理时钟 · 带内格点','数组时钟 · 补足端点','数组时钟 · 带内格点']
    draw_forest(a,[(c,b,'XA','XA+W') for c,b in combos],data,labels,True,
                [0,.05,.10,.15,.20,.25,.30],(-.02,.32))
    a.text(.3,1.02,'内部尺度 0.30',transform=a.get_xaxis_transform(),ha='right',va='bottom',size=7.6,color=MUTED)
    heading(fig,2,61.1,'b','固定校准定义，改变观测参照')
    label(fig,111,61.1,'横线为 95% 几何重抽区间',color=MUTED,fontsize=7.9)
    b=axes(fig,55,67,108,54.9)
    comparisons=[('XA','XA+W'),('XA+T','XA+T+W'),('FA','FA+W'),('commonF','commonF+W'),('record8','record+joint'),
                 ('measures8','measures+joint'),('XB+XA','XB+W')]
    labels=['A 组波形摘要','摘要与量化时刻','各自的冻结特征','共同冻结 PhaseNet','有序逐道波形','逐道属性与时刻','B 摘要固定，A 摘要换为权重']
    draw_forest(b,[('velocity','edges',*p) for p in comparisons],data,labels,False,
                [-.1,0,.1,.2,.3,.4,.5,.6,.7],(-.115,.705))
    b.axhline(.50,color=HAIR,ls=(0,(1.2,2.4)),lw=.65,xmin=-.37,xmax=1,clip_on=False,zorder=0)
    write(fig,'Fig4',out)


def luminance(color):
    v=np.asarray(to_rgb(color))
    v=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)
    return float(v@np.array([.2126,.7152,.0722]))

def pack(values, ax, y, diameter_mm):
    """Spread coincident dots vertically, keeping every prediction's x-coordinate exact."""
    center=ax.transData.transform((0,y))
    scale_y=abs(ax.transData.transform((0,y+1))[1]-center[1])
    x=np.array([ax.transData.transform((v,y))[0] for v in values])
    diameter=ax.figure.dpi * diameter_mm / 25.4
    placed=[]
    offsets=np.zeros(len(x))
    for i in np.argsort(x,kind='stable'):
        close=[j for j in placed if abs(x[i]-x[j])<diameter]
        candidates=[0.]
        for j in close:
            shift=np.sqrt(max(0.,diameter**2-(x[i]-x[j])**2))
            candidates.extend([offsets[j]-shift,offsets[j]+shift])
        for oy in sorted(candidates,key=abs):
            if all((x[i]-x[j])**2+(oy-offsets[j])**2>=diameter**2-1e-8 for j in close):
                offsets[i]=oy
                break
        placed.append(i)
    spread=(offsets-(offsets.max()+offsets.min())/2)/scale_y
    return y+spread

def fig5(gains,preds,out):
    fig=plt.figure(figsize=(W*MM,141*MM))
    cmap=LinearSegmentedColormap.from_list('gain',
             ['#70517D','#C5B8D0','#FAFAF8','#A5BECF','#42677D'])
    extent=max(float(np.abs(v).max()) for v in gains.values())
    norm=Normalize(-extent,extent)
    for idx,arch in enumerate(ARCH):
        origin=2 if idx==0 else 88
        heading(fig,origin,4.5,'ab'[idx],['EQTransformer','PhaseNet'][idx])
        label(fig,origin+51,4.5,f'{int((gains[arch]>0).sum())}/24 组改善',fontsize=7.9,color=MUTED)
        mat=gains[arch]
        ax=axes(fig,15 if idx==0 else 101,10,66,27.7)
        ax.pcolormesh(np.arange(7),np.arange(5),mat,cmap=cmap,norm=norm,
                      shading='flat',edgecolors='white',linewidth=.7,rasterized=False)
        ax.set(xlim=(0,6),ylim=(4,0),xticks=np.arange(6)+.5,xticklabels=RADII,
               yticks=np.arange(4)+.5,yticklabels=DEPTHS)
        ax.set_xlabel('半径 / km',fontsize=8.0,labelpad=2)
        ax.set_ylabel('深度 / km',fontsize=8.0,labelpad=1.5)
        for (r,c),v in np.ndenumerate(mat):
            color=cmap(norm(v))[:3]
            bg=luminance(color)
            fg='white' if (1.05/(bg+.05))>((bg+.05)/(luminance(INK)+.05)) else INK
            ax.text(c+.5,r+.5,f'{v:+.3f}'.replace('-','−'),ha='center',va='center',
                    fontsize=7.65,color=fg)
        ax.tick_params(axis='both',length=0,pad=2.6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    label(fig,30.5,51.8,'MAE 减少量 / 百分点',fontsize=8.1)
    cb=axes(fig,74,50.5,59,2.4)
    # Rectangles preserve editable vector fill and suppress PDF colorbar rasterization.
    edges=np.linspace(-extent,extent,129)
    cb.pcolormesh(edges,[0.,1.],((edges[:-1]+edges[1:])/2)[None,:],
                  cmap=cmap,norm=norm,shading='flat',rasterized=False)
    cb.set(yticks=[],xticks=[-.30,0,.30],xticklabels=['−0.30','0','+0.30'])
    cb.tick_params(axis='x',length=2,pad=1)
    for spine in cb.spines.values():
        spine.set_visible(False)

    heading(fig,2,63,'c','每档降幅的逐几何预测')
    key(fig,15,70,('#56636B','s','#56636B'),'波形摘要')
    key(fig,44,70,STYLES[0],'摘要 + EQTransformer 权重')
    key(fig,103,70,STYLES[1],'摘要 + PhaseNet 权重')
    label(fig,153.8,70,'档内均值',fontsize=7.65)
    x=152/W
    fig.add_artist(Line2D([x,x],[1-68.7/141,1-71.3/141],transform=fig.transFigure,color=INK,lw=1.25))
    ax=axes(fig,25,76,141,53)
    rows_y=([8.6,7.6,6.6],[5.25,4.25,3.25],[1.9,.9,-.1])
    ax.set(xlim=(1.55,11.75),ylim=(-.85,9.35),xticks=[2,3,4,5,6,7,8,9,10,11],
           yticks=[g[1] for g in rows_y],yticklabels=['设定 2%','设定 5%','设定 9%'])
    ax.tick_params(axis='y',length=0,pad=5,labelsize=8)
    ax.tick_params(axis='x',pad=2.3)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('预测降幅 / %',labelpad=2.1)
    for g,truth in enumerate(LEVELS):
        gy=rows_y[g]
        ax.plot([truth,truth],[gy[-1]-.45,gy[0]+.55],color=MUTED,ls=(0,(3,2)),lw=.83,zorder=0)
        for style,method,y in zip((('#56636B','s','#56636B'),*STYLES),('baseline',*ARCH),gy,strict=True):
            color,marker,fill=style
            vals=preds[method][:,g]
            # Offset only the visual row coordinate; all dot x values are the archived predictions.
            ys=pack(vals,ax,y,.89)
            assert np.max(np.abs(y-ys))<.46, (truth,method,y,ys)
            ax.plot(vals,ys,ls='none',marker=marker,mfc=fill,mec=color,ms=2.50,mew=.58,zorder=2)
            # The narrow dark tick sits immediately below the row, clear of its densest cluster.
            ax.vlines(vals.mean(),y-.44,y-.18,color=INK,lw=1.20,zorder=3)
    write(fig,'Fig5',out)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=HERE/'data')
    parser.add_argument('--out',type=Path,default=HERE.parent/'figures')
    args=parser.parse_args()
    configure()
    points,by_geometry,predictions=recompute(args.data)
    fig4(points,args.out)
    fig5(by_geometry,predictions,args.out)

