"""Draw the paired-window intervention from audited, frozen weight-only readouts."""
from pathlib import Path
import json
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np

ROOT=Path(__file__).resolve().parent
INK='#202B33'
GRAY='#59656C'
TEAL='#126C71'
RUST='#A54F2D'
LINE='#A5AFB2'
W,H=170,127
DATA=json.loads((ROOT/'data/fig6.json').read_text(encoding='utf-8-sig'))

def configure():
    for name in ('msyh.ttc','msyhbd.ttc'):
        p=Path('C:/Windows/Fonts')/name
        if p.exists():font_manager.fontManager.addfont(p)
    available={x.name for x in font_manager.fontManager.ttflist}
    font=next(x for x in ('Microsoft YaHei','Noto Sans CJK SC','Source Han Sans SC','SimHei') if x in available)
    mpl.rcParams.update({'font.family':[font,'DejaVu Sans'],'font.size':8,
        'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.55,
        'axes.edgecolor':LINE,'xtick.major.width':.6,'ytick.major.width':.6,
        'xtick.major.size':2.5,'ytick.major.size':2.5,'axes.unicode_minus':True,
        'svg.fonttype':'none','svg.hashsalt':'paired-window-13','pdf.fonttype':42,'ps.fonttype':42})

def draw():
    configure()
    fig=plt.figure(figsize=(W/25.4,H/25.4),facecolor='white')
    def note(x,y,t,**kw):
        return fig.text(x/W,1-y/H,t,ha='left',va='center',**kw)
    def title(x,y,k,t):
        note(x,y,k,weight='bold',size=10.2)
        note(x+5.4,y,t,weight='bold',size=9.2)
    def axes(x,y,w,h):
        return fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])

    title(2,4,'a','仅权重预测的定向差')
    title(103,4,'b','选道内的实际扰动量')
    primary,lower,upper=DATA['intervals']['S_minus_adj']
    ordered=sorted(DATA['geometries'],key=lambda r:r['geometry'])
    values=np.array([r['mean'] for r in ordered]);side=np.array([r['center_x_km'] for r in ordered])
    def interval(n):
        rng=np.random.default_rng(20261209)
        draws=np.column_stack([rng.choice(np.flatnonzero(side==s),(n,12)) for s in (10,14)])
        return np.quantile(values[draws].mean(axis=1),[.025,.975])
    np.testing.assert_allclose(interval(4000),[lower,upper],atol=1e-12,rtol=0)
    lo_large,hi_large=interval(200000)
    large=(primary,lo_large,hi_large)
    limit_note=f'区间下限：4千次 {lower:+.5f}，20万次 {lo_large:+.5f}'
    note(3,10,limit_note,size=7.8,color=TEAL)
    keys=['S_minus_adj','large','S_minus_wrong','fixed_S_minus_fixed_adj',
          'S_minus_self','adj_minus_host','wrong_minus_host','self_minus_host']
    labels=['候选 − 邻窗（4千次）','候选 − 邻窗（20万次）','候选 − 异道','固定归一化，候选 − 邻窗',
            '候选 − 自换','邻窗 − 宿主','异道 − 宿主','自换 − 宿主']
    yvals=[7.3,6.3,5.3,4.3,2.95,1.95,.95,-.05]
    a=axes(45.6,14,47.4,38)
    a.set(xlim=(-.041,.05),ylim=(-.55,7.85),yticks=yvals,yticklabels=labels,
          xticks=[-.03,0,.03],xlabel='有符号差 / 百分点')
    a.axvline(0,color=GRAY,linewidth=.7,ls=(0,(2,2)),zorder=0)
    a.tick_params(axis='y',length=0,pad=4,labelsize=7.9)
    a.spines['left'].set_visible(False)
    for i,(k,y) in enumerate(zip(keys,yvals)):
        mean,lo,hi=large if k=='large' else DATA['intervals'][k]
        co=TEAL if i<2 else GRAY
        a.errorbar(mean,y,xerr=[[mean-lo],[hi-mean]],fmt='D' if i<2 else 'o',
                   ms=4 if i==0 else 3.4,mfc=co if i==0 else 'white',mec=co,
                   color=co,elinewidth=1.25 if i==0 else .9,mew=.85,capsize=2.3)
    natural=DATA['intervals']['natural_minus_host']
    note(3,64,'整套自然记录换为供体  '+f'{natural[0]:+.3f}  [{natural[1]:.3f}, {natural[2]:.3f}]  个百分点',size=7.9)

    b=axes(116,16,50,33)
    for key,color,ls in [('raw_l2_ratio_s_adj',TEAL,'-'),('raw_l2_ratio_wrong_s',RUST,(0,(3,1.8)))]:
        v=np.sort(DATA[key])
        b.step(np.r_[v[0],v],np.arange(len(v)+1)*100/len(v),where='post',lw=1.3,c=color,ls=ls)
    b.set(xscale='log',xlim=(.014,25000),ylim=(-2,103),yticks=[0,50,100],
          ylabel='累计比例 / %',xlabel='原始窗内扰动的二范数比')
    b.set_xticks([.1,1,10,100,1000],['0.1','1','10','100','1000'])
    b.xaxis.set_minor_locator(NullLocator())
    b.tick_params(axis='x',labelsize=7.6)
    b.axhline(50,color=LINE,ls=':',lw=.65,zorder=-1)
    med=DATA['dose_q10_q50_q90'][1]
    b.plot(med,50,'o',ms=3.5,c=TEAL)
    b.annotate(f'{med:.2f}',(med,50),(8,-3),textcoords='offset points',color=TEAL,va='top',fontsize=7.7)
    note(106,10,'— 候选 / 邻窗',color=TEAL,size=7.9)
    note(136,10,'┄ 异道 / 候选',color=RUST,size=7.9)
    note(104,64,f"{DATA['dose_paths']}个配对选道观测；比值1表示等范数。",size=7.8)

    title(2,74,'c','逐几何的候选减邻窗效应')
    note(60,74,'● 9%供体',color=TEAL,size=8.0)
    note(83,74,'◇ 5%供体',color=GRAY,size=8.0)
    note(105,74,'右列为横移侧和两方向均值',size=7.9)
    geos=DATA['geometries']
    depths=sorted({v['depth_km'] for v in geos})
    radii=sorted({v['radius_km'] for v in geos})
    for j,depth in enumerate(depths):
        x=12+39.5*j
        ax=axes(x,84,23.5,28.8)
        note(x,80.4,f'圆心深度 {depth:g} km',size=8.1,weight='bold')
        note(x+26,80.4,'侧 / 均值',size=7.4,color=GRAY)
        ax.set(xlim=(-.2,.275),ylim=(-.5,5.5),xticks=[-.15,0,.15],yticks=range(6))
        ax.set_xticklabels(['−.15','0','.15'])
        ax.set_yticklabels([f'{v:g}' for v in radii[::-1]] if j==0 else [])
        ax.tick_params(axis='x',labelsize=7.3,pad=2)
        ax.tick_params(axis='y',length=0,pad=2,labelsize=7.8)
        ax.spines['left'].set_visible(False)
        ax.axvline(0,color=GRAY,linewidth=.7,ls=(0,(2,2)),zorder=0)
        if j==0:ax.set_ylabel('半径 / km',labelpad=2,fontsize=7.8)
        for i,r in enumerate(radii):
            item=next(v for v in geos if v['depth_km']==depth and v['radius_km']==r)
            nine,five=item['toward9'],item['toward5']
            y=5-i
            ax.plot([nine,five],[y,y],lw=.65,color=LINE,zorder=1)
            ax.plot(nine,y,marker='o',ms=3.7,markeredgewidth=.5,mec=TEAL,mfc=TEAL,zorder=2)
            ax.plot(five,y,marker='D',ms=3.7,markeredgewidth=.8,mec=GRAY,mfc='none',zorder=3)
            val=item['mean']
            valtxt=(f'{val:+.3f}' if abs(val)<.005 else f'{val:+.2f}').replace('-','−')
            side='左' if item['center_x_km']==10 else '右'
            ax.text(1.08,y,side+' '+valtxt,transform=ax.get_yaxis_transform(),va='center',fontsize=7.55,clip_on=False)
    fig.text(.54,.035,'按供、宿主降幅定向的预测差 / 百分点',ha='center',va='center',size=8.2)
    out=ROOT.parent/'figures'
    out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/'Fig6.pdf',metadata={'CreationDate':None})
    fig.savefig(out/'Fig6.svg',metadata={'Date':None})
    fig.savefig(out/'Fig6.png',dpi=600)
    plt.close(fig)

if __name__=='__main__':
    draw()
