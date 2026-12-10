"""Retain the v1.3 study data and plotted marks, changing labels for the English edition."""
from pathlib import Path
import re,runpy,sys
import matplotlib as mpl
mpl.use('Agg')
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator,FixedFormatter

H=Path(__file__).resolve().parent
ART=H/'art'
(H/'en'/'figures').mkdir(parents=True,exist_ok=True)
LABELS={
'水平距离 / km':'Distance (km)','深度 / km':'Depth (km)','居中':'Centered','横移':'Shifted',
'Z 速度':'Z velocity','邻窗':'Adjacent','候选窗':'Candidate','相对量化 P 参考的时间 / s':'Time from sampled P reference (s)',
'施加增量':'Increment','居中与横移的低速体':'Centered and shifted inclusions','A 组震源':'A sources','B 组震源':'B sources','接收器':'Receivers',
'同批记录的降幅估计':'Readouts from the same traces','每个介质各取 48 道 A 组记录及 P 参考':'48 A traces with P references per medium',
'波形摘要':'Summary only','按 P 对齐叠加，汇总逐道属性':'P stack and median attributes','微调权重':'Updates','从家族父本微调 60 步':'60 steps from a common parent',
'比较':'Task','参照输入':'Baseline','比较输入':'Candidate','同一批 A':'Within A','跨震源':'Across sets',
'居中库拟合':'Fit: centered','横移库检验':'Test: shifted','72 个介质 · 八维读出':'72 media · 8 PCs','72 个 · 系数固定':'72 media · fixed fit',
'同路径的双向局部替换':'Matched-path swaps','原始 Z 速度（mm/s）':'Raw Z velocity (mm/s)','5% 宿主':'5% host','9% 供体':'9% donor',
'换入 5% 宿主的增量（mm/s）':'Increment in 5% host (mm/s)','每次替换 A 组 8 道，重新微调':'Swap windows in 8 A traces; refit.',
'比较冻结权重读出向供体的移动量':'Compare signed weight-only readouts.','B 组 48 道始终保留宿主记录':'Retain all 48 host B traces.',
'半径 / km':'Radius (km)','圆心深度 / km':'Depth (km)','所选样点时刻减去 P 参考 / ms':'Sample time minus P reference (ms)',
'累计比例 / %':'Cumulative fraction (%)','原索引':'Original','校准索引':'Calibrated','时差的绝对偏差 / ms':'Absolute difference (ms)',
'零延迟 · 居中':'Zero · centered','零延迟 · 横移':'Zero · shifted','非零延迟 · 居中':'Nonzero · centered','非零延迟 · 横移':'Nonzero · shifted',
'中位数':'Median','95%分位数':'95th percentile','居中模型':'Centered','横移模型':'Shifted','11/24 组全道重合':'11/24 all identical','9/24 组全道重合':'9/24 all identical',
'格内计数为 5% 与 9% 降幅之间参考样点不同的源检对数，每格共 96 对。':'Cells count paths with different reference indices at 5% and 9% reduction (96 paths per cell).',
'速度样点的量化误差':'Velocity-sample timing error','阈值初动与几何时差':'Threshold onset vs. geometric delay',
'相对 P 参考时刻 / s':'Time from P reference (s)','速度 / (mm/s)':'Velocity (mm/s)','P 参考':'P ref.','S 参考':'S ref.',
'北向速度 N':'Northward velocity, N','向上速度 Z':'Upward velocity, Z','两分量的速度差':'Velocity differences','S 参考附近的速度差':'Differences near the S reference',
'降幅 5%':'5% reduction','降幅 9%':'9% reduction','P 属性窗':'P window',
'MAE 减少量 / 百分点':'Reduction in MAE (pp)','物理时钟 · 补足端点':'Physical · band edges','物理时钟 · 带内格点':'Physical · in-band bins',
'数组时钟 · 补足端点':'Array · band edges','数组时钟 · 带内格点':'Array · in-band bins','均值 0.0836':'Mean 0.0836','均值 0.0203':'Mean 0.0203',
'内部尺度 0.30':'Reference 0.30','A 组波形摘要':'A-set summary','摘要与量化时刻':'Summary + times','冻结网络特征':'Frozen features','有序逐道波形':'Ordered traces','逐道属性与时刻':'Trace attributes + times',
'B 摘要固定，A 摘要换为权重':'B fixed: A summary vs. A weights','A 组波形摘要的四种校准组合':'Timing and band integration','固定校准定义，改变观测参照':'Alternative waveform baselines',
'横线为 95% 几何重抽区间':'Bars: 95% geometry-bootstrap intervals',
'预测降幅 / %':'Predicted reduction (%)','设定 2%':'True 2%','设定 5%':'True 5%','设定 9%':'True 9%',
'16/24 组改善':'16/24 improved','18/24 组改善':'18/24 improved','每档降幅的逐几何预测':'Predictions across geometries','摘要 + EQTransformer 权重':'Summary + EQTransformer weights','摘要 + PhaseNet 权重':'Summary + PhaseNet weights','档内均值':'Mean',
'有符号差 / 百分点':'Signed contrast (pp)','候选 − 邻窗':'Candidate − adjacent','候选 − 异道':'Candidate − other path','固定归一化，候选 − 邻窗':'Fixed norm.: cand. − adj.',
'候选 − 自换':'Candidate − self','邻窗 − 宿主':'Adjacent − host','异道 − 宿主':'Other path − host','自换 − 宿主':'Self − host','原始窗内扰动的二范数比':'Raw perturbation norm ratio',
'换窗后仅权重估计向供体的移动':'Signed weight-only changes','选道内的实际扰动量':'Perturbation magnitude',
'预定比较  +0.02154  [0.00022, 0.04416]  个百分点':'Primary: +0.02154 [0.00022, 0.04416] pp',
'整套自然记录换为供体  +0.159  [0.078, 0.241]  个百分点':'Whole donor: +0.159 [0.078, 0.241] pp',
'— 候选 / 邻窗':'— Cand. / adj.','┄ 异道 / 候选':'┄ Other / cand.','768个配对选道观测；比值1表示等范数。':'768 paired observations; equal norms at 1.',
'逐几何的候选减邻窗效应':'Candidate minus adjacent','● 9%供体':'● 9% donor','◇ 5%供体':'◇ 5% donor',
'右列为横移侧和两方向均值':'Side and two-direction mean at right','侧 / 均值':'Mean',
'向供体移动的有符号差 / 百分点':'Contrast signed by transfer direction (pp)'}
LABELS.update({
    '比较按供、宿主降幅定向的预测差':'Compare donor-signed readouts.',
    '各自的冻结特征':'Family-specific frozen features',
    '共同冻结 PhaseNet':'Common frozen PhaseNet',
    '仅权重预测的定向差':'Signed weight-only contrasts',
    '候选 − 邻窗（4千次）':'Candidate − adjacent (4k)',
    '候选 − 邻窗（20万次）':'Candidate − adjacent (200k)',
    '按供、宿主降幅定向的预测差 / 百分点':'Contrast signed by transfer direction (pp)'})
def translate(t):
    if t.startswith('区间下限：'):
        values=re.findall(r'[+−-][0-9]+[.][0-9]+',t)
        return f'Lower CI: {values[0]} (4k); {values[1]} (200k)'
    if t in LABELS:return LABELS[t]
    if re.match(r'^[左右] ',t):return t.replace('左','L').replace('右','R')
    if t.startswith('圆心深度 '):return t.replace('圆心深度','Depth')
    if re.search('[\u4e00-\u9fff]',t):raise ValueError(t)
    return t.replace('，',', ')
orig=Figure.savefig
def english(fig,fname,*a,**kw):
    if not getattr(fig,'_english',False):
        fig.canvas.draw()
        for ax in fig.axes:
            for axis in (ax.xaxis,ax.yaxis):
                ticks=axis.get_ticklocs(); labels=[x.get_text() for x in axis.get_ticklabels()]
                if len(ticks)==len(labels) and any(re.search('[\u4e00-\u9fff]',t) for t in labels):
                    axis.set_major_locator(FixedLocator(ticks))
                    axis.set_major_formatter(FixedFormatter([translate(t) for t in labels]))
        for tx in fig.findobj(Text):
            t=tx.get_text()
            if t=='波形摘要' and Path(fname).stem=='Fig1':tx.set_text('Summary')
            else:tx.set_text(translate(t))
            tx.set_fontfamily('DejaVu Sans')
        fig._english=True
    return orig(fig,H/'en'/'figures'/Path(fname).name,*a,**kw)
Figure.savefig=english
for script in ['fig1.py','fig23.py','fig45.py','fig6.py']:
    sys.argv=[str(ART/script)]
    sys.path.insert(0,str(ART))
    runpy.run_path(str(ART/script),run_name='__main__')
