"""Descriptive B-transfer responses; each geometry contributes equally."""
from pathlib import Path
import csv
import numpy as np
from collections import defaultdict

def summarize(input_rows,directory,write):
    keys=('curve_mean_abs','abs_peak_shift_s','abs_peak_error_change_s','near_p_delta','absolute_near_p_delta',
          'peak_changed_fraction')
    d=defaultdict(list)
    for row in input_rows:
        v=tuple([row['curve_mean_abs'],abs(row['peak_shift_s']),row['abs_peak_error_change_s'],row['near_p_delta'],
                 abs(row['near_p_delta']),float(row['peak_shift_s']!=0)])
        d[row['geometry'],row['center_x_km'],row['arm']].append(v)
    gs=sorted({(g,side) for g,side,arm in d})
    sides=np.array([s for _,s in gs])
    rng=np.random.default_rng(20261209)
    sample=np.column_stack([rng.choice(np.flatnonzero(sides==s),(4000,int((sides==s).sum()))) for s in np.unique(sides)])
    ge=[];out=[]
    for name,a,b in [('S_vs_host','s','host'),('adj_vs_host','adj','host'),('wrong_vs_host','wrong','host'),
                     ('natural_vs_host','natural','host'),('S_minus_adj','s','adj'),('S_minus_wrong','s','wrong'),
                     ('fixed_S_minus_fixed_adj','fixed_s','fixed_adj')]:
        x=np.array([np.mean(d[g,s,a],0)-np.mean(d[g,s,b],0) for g,s in gs])
        ci=np.quantile(x[sample].mean(1),[.025,.975],axis=0)
        for j,key in enumerate(keys):
            out.append(dict(comparison=name,metric=key,n_geometry=len(gs),mean=float(x[:,j].mean()),
                            geometry_lo=float(ci[0,j]),geometry_hi=float(ci[1,j])))
            ge.extend(dict(comparison=name,metric=key,geometry=g,center_x_km=s,value=x[i,j]) for i,(g,s) in enumerate(gs))
    write(directory/'b_effects.csv',out)
    write(directory/'b_geometry.csv',ge)

