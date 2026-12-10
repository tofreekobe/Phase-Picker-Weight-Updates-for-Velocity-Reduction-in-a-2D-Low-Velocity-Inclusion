"""The four v1.1 numerical regression targets, re-evaluated under the physical clock."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from readouts import CAL, HERE, IDS, Y, R, Z, TR, TE, DRAW, axes, kernel, save

def main():
    with np.load(CAL/'features.npz') as f:
        xa=f['X_A_velocity_edges']
        xb=f['X_B_velocity_edges']
        t=f['T_A']
        tq=f['Tpick_A_velocity']
    with np.load(CAL/'physical.npz') as f:
        distance=np.linalg.norm(f['receiver_positions_km']-f['source_positions_km'][2],axis=1)
        ts=f['p_time_s'][:,2,:]-.75
    np.testing.assert_allclose(ts,t.reshape(144,4,12)[:,1,:]-.75,atol=1e-13,rtol=0)
    speed=1000*distance.sum()/ts.sum(axis=1)
    truth=np.column_stack((Y,[R[int(k[1])] for k in IDS],[Z[int(k[2])] for k in IDS],speed))
    assert np.all((speed<=6000.000001)&(speed>=6000*(1-Y/100)-1e-8))
    results=[]
    effects=[]
    for arch in ('eqtransformer','phasenet'):
        with np.load(HERE/f'{arch}_velocity.npz') as f:
            freeze=kernel(f['F_A'])
            weights=[kernel(f['P'][:,j]) for j in range(3)]
        x=kernel(xa);b=kernel(xb)
        methods={'XA':[x]*3,'TAq':[kernel(tq)]*3,'TA':[kernel(t)]*3,'XB+XA':[x+b]*3,
            'W':weights,'XA+W':[x+k for k in weights],'FA':[freeze]*3,
            'FA+W':[freeze+k for k in weights],'XB+W':[b+k for k in weights]}
        baseline=None
        for label,blocks in methods.items():
            allpred=[]
            for k in blocks:
                scores=axes(k)
                a=scores[TR]
                mu=truth[TR].mean(axis=0)
                beta=np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@(truth[TR]-mu))
                allpred.append(scores[TE]@beta+mu)
            pa=np.asarray(allpred)
            err=abs(pa-truth[TE]).mean(axis=0)
            if label=='XA':baseline=err
            mae=err.mean(axis=0)
            r2=1-((pa-truth[TE])**2).mean(axis=(0,1))/truth[TE].var(axis=0)
            for j,target in enumerate(('contrast_pp','radius_km','depth_km','path_speed_m_s')):
                results.append(dict(arch=arch,route=label,target=target,mae=mae[j],r2=r2[j]))
                if label=='XA+W':
                    diff=baseline[:,j]-err[:,j]
                    geom=diff.reshape(24,3).mean(axis=1)
                    lo,hi=np.quantile(geom[DRAW].mean(axis=1),[.025,.975])
                    effects.append(dict(arch=arch,target=target,delta=diff.mean(),lo=lo,hi=hi))
    save('auxiliary_targets',results,HERE/'results')
    save('auxiliary_effects',effects,HERE/'results')
    print(effects[:4])
if __name__=='__main__':main()

