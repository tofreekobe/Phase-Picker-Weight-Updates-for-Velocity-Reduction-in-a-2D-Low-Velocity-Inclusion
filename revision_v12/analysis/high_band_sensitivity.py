"""Descriptive sensitivity prompted by the noise-to-signal audit. Input work only."""
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from readouts import HERE, CAL, TR, TE, kernel, fit, paired, save

def main():
    with np.load(CAL/'features.npz') as f:
        x=f['X_A_velocity_edges']
    assert x.shape==(144,2417)
    # Four broadband attributes, then P and late band log-powers in ascending bands.
    # Remove only the last band in each window. No filtering of the raw waveforms.
    keep=np.ones(x.shape[1],dtype=bool)
    keep[[6,9]]=False
    data=[]
    for arch in ('eqtransformer','phasenet'):
        with np.load(HERE/f'{arch}_velocity.npz') as f:
            w=[kernel(f['P'][:,j]) for j in range(3)]
        for label,mask in [('all',np.ones_like(keep)),('omit_two_8_15_logpower_columns',keep)]:
            kx=kernel(x[:,mask])
            cand=np.stack([fit(kx+k)[TE] for k in w])
            data.append(dict(arch=arch,scope=label,**paired(fit(kx)[TE][None,:],cand)))
    save('spectral_column_sensitivity',data,HERE/'results')
if __name__=='__main__':
    main()


