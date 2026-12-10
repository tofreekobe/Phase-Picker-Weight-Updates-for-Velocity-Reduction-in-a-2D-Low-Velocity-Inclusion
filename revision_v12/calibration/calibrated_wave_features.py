"""Calibrated transparent controls from the archived 100 Hz Cartesian velocity traces.

Sample k is recorded at k/100 - 0.0025 seconds after simulation origin.
Input waveforms can have arbitrary leading record axes. No training data or
target is used by these single-medium summaries.
"""
import numpy as np
from scipy.signal import welch

FS = 100.0
VELOCITY_OFFSET_S = 0.0025
BANDS = ((1., 3.), (3., 8.), (8., 15.))

def reference_samples(times, offsets, clock="velocity"):
    shift = {"array": 0.0, "velocity": VELOCITY_OFFSET_S}[clock]
    return np.asarray(offsets, dtype=np.int32) + np.rint((np.asarray(times) + shift) * FS).astype(np.int32)

def band_power(frequencies, power, low, high, spectral="edges"):
    """Integrate the linear interpolation of density over both band limits."""
    f = np.asarray(frequencies, dtype=float)
    s = np.asarray(power, dtype=float)
    if not f[0] <= low < high <= f[-1]:
        raise ValueError("Requested band is outside the PSD support")
    inside = (f >= low) & (f <= high)
    if spectral == "grid":
        if inside.sum() < 2:
            raise ValueError("Fewer than two grid points")
        return np.trapezoid(s[..., inside], f[inside], axis=-1)
    if spectral != "edges":
        raise ValueError(f"Unknown spectral integration {spectral}")
    inside = (f > low) & (f < high)
    def endpoint(q):
        right = int(np.searchsorted(f, q))
        if f[right] == q:
            return s[..., right]
        alpha = (q-f[right-1]) / (f[right]-f[right-1])
        return (1-alpha)*s[..., right-1] + alpha*s[..., right]
    band_f = np.r_[low, f[inside], high]
    band_s = np.concatenate([endpoint(low)[..., None], s[..., inside], endpoint(high)[..., None]], axis=-1)
    return np.trapezoid(band_s, band_f, axis=-1)

def centered_window(waves, picks, start, stop):
    w = np.asarray(waves)
    if w.shape[-2] != 3 or w.shape[:-2] != np.shape(picks):
        raise ValueError("Provide three components and one reference sample per trace")
    p = np.asarray(picks).ravel()
    if np.any(p + start < 0) or np.any(p + stop > w.shape[-1]):
        raise ValueError("Reference window falls outside the record")
    index = p[:,None,None] + np.arange(start, stop)
    a = np.take_along_axis(w.reshape(-1, 3, w.shape[-1]), index, axis=-1).astype(float)
    return a - a.mean(-1, keepdims=True)

def normalized(waves, picks):
    a = centered_window(waves, picks, -200, 601)
    scale = np.sqrt((a*a).mean(axis=(1,2), keepdims=True))
    if not np.all(scale > 1e-30):
        raise ValueError("Aligned waveform has zero energy")
    return a / scale

def attributes(waves, picks, spectra=("edges",)):
    noise, p, post = [centered_window(waves, picks, i, j) for i,j in ((-200,-50),(-20,50),(50,400))]
    floor = lambda a: np.maximum(a, 1e-30)
    en, ep, et = [floor((a*a).mean((1,2))) for a in (noise, p, post)]
    psds, centers = [], []
    for a in (p, post):
        freq, density = welch(a, fs=FS, nperseg=min(256,a.shape[-1]), noverlap=min(128,a.shape[-1]//2),
                              detrend="constant", scaling="density", axis=-1)
        density = density.sum(axis=1)
        psds.append((freq, density))
        keep = (freq >= 1) & (freq <= 15)
        den = density[:,keep].sum(1)
        num = (density[:,keep] * freq[keep]).sum(1)
        centers.append(np.divide(num,den,out=np.full_like(num,np.nan),where=den>1e-30))
    eig = np.linalg.eigvalsh(p @ np.swapaxes(p,1,2) / p.shape[-1])
    rect = 1 - np.divide(eig[:,0]+eig[:,1], 2*eig[:,2], out=np.full_like(en,np.nan), where=eig[:,2]>1e-30)
    peak = (np.sqrt((p*p).sum(1)).argmax(-1)-20) / FS
    result = {}
    for s in spectra:
        energy = [np.log10(floor(band_power(f, d, lo, hi, s))) for f,d in psds for lo,hi in BANDS]
        result[s] = np.column_stack([np.log10(en), 10*np.log10(ep/en), np.log10(ep), 10*np.log10(et/ep),
                                    *energy, *centers, rect, peak])
    return result

def summarize(waves, picks, spectral="edges"):
    features = attributes(waves, picks, (spectral,))[spectral]
    return np.r_[np.nanmedian(features, axis=0), normalized(waves,picks).mean(0).ravel()]

