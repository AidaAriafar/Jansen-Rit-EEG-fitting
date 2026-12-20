"""Run directly for a noise control. Import alpha_fc for both EEG streams.
Input: one continuous clean segment, channels x time, at the same sample rate
and reference for both streams. Do not concatenate across rejected intervals.
"""

import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert


def analytic_alpha(x, fs, trim_seconds=1.0):
    x = np.asarray(x, dtype=float)
    trim = int(round(trim_seconds * fs))
    if x.ndim != 2 or not np.isfinite(x).all() or trim < 0:
        raise ValueError("Check input shape, finite samples and trim.")
    if x.shape[1] < 2 * trim + 2 * fs:
        raise ValueError("Provide at least 2 s plus edge margins.")
    sos = butter(4, [8, 13], fs=fs, btype="bandpass", output="sos")
    analytic = hilbert(sosfiltfilt(sos, x, axis=-1), axis=-1)
    return analytic[:, trim:-trim] if trim else analytic


def envelope_matrix(z, *, legacy=False):
    """Signed pairwise orthogonalized amplitude-envelope correlations.
    legacy=True reproduces the empirical notebook formula for diagnosis only.
    """
    amplitude = np.abs(z)
    if np.any(amplitude.std(axis=1) == 0):
        raise ValueError("Constant envelope")
    directed = np.eye(len(z))
    for i, ref in enumerate(z):
        product = np.imag(z * ref.conj())
        if legacy:
            beta = product / np.var(amplitude[i])
            projected = np.abs(np.imag(z - beta * ref))
        else:
            denominator = np.maximum(amplitude[i], np.finfo(float).tiny)
            projected = np.abs(product / denominator)
        projected[i] = amplitude[i]
        centered = projected - projected.mean(axis=1, keepdims=True)
        reference = centered[i]
        norms = np.linalg.norm(centered, axis=1)
        if np.any(norms == 0):
            raise ValueError("Degenerate orthogonal projection")
        directed[i] = (centered @ reference) / (norms * norms[i])
    return (directed + directed.T) / 2


def alpha_fc(x, fs):
    return envelope_matrix(analytic_alpha(x, fs))


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    edges = np.triu_indices(26, 1)
    for trial in range(3):
        data = rng.normal(size=(26, 14500)) * 1e-6
        z = analytic_alpha(data, 250, trim_seconds=0)
        old = envelope_matrix(z, legacy=True)[edges]
        new = envelope_matrix(z)[edges]
        print(
            f"Trial {trial+1}: empirical formula={old.mean():.5f}, "
            f"shared formula={new.mean():.5f}"
        )
