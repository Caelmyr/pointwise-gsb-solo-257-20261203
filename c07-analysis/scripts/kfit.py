#!/usr/bin/env python3
"""Exact-convention k-space fit of the two C07 markers.

Replicates the task generator's known synthesis conventions (same as SpinRaster
teaching._geometry): unit Gaussian sigma=0.77 at card positions, signed DFT
read-shift d = offset_hz / bandwidth_hz_per_pixel, ortho Fourier pair. Fits real
amplitudes directly to the stored complex receiver grid.
"""
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, '/opt/pointwise-env/site-packages')
sys.path.insert(0, '/workspace')

import numpy as np

from spinraster.fourier import forward
from spinraster.native import parse_capture

INPUT = Path('/workspace/data/bandwidth-insert-inputs')
N = 64
Y, X = np.indices((N, N), dtype=float)
SIGMA = 0.77


def point(col, row, spread=SIGMA):
    return np.exp(-((X - col) ** 2 + (Y - row) ** 2) / (2 * spread ** 2))


def read_shift(image, columns):
    spatial = np.fft.fftfreq(N)[None, :]
    return np.fft.ifft(np.fft.fft(image, axis=1) * np.exp(-2j * np.pi * spatial * columns), axis=1)


def vessel():
    return 0.27 * np.exp(-(((X - 32) / 21.) ** 6 + ((Y - 33) / 19.) ** 6))


def disk():
    return 0.024 * ((Y - 36) ** 2 + (X - 33) ** 2 <= 11).astype(float)


def kcol(img2d):
    return forward(img2d[None, None])[0, 0].ravel()


def complex_ls(K, cols):
    """Real-coefficient LS for complex target K with complex template columns."""
    y = np.concatenate([K.real.ravel(), K.imag.ravel()])
    D = np.stack([np.concatenate([c.real, c.imag]) for c in cols], axis=1)
    beta, *_ = np.linalg.lstsq(D, y, rcond=None)
    resid = y - D @ beta
    rms = float(np.sqrt((resid ** 2).mean()))
    return beta, rms


def main():
    files = {g: {'b60': f'c07-{g}-b60.zip', 'b180': f'c07-{g}-b180.zip'} for g in ('r14', 'r29')}
    out = {}
    Kl = {}
    for g, pair in files.items():
        for band, fn in pair.items():
            cap = parse_capture((INPUT / fn).read_bytes())
            K = cap.arrays['receive'][0, 0].astype(np.complex128)
            bw = 60.0 if band == 'b60' else 180.0
            dL = 150.0 / bw
            dR = -150.0 / bw
            mL = read_shift(point(27.5, 19.0), dL)
            mR = read_shift(point(32.5, 19.0), dR)
            Kbg = kcol(vessel() + disk())
            KL, KR = kcol(mL), kcol(mR)
            Kl[(g, band)] = K
            if band == 'b180':
                beta, rms = complex_ls(K, [Kbg, KL, KR])
                # also fit markers WITHOUT background column to see sensitivity
                beta_nb, rms_nb = complex_ls(K, [KL, KR])
                out[f'{g}-{band}'] = {'fit_with_background': {'bg_scale': float(beta[0]),
                                      'A_L': float(beta[1]), 'A_R': float(beta[2]),
                                      'residual_rms_complex_components': rms},
                                      'fit_markers_only': {'A_L': float(beta_nb[0]), 'A_R': float(beta_nb[1]),
                                                           'residual_rms': rms_nb}}
            else:
                M60 = read_shift(point(27.5, 19.0), dL)  # +2.5 px -> merged center (30,19)
                templates_equal = bool(np.array_equal(M60, read_shift(point(32.5, 19.0), dR)))
                KM = kcol(M60)
                beta, rms = complex_ls(K, [Kbg, KM])
                beta_nb, rms_nb = complex_ls(K, [KM])
                out[f'{g}-{band}'] = {'shifted_L_equals_shifted_R_template': templates_equal,
                                      'fit_with_background': {'bg_scale': float(beta[0]),
                                      'A_sum_both_markers': float(beta[1]), 'residual_rms': rms},
                                      'fit_marker_only': {'A_sum': float(beta_nb[0]), 'residual_rms': rms_nb}}

    # Difference of the two b180 recordings: cancels shared background AND shared noise
    K14 = Kl[('r14', 'b180')]
    K29 = Kl[('r29', 'b180')]
    bw = 180.0
    KL = kcol(read_shift(point(27.5, 19.0), 150.0 / bw))
    KR = kcol(read_shift(point(32.5, 19.0), -150.0 / bw))
    dK = K14 - K29
    beta_d, rms_d = complex_ls(dK, [KL, KR])
    out['difference_r14_minus_r29_b180'] = {'dA_L': float(beta_d[0]), 'dA_R': float(beta_d[1]),
                                             'residual_rms': rms_d,
                                             'implied_r14_from_r29_fit': None}
    # residual noise-field equality check after marker+bg fit
    def residual_K(g, band):
        fn = files[g][band]
        cap = parse_capture((INPUT / fn).read_bytes())
        K = cap.arrays['receive'][0, 0].astype(np.complex128)
        bw = 60.0 if band == 'b60' else 180.0
        mL = read_shift(point(27.5, 19.0), 150.0 / bw)
        mR = read_shift(point(32.5, 19.0), -150.0 / bw)
        cols = [kcol(vessel() + disk()), kcol(mL), kcol(mR)] if band == 'b180' else \
               [kcol(vessel() + disk()), kcol(read_shift(point(27.5, 19.0), 150.0 / bw))]
        y = np.concatenate([K.real.ravel(), K.imag.ravel()])
        D = np.stack([np.concatenate([c.real, c.imag]) for c in cols], axis=1)
        beta, *_ = np.linalg.lstsq(D, y, rcond=None)
        predicted = sum(b * c for b, c in zip(beta, cols)).reshape(N, N)
        return K - predicted

    r14res = residual_K('r14', 'b180')
    r29res = residual_K('r29', 'b180')
    out['noise_field_check_b180'] = {
        'residuals_array_equal': bool(np.array_equal(r14res, r29res)),
        'residual_max_abs_diff': float(np.abs(r14res - r29res).max()),
        'r14_residual_rms': float(np.sqrt(np.mean(np.abs(r14res) ** 2))),
        'r29_residual_rms': float(np.sqrt(np.mean(np.abs(r29res) ** 2)))}

    print(json.dumps(out, ensure_ascii=False, indent=2))
    (Path('/workspace/c07-analysis') / 'kspace-fit.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
