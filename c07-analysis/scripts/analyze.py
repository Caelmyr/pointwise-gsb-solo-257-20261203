#!/usr/bin/env python3
"""C07 bandwidth attribution + gel gain-corrected retention analysis.

Uses SpinRaster's own native parser and default Cartesian reconstruction so the
numbers match what the workbench reproduces. Writes a JSON receipt and prints a
human-readable summary. Run with: python3 -I analyze.py
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, '/opt/pointwise-env/site-packages')
sys.path.insert(0, '/workspace')

import numpy as np
from scipy.optimize import least_squares

from spinraster.native import parse_capture
from spinraster.fourier import image
from spinraster import quality

INPUT = Path('/workspace/data/bandwidth-insert-inputs')
OUT = Path('/workspace/c07-analysis')
OUT.mkdir(parents=True, exist_ok=True)

SIGMA = 0.77
MARKERS = {'L': (27.5, 19.0, +150.0), 'R': (32.5, 19.0, -150.0)}
FIT_RC = (14, 25, 24, 37)  # rows [14,25), cols [24,37) per work card


def sha_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(name):
    raw = (INPUT / name).read_bytes()
    return parse_capture(raw), raw


def gauss2d(X, Y, cx, cy, sigma=SIGMA):
    return np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sigma ** 2))


def fit_markers(complex_img, bw, *, window=FIT_RC, free_centers=False):
    """Plane background + signed-offset Gaussian markers on the local window.

    Fits the positive-phase real component (card: positive receive component is
    co-signed with the signal). Returns amplitudes in reconstructed receiver units.
    """
    r0, r1, c0, c1 = window
    H, W = complex_img.shape
    Y, X = np.mgrid[0:H, 0:W]
    xw = X[r0:r1, c0:c1].astype(float)
    yw = Y[r0:r1, c0:c1].astype(float)
    z = complex_img[r0:r1, c0:c1].real
    zvec = z.ravel()
    n = zvec.size

    pred = {k: (mx + df / bw, my) for k, (mx, my, df) in MARKERS.items()}

    def templates(centers):
        cols = [np.ones_like(xw).ravel(), xw.ravel(), yw.ravel()]
        for (cx, cy) in centers:
            cols.append(gauss2d(xw, yw, cx, cy).ravel())
        return np.stack(cols, axis=1)  # params: b0,bx,by,A...

    fixed_centers = [pred['L'], pred['R']]
    D = templates(fixed_centers)
    beta, res, rank, sv = np.linalg.lstsq(D, zvec, rcond=None)
    resid = zvec - D @ beta
    dof = max(n - int(rank), 1)
    sigma2 = float((resid ** 2).sum()) / dof
    gram = D.T @ D
    cov = sigma2 * np.linalg.pinv(gram)
    se = np.sqrt(np.diag(cov))
    identifiable = int(rank) == D.shape[1]
    out = {
        'design_full_rank': identifiable,
        'design_matrix_rank': int(rank),
        'bandwidth_hz_per_pixel': bw,
        'window_rc': [r0, r1, c0, c1],
        'predicted_apparent_centers_mm': {k: [round(v[0], 4), v[1]] for k, v in pred.items()},
        'ols_coeffs': {'plane_b0': float(beta[0]), 'plane_dx': float(beta[1]), 'plane_dy': float(beta[2]),
                       'A_L': float(beta[3]), 'A_R': float(beta[4])},
        'ols_se': {'A_L': float(se[3]), 'A_R': float(se[4]),
                   'plane_b0': float(se[0]), 'plane_dx': float(se[1]), 'plane_dy': float(se[2])},
        'residual_rms_real_units': float(np.sqrt((resid ** 2).mean())),
        'fit_sigma2': sigma2,
        'design_condition': float(sv[0] / sv[-1]) if sv[-1] > 0 else None,
        'A_L_over_A_R': float(beta[3] / beta[4]) if abs(beta[4]) > 1e-9 else None,
        'non_identifiability_note': None if identifiable else
        'b60 signed shifts coincide at one center: L and R Gaussian columns are identical; only A_L+A_R is constrained',
    }

    # Nonlinear refinement with free centers (amplitudes + plane linear at each eval)
    if free_centers:
        p0 = np.array([pred['L'][0], pred['L'][1], pred['R'][0], pred['R'][1]])

        def resid_fun(p):
            centers = [(p[0], p[1]), (p[2], p[3])]
            Dn = templates(centers)
            b, *_ = np.linalg.lstsq(Dn, zvec, rcond=None)
            return zvec - Dn @ b

        ls = least_squares(resid_fun, p0, bounds=([20, 15, 26, 15], [36, 23, 40, 23]),
                           xtol=1e-12, ftol=1e-12, gtol=1e-12)
        centers = [(float(ls.x[0]), float(ls.x[1])), (float(ls.x[2]), float(ls.x[3]))]
        Dn = templates(centers)
        b, *_ = np.linalg.lstsq(Dn, zvec, rcond=None)
        out['free_center_fit'] = {
            'centers_mm': {'L': [round(centers[0][0], 4), round(centers[0][1], 4)],
                           'R': [round(centers[1][0], 4), round(centers[1][1], 4)]},
            'A_L': float(b[3]), 'A_R': float(b[4]),
            'residual_rms': float(np.sqrt(np.mean(resid_fun(ls.x) ** 2))),
            'cost': float(ls.cost),
        }
    return out


def fit_single_cluster(complex_img, bw, window=FIT_RC):
    """b60 regime: L and R shifted centers coincide at x=30 -> one merged bump."""
    r0, r1, c0, c1 = window
    H, W = complex_img.shape
    Y, X = np.mgrid[0:H, 0:W]
    xw = X[r0:r1, c0:c1].astype(float)
    yw = Y[r0:r1, c0:c1].astype(float)
    z = complex_img[r0:r1, c0:c1].real.ravel()
    cx = MARKERS['L'][0] + MARKERS['L'][2] / bw  # == 30 for b60; R gives same
    cy = 19.0
    D = np.stack([np.ones_like(xw).ravel(), xw.ravel(), yw.ravel(),
                  gauss2d(xw, yw, cx, cy).ravel()], axis=1)
    beta, *_ = np.linalg.lstsq(D, z, rcond=None)
    resid = z - D @ beta
    dof = max(z.size - 4, 1)
    cov = (resid ** 2).sum() / dof * np.linalg.inv(D.T @ D)
    se = np.sqrt(np.diag(cov))
    return {'merged_center_mm': [cx, cy], 'A_sum': float(beta[3]), 'A_sum_se': float(se[3]),
            'plane': [float(beta[0]), float(beta[1]), float(beta[2])],
            'residual_rms': float(np.sqrt((resid ** 2).mean()))}


def region_mean(mag, rows, cols):
    return float(mag[rows[0]:rows[1], cols[0]:cols[1]].mean())


def region_stats(mag, rows, cols):
    sub = mag[rows[0]:rows[1], cols[0]:cols[1]]
    return {'mean': float(sub.mean()), 'std_ddof1': float(sub.std(ddof=1)), 'n': int(sub.size),
            'support': int(np.ones_like(sub, bool).sum())}


def roi_slices(roi):
    (r0, r1), (c0, c1) = roi
    return slice(r0, r1), slice(c0, c1)


def gel_retention(cap):
    """Exact work-card ratio-of-ratios with gel/reference/blank magnitude means."""
    G_ROI = ((34, 39), (31, 36))
    R_ROI = ((24, 29), (39, 44))
    B_ROI = ((30, 35), (39, 44))
    echoes = cap.arrays['echo_seconds']
    rows = []
    for e, t in enumerate(echoes):
        view = image(cap, {'echo': e})
        mag = view.magnitude
        g = region_stats(mag, *G_ROI)
        r = region_stats(mag, *R_ROI)
        b = region_stats(mag, *B_ROI)
        gs = roi_slices(G_ROI)
        rs = roi_slices(R_ROI)
        bs = roi_slices(B_ROI)
        net_g = g['mean'] - b['mean']
        net_r = r['mean'] - b['mean']
        rows.append({'echo_index': e, 'echo_seconds': float(t),
                     'gel': g, 'reference': r, 'blank': b,
                     'net_gel_mean': net_g, 'net_reference_mean': net_r,
                     'gel_over_reference_net_ratio': net_g / net_r if net_r > 0 else None,
                     'reference_positive': bool(net_r > 0),
                     'support_counts': {'gel': int(view.signal_support[gs].sum()),
                                        'reference': int(view.signal_support[rs].sum()),
                                        'blank': int(view.signal_support[bs].sum())}})
    result = {'echoes': rows}
    if len(rows) == 2 and abs(rows[0]['echo_seconds'] - 0.01) < 1e-9 and abs(rows[1]['echo_seconds'] - 0.053) < 1e-9:
        q10 = rows[0]['gel_over_reference_net_ratio']
        q53 = rows[1]['gel_over_reference_net_ratio']
        result['retention_corrected_53_over_10'] = q53 / q10
        result['raw_gel_amplitude_ratio_53_over_10'] = rows[1]['gel']['mean'] / rows[0]['gel']['mean']
        result['reference_gain_ratio_53_over_10'] = rows[1]['net_reference_mean'] / rows[0]['net_reference_mean']
        result['blank_mean_ratio_53_over_10'] = rows[1]['blank']['mean'] / rows[0]['blank']['mean']
    return result


def cnr_card(cap, echo=0):
    rep = quality.local_contrast(cap, {'echo': echo})
    return {'cnr': rep.repeatable_units, 'difference': rep.difference,
            'target': rep.report['actual_target'], 'background': rep.report['actual_separate_background']}


def main():
    names = ['c07-r14-b60.zip', 'c07-r14-b180.zip', 'c07-r29-b60.zip', 'c07-r29-b180.zip',
             'gel-s17.zip', 'gel-s26.zip', 'gel-s41.zip']
    data = {}
    caps = {}
    for name in names:
        cap, raw = load(name)
        caps[name] = cap
        data[name] = {'zip_sha256': hashlib.sha256(raw).hexdigest(), 'source_id': cap.id,
                      'visit_header': cap.visit, 'title': cap.title,
                      'bandwidth': cap.prescription.readout_bandwidth_hz_per_pixel,
                      'shape': list(cap.arrays['receive'].shape),
                      'echo_seconds': cap.arrays['echo_seconds'].tolist(),
                      'receive_npy_sha256': None}

    # ---- identity checks on raw stored NPY payloads inside zips ----
    import zipfile
    npy_sha = {}
    for name in names:
        with zipfile.ZipFile(INPUT / name) as z:
            payload = z.read('original/receive.npy')
            npy_sha[name] = hashlib.sha256(payload).hexdigest()
    for name in names:
        data[name]['receive_npy_sha256'] = npy_sha[name]

    identity = {
        'r14_b60_vs_r29_b60_receive_npy_identical': npy_sha['c07-r14-b60.zip'] == npy_sha['c07-r29-b60.zip'],
        'r14_b180_vs_r29_b180_receive_npy_identical': npy_sha['c07-r14-b180.zip'] == npy_sha['c07-r29-b180.zip'],
        's17_vs_s26_echo0_slice_identical': bool(np.array_equal(
            caps['gel-s17.zip'].arrays['receive'][0], caps['gel-s26.zip'].arrays['receive'][0])),
        's41_receive_equals_s17_echo0': bool(np.array_equal(
            caps['gel-s41.zip'].arrays['receive'][0], caps['gel-s17.zip'].arrays['receive'][0])),
        's17_echo1_vs_s26_echo1_identical': bool(np.array_equal(
            caps['gel-s17.zip'].arrays['receive'][1], caps['gel-s26.zip'].arrays['receive'][1])),
    }

    # ---- C07 marker fits + CNR per capture ----
    c07 = {}
    for name in names[:4]:
        cap = caps[name]
        bw = cap.prescription.readout_bandwidth_hz_per_pixel
        view = image(cap, {})
        fit = fit_markers(view.complex_image, bw, free_centers=(bw == 180.0))
        single = fit_single_cluster(view.complex_image, bw) if bw == 60.0 else None
        cnr = cnr_card(cap, 0)
        c07[name] = {'fit': fit, 'single_cluster_b60': single, 'cnr_default': cnr,
                     'recon_max_magnitude': float(view.magnitude.max())}

    # ---- joint per-group fit sharing A_L,A_R across the two bands ----
    joint = {}
    for group, b60name, b180name in [('r14', 'c07-r14-b60.zip', 'c07-r14-b180.zip'),
                                     ('r29', 'c07-r29-b60.zip', 'c07-r29-b180.zip')]:
        series = []
        for nm, bw in [(b60name, 60.0), (b180name, 180.0)]:
            cap = caps[nm]
            ci = image(cap, {}).complex_image
            r0, r1, c0, c1 = FIT_RC
            H, W = ci.shape
            Y, X = np.mgrid[0:H, 0:W]
            xw = X[r0:r1, c0:c1].astype(float).ravel()
            yw = Y[r0:r1, c0:c1].astype(float).ravel()
            z = ci[r0:r1, c0:c1].real.ravel()
            pred = {k: (m[0] + m[2] / bw, m[1]) for k, m in MARKERS.items()}
            if bw == 60.0:
                # columns: plane(3) + merged bump (both markers coincide) -> one shared sum column
                D = np.stack([np.ones_like(xw), xw, yw, gauss2d(xw, yw, pred['L'][0], pred['L'][1]).ravel()], axis=1)
                series.append(('b60', D, z, {'kind': 'merged', 'A_col': 'A_sum'}))
            else:
                D = np.stack([np.ones_like(xw), xw, yw,
                              gauss2d(xw, yw, pred['L'][0], pred['L'][1]).ravel(),
                              gauss2d(xw, yw, pred['R'][0], pred['R'][1]).ravel()], axis=1)
                series.append(('b180', D, z, {'kind': 'two', 'A_cols': ['A_L', 'A_R']}))
        # Stack with separate plane coefficients per band but shared marker amplitudes:
        # b60 D columns [b0_60,bx_60,by_60, A_sum] ; b180 [b0_180,bx_180,by_180, A_L, A_R]
        D60, z60 = series[0][1], series[0][2]
        D180, z180 = series[1][1], series[1][2]
        # params order: plane60(3), plane180(3), A_sum(1), A_L(1), A_R(1)
        rowsD = []
        rowsD.append(np.hstack([D60[:, :3], np.zeros((D60.shape[0], 3)), D60[:, 3:4], np.zeros((D60.shape[0], 2))]))
        rowsD.append(np.hstack([np.zeros((D180.shape[0], 3)), D180[:, :3], np.zeros((D180.shape[0], 1)), D180[:, 3:5]]))
        DJ = np.vstack(rowsD)
        zJ = np.concatenate([z60, z180])
        betaJ, *_ = np.linalg.lstsq(DJ, zJ, rcond=None)
        residJ = zJ - DJ @ betaJ
        dof = max(zJ.size - DJ.shape[1], 1)
        covJ = (residJ ** 2).sum() / dof * np.linalg.inv(DJ.T @ DJ)
        seJ = np.sqrt(np.diag(covJ))
        joint[group] = {
            'params': {'plane60': betaJ[0:3].tolist(), 'plane180': betaJ[3:6].tolist(),
                       'A_sum_b60_merged': float(betaJ[6]), 'A_L_joint_b180': float(betaJ[7]),
                       'A_R_joint_b180': float(betaJ[8])},
            'se': {'A_sum_b60_merged': float(seJ[6]), 'A_L_joint_b180': float(seJ[7]),
                   'A_R_joint_b180': float(seJ[8])},
            'residual_rms': float(np.sqrt((residJ ** 2).mean())),
            'consistency_A_sum_vs_A_LplusA_R': float(betaJ[6] - (betaJ[7] + betaJ[8])),
        }

    # ---- gel retention + CNR ----
    gels = {}
    for name in names[4:]:
        cap = caps[name]
        gels[name] = {'retention': gel_retention(cap),
                      'cnr_echo0_card_windows': cnr_card(cap, 0)}
        if cap.echoes > 1:
            gels[name]['cnr_echo1_card_windows'] = cnr_card(cap, 1)

    receipt = {'generated_by': '/tmp/c07lab/scripts/analyze.py', 'sigma_mm': SIGMA,
               'marker_card': {k: {'physical_x_mm': v[0], 'y_mm': v[1], 'signed_offset_hz': v[2]}
                               for k, v in MARKERS.items()},
               'sources': data, 'identity_checks': identity, 'c07': c07, 'joint_group_fits': joint,
               'gels': gels}
    out_path = OUT / 'receipt.json'
    out_path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False))

    # ---- console summary ----
    print('IDENTITY CHECKS')
    for k, v in identity.items():
        print(f'  {k}: {v}')
    print('\nC07 MARKER FITS (receiver units, default ortho reconstruction, real component)')
    for name, blk in c07.items():
        f = blk['fit']
        print(f'\n{name} BW={f["bandwidth_hz_per_pixel"]} cond={f["design_condition"]:.1f} '
              f'resRMS={f["residual_rms_real_units"]:.5f}')
        print(f'  predicted apparent centers: {f["predicted_apparent_centers_mm"]}')
        print(f'  OLS A_L={f["ols_coeffs"]["A_L"]:.4f} +/- {f["ols_se"]["A_L"]:.4f}   '
              f'A_R={f["ols_coeffs"]["A_R"]:.4f} +/- {f["ols_se"]["A_R"]:.4f}   '
              f'L/R={f["A_L_over_A_R"]:.3f}')
        if 'free_center_fit' in f:
            fc = f['free_center_fit']
            print(f'  free centers: {fc["centers_mm"]}  A_L={fc["A_L"]:.4f} A_R={fc["A_R"]:.4f} '
                  f'resRMS={fc["residual_rms"]:.5f}')
        if blk['single_cluster_b60']:
            s = blk['single_cluster_b60']
            print(f'  b60 merged single bump: center={s["merged_center_mm"]} A_sum={s["A_sum"]:.4f} '
                  f'+/- {s["A_sum_se"]:.4f} resRMS={s["residual_rms"]:.5f}')
        print(f'  official card CNR (default): {blk["cnr_default"]["cnr"]:.4f} '
              f'(delta={blk["cnr_default"]["difference"]:.5f}, bg_std='
              f'{blk["cnr_default"]["background"]["standard_deviation_receiver_units"]:.5f})')
    print('\nJOINT GROUP FITS (60+180 linked, shared marker strengths)')
    for g, j in joint.items():
        p, s = j['params'], j['se']
        print(f'  {g}: A_L={p["A_L_joint_b180"]:.4f}+/-{s["A_L_joint_b180"]:.4f}  '
              f'A_R={p["A_R_joint_b180"]:.4f}+/-{s["A_R_joint_b180"]:.4f}  '
              f'A_sum_b60={p["A_sum_b60_merged"]:.4f}+/-{s["A_sum_b60_merged"]:.4f}  '
              f'gap(sum-(L+R))={j["consistency_A_sum_vs_A_LplusA_R"]:+.4f} resRMS={j["residual_rms"]:.5f}')
    print('\nGEL RETENTION')
    for name, blk in gels.items():
        r = blk['retention']
        print(f'\n{name}')
        for e in r['echoes']:
            print(f'  echo{e["echo_index"]} t={e["echo_seconds"]:.3f}s '
                  f'G={e["gel"]["mean"]:.5f} R={e["reference"]["mean"]:.5f} B={e["blank"]["mean"]:.5f} '
                  f'netG={e["net_gel_mean"]:.5f} netR={e["net_reference_mean"]:.5f} q={e["gel_over_reference_net_ratio"]:.5f} '
                  f'sup={e["support_counts"]} refPos={e["reference_positive"]}')
        if 'retention_corrected_53_over_10' in r:
            print(f'  >> corrected retention 53/10 = {r["retention_corrected_53_over_10"]:.4f}')
            print(f'     raw gel ratio={r["raw_gel_amplitude_ratio_53_over_10"]:.4f}  '
                  f'ref gain ratio={r["reference_gain_ratio_53_over_10"]:.4f}  '
                  f'blank ratio={r["blank_mean_ratio_53_over_10"]:.4f}')
        print(f'  CNR echo0 card windows = {blk["cnr_echo0_card_windows"]["cnr"]:.3f}')
        if 'cnr_echo1_card_windows' in blk:
            print(f'  CNR echo1 card windows = {blk["cnr_echo1_card_windows"]["cnr"]:.3f}')
    print(f'\nreceipt written: {out_path}')


def _npy_bytes(arr):
    import io
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


if __name__ == '__main__':
    main()
