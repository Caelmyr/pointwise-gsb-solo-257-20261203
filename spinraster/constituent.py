"""FV19 dual-chamber work-card reading: six-echo branches, two-echo witness review and aliquot sign-off."""

import csv
import math
import os
from pathlib import Path

import numpy as np

from .fourier import canonical, inverse, native_coil, root_sum_square
from .values import InputError, number


FV19_PHANTOM = 'SR double reservoir FV19'
B_RESONANCE_OFFSET_HZ = -200.0
RESIDUAL_TOLERANCE = 0.018
FIELD_STEP_HZ = 1.0
WITNESS_PHASE_TOLERANCE_RAD = 0.15
WITNESS_ECHO_MEDIAN_FLOOR = 0.090
COLORIMETRY_SLOPE_PER_CM = 1.16
ALIQUOT_TOLERANCE = 0.07
ALIQUOT_CLOCK_S = {'first': 11.25, 'last': 91.5}
TIMING_ROLES = ('k23', 'k67')

WORK_CARD = {
    'L': {'center_column_mm': 19., 'center_row_mm': 27., 'radius_mm': math.sqrt(48.),
          'field_hz': (-180., 50.), 'reference_rate_s_inv': 290.},
    'R': {'center_column_mm': 44., 'center_row_mm': 35., 'radius_mm': math.sqrt(48.),
          'field_hz': (-40., 195.), 'reference_rate_s_inv': 24.},
}

OUTCOME_CODES = {'not_evaluated': 0, 'label': 1, 'two_explanations': 2, 'echoes_unreadable': 3, 'no_compatible_branch': 4}


def is_fv19(capture):
    return capture.phantom == FV19_PHANTOM


def split_visit(visit):
    batch, dash, role = visit.rpartition('-')
    if not dash or not batch:
        return visit, None
    return batch, role


def chamber_mask(capture, chamber):
    spec = WORK_CARD[chamber]
    x, y = np.meshgrid(capture.x_mm, capture.y_mm)
    return (x-spec['center_column_mm'])**2+(y-spec['center_row_mm'])**2 <= spec['radius_mm']**2


def region_reading(capture, options, chamber):
    coil = native_coil(capture, options)
    mask = chamber_mask(capture, chamber)
    images, magnitudes = [], []
    for index in range(capture.echoes):
        native, _ = canonical(capture, index)
        frames = inverse(native)
        images.append(frames[coil])
        magnitudes.append(root_sum_square(frames))
    means = np.stack(images)[:, mask].mean(axis=1)
    medians = np.median(np.stack(magnitudes)[:, mask], axis=1)
    return means, medians, mask


def _fit_point(times, signal, field_hz, rate):
    envelope = np.exp((2j*np.pi*field_hz-rate)*times)
    basis = np.stack((envelope, np.exp(2j*np.pi*B_RESONANCE_OFFSET_HZ*times)*envelope), axis=1)
    coeff, *_ = np.linalg.lstsq(basis, signal, rcond=None)
    residual = basis@coeff-signal
    relative = float(np.sqrt(np.mean(abs(residual)**2)/max(np.mean(abs(signal)**2), 1e-30)))
    a, b = complex(coeff[0]), complex(coeff[1])
    total = abs(a)+abs(b)
    return {'field_hz': float(field_hz), 'relative_residual': relative,
            'b_fraction': float(abs(b)/total) if total > 0 else 0., 'a': a, 'b': b}


def _summarize(points):
    best = min(points, key=lambda one: one['relative_residual'])
    fractions = [one['b_fraction'] for one in points]
    return {'field_hz_start': points[0]['field_hz'], 'field_hz_end': points[-1]['field_hz'],
            'best_field_hz': best['field_hz'], 'min_relative_residual': best['relative_residual'],
            'b_fraction_at_best': best['b_fraction'], 'b_fraction_range': [min(fractions), max(fractions)],
            'compatible_field_readings': len(points), 'points': points, 'best_a': best['a'], 'best_b': best['b']}


def scan_branches(times, signal, chamber, step_hz):
    spec = WORK_CARD[chamber]
    low, high = spec['field_hz']
    fields = low+step_hz*np.arange(int(round((high-low)/step_hz))+1)
    branches = []
    for field in fields:
        point = _fit_point(times, signal, float(field), spec['reference_rate_s_inv'])
        if point['relative_residual'] > RESIDUAL_TOLERANCE:
            continue
        if branches and point['field_hz']-branches[-1][-1]['field_hz'] <= 1.5*step_hz:
            branches[-1].append(point)
        else:
            branches.append([point])
    return [_summarize(points) for points in branches]


def public_branch(branch):
    return {key: value for key, value in branch.items() if key not in ('best_a', 'best_b', 'points')} | {
        'points': [{key: one[key] for key in ('field_hz', 'relative_residual', 'b_fraction')} for one in branch['points']]}


def _complex_pair(values):
    return [[float(one.real), float(one.imag)] for one in values]


def main_scan_reading(capture, options):
    if not is_fv19(capture):
        raise InputError('The dual-chamber reading applies to the SR double reservoir FV19 phantom.')
    if capture.echoes < 3:
        raise InputError('The FV19 dual-chamber reading needs the acquired six-echo main scan.')
    step = number(options.get('chamber_field_step_hz', FIELD_STEP_HZ), 'Chamber field scan step Hz', .05, 5.)
    times = capture.arrays['echo_seconds']
    chambers = {}
    for chamber, spec in WORK_CARD.items():
        means, medians, mask = region_reading(capture, options, chamber)
        branches = scan_branches(times, means, chamber, step)
        chambers[chamber] = {
            'region': {'center_column_mm': spec['center_column_mm'], 'center_row_mm': spec['center_row_mm'],
                       'radius_mm': spec['radius_mm'], 'pixels': int(mask.sum())},
            'work_card_field_hz': list(spec['field_hz']), 'reference_rate_s_inv': spec['reference_rate_s_inv'],
            'echo_seconds': [float(one) for one in times],
            'region_mean_complex_per_echo': _complex_pair(means),
            'median_magnitude_per_echo': [float(one) for one in medians],
            'field_step_hz': step, 'relative_residual_tolerance': RESIDUAL_TOLERANCE,
            'branches': [public_branch(branch) for branch in branches],
            'compatible_branch_count': len(branches)}
    return {'work_card_phantom': FV19_PHANTOM, 'b_resonance_offset_hz': B_RESONANCE_OFFSET_HZ,
            'mixture_model': '(a + b*exp(i*2*pi*delta_B*t)) * exp((i*2*pi*f - R)*t) fitted on the certified region mean',
            'chambers': chambers,
            'reading_note': ('Equal six-echo spacing keeps every listed field/B-fraction branch compatible; '
                             'a same-batch two-echo witness is required before a composition label can be issued.')}


def _replay_phase_difference(branch, rate, t1, t2):
    def model(t):
        return (branch['best_a']+branch['best_b']*np.exp(2j*np.pi*B_RESONANCE_OFFSET_HZ*t))*np.exp((2j*np.pi*branch['best_field_hz']-rate)*t)
    return float(np.angle(model(t2)*np.conj(model(t1))))


def _review_chamber(base, witness, options, chamber, step):
    spec = WORK_CARD[chamber]
    means_base, _, mask = region_reading(base, options, chamber)
    branches = scan_branches(base.arrays['echo_seconds'], means_base, chamber, step)
    means_witness, medians, _ = region_reading(witness, options, chamber)
    t1, t2 = (float(one) for one in witness.arrays['echo_seconds'])
    observed = float(np.angle(means_witness[1]*np.conj(means_witness[0])))
    entry = {'outcome': 'not_evaluated', 'region_pixels': int(mask.sum()),
             'witness_echo_seconds': [t1, t2],
             'witness_region_mean_complex': _complex_pair(means_witness),
             'witness_echo_phase_rad': [float(np.angle(one)) for one in means_witness],
             'witness_median_magnitude_per_echo': [float(one) for one in medians],
             'witness_median_floor': WITNESS_ECHO_MEDIAN_FLOOR,
             'observed_phase_difference_rad': observed,
             'phase_tolerance_rad': WITNESS_PHASE_TOLERANCE_RAD,
             'remaining_compatible_fractions': []}
    if not branches:
        entry['outcome'] = 'no_compatible_branch'
        entry['explanation'] = 'no work-card field range explains the six main-scan echoes within the residual tolerance'
        entry['branches'] = []
        return entry
    if min(medians) < WITNESS_ECHO_MEDIAN_FLOOR:
        entry['outcome'] = 'echoes_unreadable'
        entry['explanation'] = ('witness echo median magnitude below the 0.090 receiver-unit floor; '
                                'the two echoes cannot be read in this chamber')
        entry['branches'] = [public_branch(branch) for branch in branches]
        return entry
    reviewed = []
    survivors = []
    for branch in branches:
        replayed = _replay_phase_difference(branch, spec['reference_rate_s_inv'], t1, t2)
        difference = float((observed-replayed+np.pi) % (2*np.pi)-np.pi)
        compatible = abs(difference) <= WITNESS_PHASE_TOLERANCE_RAD
        reviewed.append(public_branch(branch) | {
            'replayed_phase_difference_rad': replayed, 'circular_phase_difference_rad': difference,
            'compatible': compatible,
            'decision': 'kept: replayed phase difference within 0.15 rad' if compatible
                        else 'eliminated: replayed phase difference exceeds 0.15 rad'})
        if compatible:
            survivors.append(branch)
    entry['branches'] = reviewed
    entry['remaining_compatible_fractions'] = [branch['b_fraction_at_best'] for branch in survivors]
    if len(survivors) == 1:
        entry['outcome'] = 'label'
        entry['label_b_fraction'] = survivors[0]['b_fraction_at_best']
        entry['label_field_hz'] = survivors[0]['best_field_hz']
        entry['explanation'] = 'unique compatible branch; the chamber can receive its B-fraction composition label'
    elif survivors:
        entry['outcome'] = 'two_explanations'
        entry['explanation'] = 'two explanations remain compatible with the witness phase difference; hold for another scan'
    else:
        entry['outcome'] = 'no_compatible_branch'
        entry['explanation'] = 'the witness phase difference refutes every main-scan branch; hold for review'
    return entry


def _handover(review):
    lines = []
    if review['suspend_reason'] is not None:
        return [f"held: {review['suspend_detail']}"]
    timing = f"{review['witness']['receive_timing']} at {'/'.join(format(one*1e3, '.2f') for one in review['witness']['echo_seconds'])} ms"
    for chamber, entry in review['chambers'].items():
        outcome = entry['outcome']
        if outcome == 'label':
            lines.append(f"chamber {chamber}: composition label B fraction {entry['label_b_fraction']:.4f} "
                         f"(field {entry['label_field_hz']:+.0f} Hz) using {timing}")
        elif outcome == 'two_explanations':
            fractions = ', '.join(format(one, '.3f') for one in entry['remaining_compatible_fractions'])
            lines.append(f"chamber {chamber}: two explanations remain (B fractions {fractions}) with {timing}; hold")
        elif outcome == 'echoes_unreadable':
            lines.append(f"chamber {chamber}: original witness signal insufficient at {timing}; hold")
        else:
            lines.append(f"chamber {chamber}: no compatible branch survives {timing}; hold")
    lines.append('the unselected listed timing pair cannot certify this batch off-shift')
    return lines


def review_pair(base, witness, options):
    if not is_fv19(base):
        raise InputError('Choose the FV19 double-reservoir main scan as the primary original.')
    base_batch, base_role = split_visit(base.visit)
    witness_batch, witness_role = split_visit(witness.visit)
    suspend = None
    if not is_fv19(witness):
        suspend = ('wrong_chamber', 'the paired original is not the SR double reservoir FV19 phantom')
    elif base_role != 'base' or witness_role not in TIMING_ROLES or witness_batch != base_batch:
        suspend = ('wrong_batch', f'the witness visit {witness.visit} is not a listed receive timing of main-scan batch {base_batch}')
    elif base.echoes < 3:
        raise InputError('The FV19 main scan needs at least three acquired echoes.')
    elif witness.echoes != 2:
        suspend = ('echoes_unreadable', 'the paired original does not hold exactly two acquired echoes')
    review = {'work_card_phantom': FV19_PHANTOM, 'batch': base_batch,
              'main_scan': {'id': base.id, 'visit': base.visit},
              'witness': {'id': witness.id, 'visit': witness.visit, 'receive_timing': witness_role,
                          'echo_seconds': [float(one) for one in witness.arrays['echo_seconds']]},
              'pairing': 'suspended' if suspend else 'paired',
              'suspend_reason': None if suspend is None else suspend[0],
              'suspend_detail': None if suspend is None else suspend[1],
              'chambers': {}, 'labels': {}, 'chambers_with_unique_label': 0,
              'unselected_timing_pair_cannot_certify': True}
    if suspend is None:
        step = number(options.get('chamber_field_step_hz', FIELD_STEP_HZ), 'Chamber field scan step Hz', .05, 5.)
        for chamber in WORK_CARD:
            review['chambers'][chamber] = _review_chamber(base, witness, options, chamber, step)
        review['labels'] = {chamber: entry['label_b_fraction'] for chamber, entry in review['chambers'].items()
                            if entry['outcome'] == 'label'}
        review['chambers_with_unique_label'] = len(review['labels'])
    else:
        review['chambers'] = {chamber: {'outcome': 'not_evaluated'} for chamber in WORK_CARD}
    review['handover'] = _handover(review)
    return review


def timing_summary(review):
    chambers = {}
    for chamber, entry in review['chambers'].items():
        item = {'outcome': entry['outcome']}
        for key in ('label_b_fraction', 'label_field_hz', 'remaining_compatible_fractions', 'explanation'):
            if entry.get(key):
                item[key] = entry[key]
        chambers[chamber] = item
    return {'receive_timing': review['witness']['receive_timing'], 'visit': review['witness']['visit'],
            'source_id': review['witness']['id'], 'echo_seconds': review['witness']['echo_seconds'],
            'pairing': review['pairing'], 'suspend_reason': review['suspend_reason'],
            'chambers': chambers, 'handover': review['handover']}


def aliquot_codes_path():
    return Path(os.environ.get('SPINRASTER_ALIQUOT_CODES',
            Path(__file__).resolve().parents[1]/'data'/'constituent-label-inputs'/'分装原始读数.csv'))


def load_aliquot_packets(path=None):
    try:
        with open(path or aliquot_codes_path(), newline='', encoding='utf-8-sig') as handle:
            rows = list(csv.DictReader(handle))
    except OSError:
        return None
    packets = {}
    try:
        for row in rows:
            reading = {'packet': row['packet'].strip(), 'scan_group': row['scan_group'].strip(),
                       'port': row['port'].strip(), 'aliquot': row['aliquot'].strip(),
                       'observed_seconds': float(row['observed_seconds']),
                       'dark_ADU': float(row['dark_ADU']), 'blank_ADU': float(row['blank_ADU']),
                       'aliquot_ADU': float(row['aliquot_ADU']) if row['aliquot_ADU'].strip() else None,
                       'cell_length_cm': float(row['cell_length_cm'])}
            if reading['port'] not in WORK_CARD or reading['aliquot'] not in ALIQUOT_CLOCK_S:
                raise ValueError('unknown port or aliquot')
            packets.setdefault(reading['packet'], []).append(reading)
    except (KeyError, ValueError, TypeError) as exc:
        raise InputError('The independent colorimeter code list could not be parsed.') from exc
    return packets


def colorimetry_fraction(reading):
    sample = reading.get('aliquot_ADU')
    if sample is None:
        return None, 'missing aliquot read'
    length = reading['cell_length_cm']
    if not length > 0:
        return None, 'cell length must be positive'
    signal, reference = sample-reading['dark_ADU'], reading['blank_ADU']-reading['dark_ADU']
    if not 0 < signal <= reference:
        return None, 'read outside the valid 0 < I-D <= I0-D window'
    return -math.log(signal/reference)/(COLORIMETRY_SLOPE_PER_CM*length), None


def aliquot_verdict(label_fraction, batch, chamber, portions, scan_group, port):
    results = {}
    over_limit = False
    complete = True
    for name in ('first', 'last'):
        reading = portions.get(name)
        if reading is None:
            results[name] = {'status': 'missing', 'expected_seconds': ALIQUOT_CLOCK_S[name]}
            complete = False
            continue
        fraction, problem = colorimetry_fraction(reading)
        if problem is not None:
            results[name] = {'status': 'invalid', 'detail': problem, 'expected_seconds': ALIQUOT_CLOCK_S[name]}
            complete = False
            continue
        difference = fraction-label_fraction
        within = abs(difference) <= ALIQUOT_TOLERANCE
        over_limit |= not within
        results[name] = {'status': 'measured', 'b_fraction': fraction, 'difference_from_label': difference,
                         'within_tolerance': within, 'observed_seconds': reading.get('observed_seconds'),
                         'expected_seconds': ALIQUOT_CLOCK_S[name]}
    provenance = {'scan_group': scan_group, 'port': port,
                  'matches_label_batch': scan_group == batch, 'matches_label_chamber': port == chamber}
    if over_limit:
        verdict, reason = 'reject', 'a measured portion exceeds the 0.07 label tolerance; return the repackaged goods'
    elif provenance['matches_label_batch'] and provenance['matches_label_chamber'] and complete:
        verdict, reason = 'accept', 'both independent portions are within 0.07 of the labelled B fraction'
    else:
        verdict, reason = 'pending', 'reads missing or provenance mismatch without a measured over-limit; await supplementary reads'
    return {'verdict': verdict, 'reason': reason, 'portions': results, 'provenance': provenance,
            'label_b_fraction': label_fraction, 'tolerance': ALIQUOT_TOLERANCE,
            'whole_chamber_reading_is_not_replaced_by_aliquots': True}
