"""Independent echo-train verification and common physical response qualification."""

from dataclasses import dataclass

import numpy as np

from .echo import acquired_echoes,composition
from .quality import guard_compatibility
from .values import Crop,InputError,circular,number,option,percentiles


def _overlap_delays(times_a,times_b,maximum):
    a=[]
    b=[]
    for index,stamp in enumerate(times_a):
        delta=abs(times_b-stamp)
        order=np.argsort(delta)
        option_=next((int(x) for x in order if int(x) not in b),None)
        if option_ is not None and delta[option_]<=maximum:
            a.append(index)
            b.append(option_)
    return np.asarray(a,int),np.asarray(b,int)


def _fit_reference_phase(a,b,roi,valid):
    use_ref=a[roi.slices][valid[roi.slices]]
    use_return=b[roi.slices][valid[roi.slices]]
    if use_ref.size<4:
        raise InputError('A separate shared reference window needs four qualified image points.')
    connection=use_return*use_ref.conj()
    weight=np.abs(connection)
    centre=np.sum(connection)
    concentrated=abs(centre)/max(weight.sum(),1e-15)
    if concentrated<.55:
        raise InputError('The designated reference phase window does not support a shared rephasing.')
    phase=float(np.angle(centre))
    return phase,float(concentrated),int(weight.size)


def _conditional_phase(capture,settings,a,b,mask,mode):
    if mode=='none':
        return 0.,None
    ny,nx=capture.shape
    default=[ny//2-6,ny//2+6,nx//3,nx//3+10]
    roi=Crop.parse({'window':settings.get('echo_reference_roi',default)},capture.shape,minimum_rows=2,minimum_cols=2)
    phase,coherence,count=_fit_reference_phase(a,b,roi,mask)
    return phase,{'measured_common_reference_phase_rad':phase,'support_count':count,
                 'before_alignment_circular_concentration':coherence,'physical_window_rc':roi.as_list()}


@dataclass(frozen=True)
class EchoAgreement:
    phase_residual: np.ndarray
    complex_error: np.ndarray
    count: np.ndarray
    supported: np.ndarray
    agreement: np.ndarray
    first: np.ndarray
    second: np.ndarray
    report: dict


def echo_agreement(first,returned,settings):
    guard_compatibility(first,returned)
    a=acquired_echoes(first,settings)
    b=acquired_echoes(returned,settings|{'coil':settings.get('return_coil',0)})
    maximum=number(settings.get('maximum_echo_delay_match_s',.0011),'Maximum acquired echo delay difference in seconds',1e-6,.05)
    idx_a,idx_b=_overlap_delays(a.time_s,b.time_s,maximum)
    if len(idx_a)<2:
        raise InputError('The repeated source echo train does not provide two physically aligned original delays.')
    limit=number(settings.get('repeat_echo_relative_maximum',.21),'Max symmetrized complex repeat residual fraction',.01,1.8)
    phase_mode=option(settings.get('repeat_shared_phase_reference','none'),'Physical repeat phase policy',('none','stationary-window'))
    required=float(settings.get('minimum_echo_coverage',.97))
    all_phase=[]
    all_change=[]
    all_support=[]
    before=[]
    after=[]
    measurements=[]
    for p,q in zip(idx_a,idx_b):
        if a.observed_fraction[p]<required or b.observed_fraction[q]<required:
            continue
        lhs=a.signal[p]
        rhs=b.signal[q]
        reference=.5*(abs(lhs)+abs(rhs))
        pair=a.support&b.support&(reference>0.)
        matched_phase,independent=_conditional_phase(first,settings,lhs,rhs,pair,phase_mode)
        rotated=rhs*np.exp(-1j*matched_phase)
        complex_delta=rotated-lhs
        error=np.divide(abs(complex_delta),reference,out=np.zeros(reference.shape),where=pair)
        phase=np.angle(rotated*lhs.conj())
        all_phase.append(np.exp(1j*phase)*pair)
        all_change.append(error**2)
        all_support.append(pair)
        before.append(abs(lhs))
        after.append(abs(rotated))
        measurements.append({'first_echo_index':int(p),'independent_echo_index':int(q),
             'absolute_difference_between_observed_echo_s':float(abs(a.time_s[p]-b.time_s[q])),
             'independent_shared_physical_support':int(pair.sum()),'declared_phase_window_receipt':independent,
             'complex_repeat_relative_error_summary':percentiles(error[pair])})
    if len(measurements)<2:
        raise InputError('Fewer than two matched echo delays pass native shared coverage.')
    count=np.sum(all_support,axis=0)
    phase_ret=np.angle(np.sum(all_phase,axis=0))
    good=count>=2
    err=np.sqrt(np.divide(np.sum(all_change,axis=0),count,out=np.zeros(first.shape),where=good))
    eligible=good&(err<=limit)
    report={'qualified_shared_physical_echo_pairs':len(measurements),
           'pixels_with_multiple_qualified_actual_echoes':int(good.sum()),
           'repeat_shared_phase_reference_policy':phase_mode,'threshold_complex_repeat_relative_error':limit,
           'original_point_complex_repeat_pass_count':int(eligible.sum()),
           'actual_repeat_complex_error_signal_quantiles':percentiles(err[good]),
           'echo_time_and_original_source_tests':measurements}
    return EchoAgreement(phase_ret,err,count,good,eligible,np.mean(before,axis=0),np.mean(after,axis=0),report)


@dataclass(frozen=True)
class MaterialRepeat:
    first_fraction: np.ndarray
    second_fraction: np.ndarray
    composition_change: np.ndarray
    field_change: np.ndarray
    eligible: np.ndarray
    agree: np.ndarray
    classification: np.ndarray
    report: dict


def _material_source(receipt):
    return {'points':receipt['material_witness'],
            'verified_count':receipt['actual_independent_material_points_in_tolerance'],
            'qualified_source_cells':receipt['qualified_composition_grid_pixels'],
            'field_search_hz':receipt['field_hz_grid_bounds'],
            'retained_original_echo_indices':receipt['used_original_echo_indices']}


def compare_material(first,returned,settings):
    guard_compatibility(first,returned)
    first_offset=first.prescription.resonance_delta_hz
    returned_offset=returned.prescription.resonance_delta_hz
    if first_offset is None or returned_offset is None or abs(first_offset-returned_offset)>5:
        raise InputError('Material comparison needs physical evidence of comparable signed reference resonance offsets.')
    a=composition(first,settings)
    independent=settings.copy()
    independent.pop('fit_echoes',None)
    if 'return_fit_echoes' in independent:
        independent['fit_echoes']=independent['return_fit_echoes']
    if 'return_material_minimum_hz' in independent:
        independent['material_field_min_hz']=independent['return_material_minimum_hz']
    if 'return_material_maximum_hz' in independent:
        independent['material_field_max_hz']=independent['return_material_maximum_hz']
    independent.pop('material_offset_hz',None)
    b=composition(returned,independent)
    common=a.support&b.support
    gap=b.fraction-a.fraction
    shift=b.field_hz-a.field_hz
    limit=number(settings.get('independent_composition_tolerance',.055),'Allowed measured constituent fraction difference',.001,1.)
    field_limit=number(settings.get('independent_field_tolerance_hz',25.),'Allowed measured independent off-resonance difference',.1,1000.)
    stable=common&(abs(gap)<=limit)
    same_field=common&(abs(shift)<=field_limit)
    code=np.select([stable&same_field,stable,common,a.support,b.support],
                   [5,4,3,1,2],default=0).astype(np.uint8)
    stats={'stable_composition_and_field_pixels':int((stable&same_field).sum()),
           'stable_composition_but_field_changed_pixels':int((stable&~same_field).sum()),
           'both_qualified_but_different_composition_pixels':int((common&~stable).sum()),
           'first_only_qualified_pixels':int((a.support&~b.support).sum()),
           'second_only_qualified_pixels':int((b.support&~a.support).sum()),
           'available_but_multiple_phase_branches_in_a_visit':int((a.alias_possible|b.alias_possible).sum()),
           'shared_actual_supported_composition_difference':percentiles(gap[common]),
           'observed_independent_b0_offset_difference_hz':percentiles(shift[common]),
           'selected_material_fraction_agreement':limit,'selected_field_offset_hz_agreement':field_limit,
           'first_independent_material_qc':_material_source(a.report),
           'return_independent_material_qc':_material_source(b.report),
           'separate_original_hashes':[first.sha256,returned.sha256]}
    return MaterialRepeat(a.fraction,b.fraction,gap,shift,common,stable,code,stats)
