"""Partial Fourier reconstruction with a measured central phase reference."""

from dataclasses import dataclass

import numpy as np

from .fourier import canonical,forward,inverse,native_echo,root_sum_square
from .values import InputError,integer,number,option,percentiles


@dataclass(frozen=True)
class PartialSource:
    values: np.ndarray
    actual: np.ndarray
    dimension: int
    observed_axis: np.ndarray
    paired_center: np.ndarray
    receipt: dict


def _axis_selection(options):
    setting=option(options.get('partial_encode_axis','phase'),'Partial acquisition axis',('phase','read'))
    return (0,'phase') if setting=='phase' else (1,'read')


def _phase_conjugate_index(count):
    grid=np.arange(count)
    return (2*(count//2)-grid)%count


def _paired_central_support(mask):
    count=len(mask)
    centre=count//2
    mirror=_phase_conjugate_index(count)
    common=mask&mask[mirror]
    contiguous=np.zeros(count,bool)
    if common[centre]:
        left=centre
        right=centre+1
        while left and common[left-1]:
            left-=1
        while right<count and common[right]:
            right+=1
        contiguous[left:right]=True
    return contiguous


def _projection_shape(data,direction,full_support):
    pad=[1,1,1]
    pad[direction+1]=full_support.size
    return np.broadcast_to(full_support.reshape(pad),data.shape)


def retained_partial(capture,settings):
    echo=native_echo(capture,settings)
    raw,actual=canonical(capture,echo)
    dimension,label=_axis_selection(settings)
    source_axis=dimension+1
    orthogonal=tuple(index for index in range(actual.ndim) if index!=source_axis)
    both=np.all(actual,axis=orthogonal)
    any_=np.any(actual,axis=orthogonal)
    if not np.array_equal(both,any_):
        raise InputError('Partial Fourier needs whole shared rows or columns rather than arbitrary individual holes.')
    retained=np.flatnonzero(both)
    if len(retained)<=len(both)//2 or len(retained)==len(both):
        raise InputError('The original must cover more than half and less than all of the selected Fourier axis.')
    if np.any(np.diff(retained)!=1) or (retained[0]!=0 and retained[-1]!=len(both)-1):
        raise InputError('Select a true one-sided contiguous incomplete Fourier acquisition.')
    paired=_paired_central_support(both)
    usable=int(paired.sum())
    central=integer(settings.get('minimum_measured_phase_reference_lines',5),'Minimum symmetric phase pilot lines',3,len(both))
    if usable<central:
        raise InputError('The measured central conjugate part is too narrow to estimate a shared image phase.')
    report={'acquired_echo_index':echo,'actual_partial_axis':label,
            'original_axis_samples':len(both),'acquired_axis_samples':len(retained),
            'one_sided_missing_at_low_index':bool(retained[0]>0),
            'one_sided_missing_at_high_index':bool(retained[-1]<len(both)-1),
            'actual_retained_axis_span':[int(retained[0]),int(retained[-1])],
            'measured_conjugate_pilot_interval':np.flatnonzero(paired)[[0,-1]].astype(int).tolist(),
            'independent_conjugate_reference_axis_samples':usable,
            'unmeasured_native_coefficients':int((~actual).sum()),
            'source_fraction':float(actual.mean())}
    return PartialSource(raw,actual,dimension,both,paired,report)


def _refine_phase(source,strength):
    ny,nx=source.values.shape[-2:]
    size=(ny,nx)[source.dimension]
    centered=np.flatnonzero(source.paired_center)
    weights=np.zeros(size)
    # Window only the truly paired reference span. Its phase is a low resolution
    # model, so spatially disconnected or weak pilot cells stay unknown.
    weights[centered]=np.maximum(np.hanning(len(centered)),.035)
    design=_projection_shape(source.values,source.dimension,weights)
    lowres=inverse(source.values*design)
    amplitude=abs(lowres)
    reliable=(amplitude>0.)&(amplitude>=strength*amplitude.max(axis=(1,2),keepdims=True))
    unit=np.divide(lowres,amplitude,out=np.ones_like(lowres),where=reliable)
    return lowres,unit,reliable


def _phase_projection(view,unit,phase_support,keep_positive):
    scale=np.real(view*unit.conj())
    if keep_positive:
        scale=np.maximum(scale,0.)
    aligned=scale*unit
    return np.where(phase_support,aligned,view)


def _projection_loop(values,actual,unit,strong,cycles,limit,positive):
    current=values.copy()
    measured=np.linalg.norm(values[actual])
    history=[]
    updates=[]
    for index in range(cycles):
        image=inverse(current)
        product=forward(_phase_projection(image,unit,strong,positive))
        residual=np.linalg.norm((product-values)[actual])/max(measured,1e-14)
        staged=np.where(actual,values,product)
        change=np.linalg.norm((staged-current)[~actual])/max(np.linalg.norm(staged),1e-12)
        history.append(float(residual))
        updates.append(float(change))
        current=staged
        if index>=2 and change<=limit:
            break
    return current,np.asarray(history),np.asarray(updates)


def _source_phase_error(image,unit,support):
    imaginary=np.imag(image*unit.conj())
    numerator=np.sqrt(np.mean(imaginary**2,axis=0))
    denominator=root_sum_square(image)
    qualified=support.any(axis=0)&(denominator>0.)
    relative=np.divide(numerator,denominator,out=np.zeros_like(numerator),where=qualified)
    return relative,qualified


@dataclass(frozen=True)
class PartialRecovery:
    magnitude: np.ndarray
    zero_filled: np.ndarray
    relative_phase_error: np.ndarray
    phase_support: np.ndarray
    calculated_kspace: np.ndarray
    calculated_original: np.ndarray
    source: PartialSource
    report: dict


def recover(capture,settings):
    source=retained_partial(capture,settings)
    level=number(settings.get('partial_phase_reference_floor',.07),'Minimum central phase reference strength fraction',.001,.9)
    steps=integer(settings.get('partial_iterations',24),'Maximum phase projection iterations',2,80)
    if source.values.size*steps>64_000_000:
        raise InputError('This matrix needs a smaller iteration budget for verified offline recovery.')
    tolerance=number(settings.get('partial_convergence_fraction',1e-5),'Relative convergence tolerance for inferred samples',1e-7,.1)
    mode=option(settings.get('partial_image_constraint','signed'),'Central reference image constraint',('signed','positive'))
    before=inverse(source.values)
    _,phase,strong=_refine_phase(source,level)
    restored,fit_steps,updates=_projection_loop(source.values,source.actual,phase,strong,steps,tolerance,mode=='positive')
    assembled=inverse(restored)
    quality,valid=_source_phase_error(assembled,phase,strong)
    report=source.receipt|{'projected_figure_iterations':len(fit_steps),
             'convergence_is_based_on_only_inferred_sample_change':True,
             'calibration_phase_reference_floor':level,'phase_constraint':mode,
             'recorded_complex_fit_relative_residuals':fit_steps.tolist(),
             'calculated_change_relative_iterations':updates.tolist(),
             'qualified_physical_phase_reference_pixels':int(valid.sum()),
             'supported_image_phase_relative_residual_quantiles':percentiles(quality[valid]),
             'original_data_are_exactly_restored_each_iteration':bool(np.array_equal(source.values[source.actual],restored[source.actual])),
             'missing_native_source_samples_are_estimated_only_in_a_derived_layer':True}
    return PartialRecovery(root_sum_square(assembled),root_sum_square(before),quality,valid,
                           root_sum_square(restored),source.actual.all(axis=0),source,report)


@dataclass(frozen=True)
class IndependentPartialEvidence:
    recovered: PartialRecovery
    withheld_error: np.ndarray
    withheld_support: np.ndarray
    shared_relative_error: np.ndarray
    accepted_image: np.ndarray
    report: dict


def independent_replay(first,returned,settings):
    from .quality import guard_compatibility
    guard_compatibility(first,returned)
    partial=recover(first,settings)
    idx=integer(settings.get('independent_full_echo',0),'Independent full return echo',0,returned.echoes-1)
    native,actual=canonical(returned,idx)
    if first.coil_labels!=returned.coil_labels:
        raise InputError('The independent full echo must use the same original physical array coil identities.')
    if np.abs(first.arrays['echo_seconds'][partial.source.receipt['acquired_echo_index']]-returned.arrays['echo_seconds'][idx])>.002:
        raise InputError('The independent original must have a comparable echo time.')
    if not actual.all():
        raise InputError('The comparison requires an independently measured complete complex Cartesian return.')
    moved=inverse(native)
    magnitude=root_sum_square(moved)
    min_magnitude=number(settings.get('minimum_partial_return_signal_fraction',.09),'Minimum independent return signal fraction',.001,.95)
    selected=(magnitude>min_magnitude*magnitude.max())&partial.phase_support
    baseline=np.maximum(magnitude,1e-12)
    difference=np.divide(partial.magnitude-magnitude,baseline)
    partly=np.divide(partial.zero_filled-magnitude,baseline)
    threshold=number(settings.get('maximum_independent_partial_relative_error',.18),'Maximum independent physical relative reconstruction error',.002,1.)
    passed=selected&(abs(difference)<=threshold)
    before=selected&(abs(partly)<=threshold)
    new_k=~partial.calculated_original
    held=actual.all(axis=0)&new_k
    amplitude=root_sum_square(native)
    absolute_withheld_error=abs(amplitude-partial.calculated_kspace)
    summary=partial.report|{
          'same_physical_grid_in_both_originals':True,'independent_full_echo_index':idx,
          'actual_original_independent_recheck_support':int(selected.sum()),
          'measured_shared_image_pixels_passing_after_recovery':int(passed.sum()),
          'measured_shared_image_pixels_passing_without_recovery':int(before.sum()),
          'transportable_actual_relative_error_quantiles':percentiles(difference[selected]),
          'independently_observed_missing_first_scan_kspace_pixels':int(held.sum()),
          'withheld_complex_receive_magnitude_error_quantiles':percentiles(absolute_withheld_error[held]),
          'different_original_bytes_in_recheck':True}
    return IndependentPartialEvidence(partial,absolute_withheld_error,held,difference,passed,summary)
