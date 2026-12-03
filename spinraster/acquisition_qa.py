"""Native acquisition checks for aliasing, out-of-object ghosts and phantom uniformity."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from .fourier import canonical,forward,image,inverse,native_echo,root_sum_square
from .navigator import correction
from .quality import guard_compatibility
from .receiver import fit_noise
from .values import Crop,InputError,integer,number,percentiles


def _chosen_window(capture,settings,name,default):
    return Crop.parse({'window':settings.get(name,default)},capture.shape,minimum_rows=2,minimum_cols=2)


def _global_defaults(shape):
    y,x=shape
    local=[y//6,y*5//6,x//5,x*4//5]
    top=[max(0,y//25),max(2,y//8),x//4,x*3//4]
    bottom=[y-y//8,y-max(0,y//25),x//4,x*3//4]
    side=[y//4,y*3//4,max(0,x//25),max(2,x//9)]
    return local,top,bottom,side


def _region(crop,shape,good):
    selection=np.zeros(shape,bool)
    selection[crop.slices]=True
    qualified=selection&good
    if qualified.sum()<max(3,selection.sum()*.70):
        raise InputError('An independent reference window has insufficient physical image support.')
    return qualified


def _raw_table(magnitude,support):
    window=magnitude[support]
    return {'count':int(window.size),'rms':float(np.sqrt(np.mean(window**2))),
            'mean':float(np.mean(window)),'sd':float(np.std(window,ddof=1)),
            'p05_p50_p95':percentiles(window)}


@dataclass(frozen=True)
class GhostEvidence:
    baseline: np.ndarray
    applied: np.ndarray
    spatial_regions: np.ndarray
    physical_support: np.ndarray
    residual: np.ndarray
    report: dict


def _roi_masks(capture,settings,valid):
    names=('phantom_window','early_phase_ghost_window','late_phase_ghost_window','read_noise_window')
    shape=capture.shape
    defaults=_global_defaults(shape)
    masks=[]
    regions=np.zeros(shape,dtype=np.uint8)
    used=np.zeros(shape,bool)
    for idx,(name,default) in enumerate(zip(names,defaults)):
        crop=_chosen_window(capture,settings,name,default)
        proposed=_region(crop,shape,valid)
        if (used&proposed).any():
            raise InputError('Ghost, signal and non-ghost reference windows must be physically disjoint.')
        masks.append(proposed)
        used |= proposed
        regions[proposed]=idx+1
    return masks,regions


def _ghost_stat(values,sites):
    image_ref,first,second,quiet=[_raw_table(values,mask) for mask in sites]
    object_mean=image_ref['mean']
    if object_mean<=0.:
        raise InputError('The selected phantom window has no measurable original signal.')
    a=first['rms']
    b=second['rms']
    floor=quiet['rms']
    excess=np.sqrt(max(.5*(a*a+b*b)-floor**2,0.))
    return {'phantom_signal':image_ref,'first_phase_ghost_region':first,'second_phase_ghost_region':second,
            'disjoint_read_direction_background':quiet,'ghost_to_signal_ratio':float(excess/object_mean),
            'raw_ghost_regions_before_background_corrected':(a+b)/(2*object_mean),
            'subtraction_convention':'RMS ghost-window energy above disjoint noise-window energy'}


def ghost_qualification(capture,settings):
    result=correction(capture,settings)
    recon=np.isfinite(result.uncorrected)&np.isfinite(result.corrected)
    regions,region_codes=_roi_masks(capture,settings,recon)
    before=_ghost_stat(result.uncorrected,regions)
    after=_ghost_stat(result.corrected,regions)
    limit=number(settings.get('maximum_out_of_object_ghost_ratio',.04),'Max observed out-of-object ghost signal fraction',.0001,.7)
    rec={'unadjusted_image':before,'independently_navigated_image':after,
         'qualified_under_selected_ghost_limit_after_correction':after['ghost_to_signal_ratio']<=limit,
         'selected_ghost_ratio_limit':limit,
         'total_qualified_original_phase_cells':result.report['actually_correctable_native_kspace_samples'],
         'native_navigator_readback':result.phase_model.report['held_navigator_test'],
         'leakage_estimate_is_conditional_on_declared_empty_ghost_windows':True,
         'reported_regions_are_in_actual_phantom_image_coordinates':True}
    residual=result.corrected-result.uncorrected
    return GhostEvidence(result.uncorrected,result.corrected,region_codes,recon,residual,rec)


@dataclass(frozen=True)
class UniformityEvidence:
    measured: np.ndarray
    regional_support: np.ndarray
    bias: np.ndarray
    signed_residual: np.ndarray
    intrinsic_support: np.ndarray
    report: dict


def _weighted_smooth(image_values,support,sigma):
    weight=gaussian_filter(support.astype(float),sigma=sigma,mode='constant',cval=0.)
    samples=np.where(support,image_values,0.)
    height=gaussian_filter(samples,sigma=sigma,mode='constant',cval=0.)
    derivative=np.divide(height,weight,out=np.zeros_like(height),where=weight>0.)
    return derivative,weight


def uniformity(capture,settings):
    view=image(capture,settings)
    ny,nx=capture.shape
    region=_chosen_window(capture,settings,'uniform_reference_roi',[ny//4,ny*3//4,nx//4,nx*3//4])
    selected=_region(region,capture.shape,view.signal_support)
    window=view.magnitude
    level=float(np.median(window[selected]))
    if level<=0:
        raise InputError('The independently designated homogeneous phantom region is too weak.')
    sigma=number(settings.get('uniformity_smoothing_pixels',3.),'Slow sensitivity smoothing sigma in pixels',.5,25.)
    estimate,weight=_weighted_smooth(window,selected,sigma)
    low=number(settings.get('minimum_uniformity_kernel_coverage',.55),'Min measured fraction of uniformity kernel',.05,.98)
    real_support=selected&(weight>=low)&(estimate>0.)
    normalized=np.divide(window-estimate,estimate,out=np.zeros_like(window),where=real_support)
    spread=np.percentile(window[selected],[5,50,95])
    variation=(spread[-1]-spread[0])/max(spread[-1]+spread[0],1e-12)
    max_err=number(settings.get('uniformity_tolerance_fraction',.08),'Allowed calibrated local uniformity deviation',.001,.9)
    supporters=real_support&(abs(normalized)<=max_err)
    quiet=None
    if 'noise' in capture.arrays:
        coil_noise=fit_noise(capture,settings)
        quiet=float(np.sqrt(np.mean(np.diag(coil_noise.covariance).real)/2.0))
    context={'measured_uniform_phantom_roi_rc':region.as_list(),
            'actual_roi_mask_pixels':int(selected.sum()),'region_magnitude_quantiles':spread.tolist(),
            'nonuniformity_p95_minus_p05_normalized':float(variation),
            'spatially_connected_local_measurement_support':int(real_support.sum()),
            'observed_local_bias_relative_unit_interval':percentiles(estimate[real_support]/level),
            'observed_local_fractional_residual_quantiles':percentiles(normalized[real_support]),
            'pixels_at_or_below_selected_local_tolerance':int(supporters.sum()),
            'separately_measured_receiver_noise_sigma':quiet,
            'apparent_uniformity_assumes_the_selected_material_is_homogeneous':True,
            'deconvolution_or_thermal_calibration_is_not_used_to_fill_unmeasured_inputs':True}
    return UniformityEvidence(window,selected,estimate/level,normalized,real_support,context)


@dataclass(frozen=True)
class TrialMask:
    full: np.ndarray
    withheld: np.ndarray
    source_mask: np.ndarray
    trial_support: np.ndarray
    image_error: np.ndarray
    image_eligible: np.ndarray
    report: dict


def _mask_axes(rows,cols,steps,centres):
    iy=np.arange(rows)-rows//2
    ix=np.arange(cols)-cols//2
    stride,offset=steps
    centre,that=centres
    selected=iy%stride==offset
    selected|=abs(iy)<=(centre-1)//2 if centre else False
    axis=abs(ix)<=that
    return selected[:,None]&axis[None,:]


def retrospective_sampling(capture,settings):
    echo=native_echo(capture,settings)
    native,original=canonical(capture,echo)
    ny,nx=capture.shape
    stride=integer(settings.get('test_phase_stride',2),'Simulated phase stride',2,min(ny//2,12))
    offset=integer(settings.get('test_phase_offset',0),'Simulated phase residue',0,stride-1)
    center=integer(settings.get('center_reference_width',7),'Simulated acquired center line count',0,ny)
    half=integer(settings.get('read_lowpass_radius',nx//2),'Simulated read cutoff in samples',1,nx//2)
    keep=original&_mask_axes(ny,nx,(stride,offset),(center,half))
    selected=original&~keep
    if not keep.any() or not selected.any():
        raise InputError('The proposed retrospective readout must retain and withhold actual source data.')
    full=root_sum_square(inverse(native))
    partial=root_sum_square(inverse(np.where(keep,native,0.)))
    limit=number(settings.get('trial_relative_image_floor',.07),'Minimum reference test image magnitude',.001,.95)
    signal=(full>full.max()*limit)&(full>0.)
    relative=np.divide(partial-full,full,out=np.zeros_like(partial),where=signal)
    real_poly=forward(inverse(np.where(keep,native,0.)))
    hold_error=np.abs((real_poly-native)[selected])
    report={'actual_input_is_a_complete_native_matrix':bool(original.all()),
            'acquired_complex_points_before_retrospective_mask':int(original.sum()),
            'actually_retained_original_complex_inputs':int(keep.sum()),
            'actual_original_samples_withheld_by_trial':int(selected.sum()),
            'retrospectively_retained_fraction':float(keep.sum()/original.sum()),
            'simulated_phase_stride':stride,'simulated_phase_residue':offset,'diagnostic_center_line_width':center,
            'recorded_withheld_original_signal_magnitude':percentiles(abs(native[selected])),
            'measured_withheld_receiver_replay_error':percentiles(hold_error),
            'retrospective_image_change_quantiles':percentiles(relative[signal]),
            'simulation_is_separate_from_instrument_supported_samples':True,
            'prospective_faster_scan_requires_separate_actual_acquisition':True}
    return TrialMask(full,partial,original.all(axis=0),keep.all(axis=0),relative,signal,report)
