"""Independent receiver noise, complex sensitivity and parallel-imaging evidence."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from .fourier import canonical,detect_regular_lines,inverse,native_echo,root_sum_square
from .values import InputError,finite_or_none,integer,number,percentiles


@dataclass(frozen=True)
class ReceiverNoise:
    covariance: np.ndarray
    whitening: np.ndarray
    correlation: np.ndarray
    sample_mask: np.ndarray
    report: dict


def _whitening(covariance,ridge):
    eigen,vectors=np.linalg.eigh(covariance)
    bound=max(float(eigen.max()),np.finfo(float).eps)
    floored=np.maximum(eigen,bound*ridge)
    whitening=(vectors/np.sqrt(floored))@vectors.conj().T
    return whitening,eigen


def _coils_along_rows(data):
    return np.moveaxis(data,0,-1)


def _qualify_quiet(noise,mask,settings):
    n=noise.shape[1]
    lo=integer(settings.get('noise_first',0),'First independent noise sample',0,n-1)
    hi=integer(settings.get('noise_last',n),'Last independent noise sample (exclusive)',lo+1,n)
    retained=mask.all(axis=0)
    take=(np.arange(n)>=lo)&(np.arange(n)<hi)
    common=retained&take
    if common.sum()<max(24,noise.shape[0]*4):
        raise InputError('The separate noise acquisition has too few common supported coil samples.')
    return common,lo,hi


def fit_noise(capture,settings):
    if 'noise' not in capture.arrays:
        raise InputError('Upload a separate noise recording paired with the original receive coils.')
    noise=capture.arrays['noise'].astype(complex)
    common,lo,hi=_qualify_quiet(noise,capture.arrays['noise_support'],settings)
    observed=noise[:,common]
    mean=observed.mean(axis=1)
    centred=observed-mean[:,None]
    covariance=(centred@centred.conj().T)/(observed.shape[1]-1)
    scale=np.real(np.diag(covariance))
    if np.min(scale)<=1e-16:
        raise InputError('A retained receiver-noise channel has no independent variance.')
    normalized=covariance/np.sqrt(scale[:,None]*scale[None,:])
    floor=number(settings.get('noise_eigenvalue_floor',.00001),'Whitening eigenvalue floor fraction',1e-9,.3)
    whitening,eigen=_whitening(covariance,floor)
    filtered=whitening@centred
    white=(filtered@filtered.conj().T)/(observed.shape[1]-1)
    odd=centred[:,1::2]
    even=centred[:,::2]
    splitA=odd@odd.conj().T/max(odd.shape[1]-1,1)
    splitB=even@even.conj().T/max(even.shape[1]-1,1)
    scale_bound=np.linalg.norm(covariance)
    median_sigma=np.sqrt(scale/2)
    report={'independent_noise_sample_interval':[lo,hi],
            'common_supported_receiver_samples':int(common.sum()),
            'native_noise_sample_count':noise.shape[1],
            'receiver_labels':list(capture.coil_labels),'rms_real_or_imaginary_units':median_sigma.tolist(),
            'complex_dc_offset':[[float(x.real),float(x.imag)] for x in mean],
            'covariance_eigenvalues':eigen.tolist(),
            'relative_whitening_floor':floor,
            'whitened_identity_absolute_error':float(np.linalg.norm(white-np.eye(capture.coils))),
            'split_noise_covariance_relative_separation':float(np.linalg.norm(splitA-splitB)/scale_bound),
            'minimum_measured_noise_eigenvalue':float(eigen[0]),
            'normalization':'E[receiver voltage × conjugate voltage] on shared original samples'}
    return ReceiverNoise(covariance,whitening,normalized,common,report)


def apply_whitening(images,noise):
    return np.einsum('ij,j...->i...',noise.whitening,images,optimize=True)


@dataclass(frozen=True)
class SensitivityMaps:
    sensitivity: np.ndarray
    support: np.ndarray
    reference_magnitude: np.ndarray
    reference_original: np.ndarray
    report: dict


def _blur_complex(data,amount):
    if amount==0:
        return data
    sigma=(0,amount,amount)
    return gaussian_filter(data.real,sigma=sigma)+1j*gaussian_filter(data.imag,sigma=sigma)


def coil_survey(capture,settings):
    if 'coil_reference' not in capture.arrays:
        raise InputError('This operation requires a separately sampled full-field coil reference.')
    raw=capture.arrays['coil_reference']
    orig=capture.arrays['coil_reference_support']
    common=orig.all(axis=0)
    fraction=float(common.mean())
    minimum=number(settings.get('coil_reference_minimum_coverage',.975),'Minimum shared calibration k-space fraction',.1,1.)
    if fraction<minimum or not common[capture.shape[0]//2,capture.shape[1]//2]:
        raise InputError('The independent coil survey lacks enough common original coverage or its DC sample.')
    image=inverse(np.where(orig,raw,0.))
    radius=number(settings.get('coil_smoothing_pixels',1.),'Sensitivity smoothing sigma in pixels',0.,8.)
    smooth=_blur_complex(image,radius)
    magnitude=root_sum_square(smooth)
    threshold=number(settings.get('coil_reference_floor',.09),'Relative valid survey magnitude',.001,.9)
    valid=(magnitude>=threshold*magnitude.max())&(magnitude>0.)
    index=integer(settings.get('reference_coil',0),'Sensitivity phase reference coil',0,capture.coils-1)
    pivot=np.abs(smooth[index])
    phase_supported=(pivot>=.04*np.max(pivot))&(pivot>0)
    valid &= phase_supported
    shared_phase=np.divide(np.conj(smooth[index]),pivot,out=np.ones_like(smooth[index]),where=pivot>0)
    sensitivity=np.divide(smooth*shared_phase,magnitude,out=np.zeros_like(smooth),where=valid)
    report={'receiver_labels':list(capture.coil_labels),'reference_coil':capture.coil_labels[index],
            'reference_kspace_original_fraction':fraction,'reference_array_predeclared_independent':capture.public()['calibration_parts_independent'],
            'reference_spatial_support_cells':int(valid.sum()),'reference_relative_magnitude_floor':threshold,
            'reference_smoothing_sigma_pixels':radius,
            'coil_normalization':'per-pixel root-sum-of-squares with one shared complex phase',
            'coil_minimum_magnitude_in_survey':percentiles(magnitude[valid]),
            'image_support_conditioned_on_actual_calibration':True}
    return SensitivityMaps(sensitivity,valid,magnitude,image,report)


@dataclass(frozen=True)
class ParallelResult:
    full_image: np.ndarray
    support: np.ndarray
    alias_image: np.ndarray
    physical_condition: np.ndarray
    variance_gain: np.ndarray
    residual: np.ndarray
    forward_residual: np.ndarray
    summary: dict


def _alias_groups(height,width,stride):
    section=height//stride
    y=np.arange(section)[:,None,None]+np.arange(stride)[None,:,None]*section
    x=np.arange(width)[None,None,:]
    return y,x


def _physical_sensitivity(survey,rx,stride,residue):
    coils,height,width=survey.sensitivity.shape
    y,x=_alias_groups(height,width,stride)
    maps=survey.sensitivity[:,y,x].transpose(1,3,0,2)
    # In centered storage the residue is relative to ky=0, not row index zero.
    effective=(residue-height//2)%stride
    phase=np.exp(-2j*np.pi*effective*np.arange(stride)/stride)
    weighted=maps*phase
    supported=survey.support[y,x].all(axis=1)
    weighted=np.einsum('ij,yxjs->yxis',rx.whitening,weighted,optimize=True)
    return weighted,supported


def _solve_groups(matrices,observation,reference_support,regularization,limit):
    u,singular,vh=np.linalg.svd(matrices,full_matrices=False)
    rank=matrices.shape[-1]
    strongest=singular[...,0]
    weakest=singular[...,-1]
    cond=np.divide(strongest,weakest,out=np.full_like(strongest,np.inf),where=weakest>0.)
    usable=reference_support & np.isfinite(cond) & (cond<=limit) & (strongest>0.)
    strength=regularization*strongest
    denominator=singular**2+strength[...,None]**2
    inverse=np.divide(singular,denominator,out=np.zeros_like(singular),where=(denominator>0.))
    uapplied=np.einsum('...mi,...m->...i',np.conj(u),observation,optimize=True)
    coeff=(inverse*uapplied)[...,None]
    estimate=(np.swapaxes(np.conj(vh),-2,-1)@coeff)[...,0]
    predicted=(matrices@estimate[...,None])[...,0]
    residual=np.linalg.norm(predicted-observation,axis=-1)/np.sqrt(matrices.shape[-2])
    noise=np.sum(abs(vh)**2*inverse[...,None]**2,axis=-2)/rank
    return estimate,usable,cond,residual,np.sqrt(noise)


def _to_full(values,shape,dtype):
    height,width=shape
    if values.ndim==2:
        repeats=height//values.shape[0]
        return np.tile(values,(repeats,1)).astype(dtype,copy=False)
    return np.moveaxis(values,2,0).reshape(height,width).astype(dtype,copy=False)


def _forward_evidence(image,survey,native,mask):
    from .fourier import forward
    recovered=forward(survey.sensitivity*image)
    residual=np.sqrt(np.mean(np.abs(recovered-native)**2,axis=0))
    accepted=mask.all(axis=0)
    native_signal=np.abs(native[mask])
    denom=np.linalg.norm(native_signal)
    return residual,{'original_shared_residual_rms':float(np.sqrt(np.mean(residual[accepted]**2))),
                     'expected_input_relative_residual':float(np.linalg.norm((recovered-native)[mask])/denom) if denom else None,
                     'evaluated_motion_free_measurement_is_on_retained_complex_samples':True}


def parallel_recovery(capture,settings):
    echo=native_echo(capture,settings)
    raw,support=canonical(capture,echo)
    pattern=detect_regular_lines(support)
    if not pattern or pattern[0]<=1:
        raise InputError('Parallel recovery requires a regularly decimated whole phase-row set shared by the original coils.')
    stride,residue=pattern
    if stride>capture.coils:
        raise InputError('The number of contributing coil signals is lower than the true number of foldover sites.')
    survey=coil_survey(capture,settings)
    noise=fit_noise(capture,settings)
    image=inverse(raw)
    aliased=apply_whitening(image,noise)*stride
    section=capture.shape[0]//stride
    collapsed=_coils_along_rows(aliased[:,:section])
    matrices,reference_support=_physical_sensitivity(survey,noise,stride,residue)
    regularization=number(settings.get('parallel_regularization',.035),'Parallel regularization fraction',0.,.8)
    limit=number(settings.get('parallel_condition_limit',18.),'Maximum locally qualified condition number',1.,10000.)
    result,accepted,cond,residual,variance=_solve_groups(matrices,collapsed,reference_support,regularization,limit)
    output=_to_full(np.where(accepted[...,None],result,0.),capture.shape,complex)
    keep=_to_full(accepted,capture.shape,bool)
    condition=_to_full(cond,capture.shape,float)
    residual_image=_to_full(residual,capture.shape,float)
    noise_gain=_to_full(variance,capture.shape,float)
    forward_residual,forward_receipt=_forward_evidence(output,survey,raw,support)
    report={'echo_index':echo,'measured_acceleration':stride,'native_phase_row_residue':residue,
            'observed_line_stride_is_verified_from_originals':True,
            'total_alias_equations':int(accepted.size),'qualified_alias_equations':int(accepted.sum()),
            'independent_survey_qualified_groups':int(reference_support.sum()),
            'regularization_fraction':regularization,'selected_condition_ceiling':limit,
            'original_fraction_acquired':float(support.mean()),
            'supported_condition_p05_p50_p95':percentiles(cond[accepted]),
            'supported_noise_gain_p05_p50_p95':percentiles(noise_gain[keep]),
            'observed_receiver_equation_residual':percentiles(residual[accepted]),
            'calibration_receipt':survey.report,'noise_receipt':noise.report,
            'verification_of_retained_complex_values':forward_receipt,
            'point_spread_induced_values_are_separate_from_original_coverage':True}
    return ParallelResult(output,keep,root_sum_square(image),condition,noise_gain,residual_image,forward_residual,report)
