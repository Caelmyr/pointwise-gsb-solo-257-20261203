"""Check complex calibration transfer on retained k-space, using withheld original rows."""

from dataclasses import dataclass

import numpy as np

from .fourier import canonical,forward,inverse,native_echo,root_sum_square
from .quality import guard_compatibility
from .receiver import fit_noise
from .values import Crop,InputError,integer,number,option,percentiles


def _shared_native_channels(a,b):
    names=[name for name in a.coil_labels if name in b.coil_labels]
    if not names:
        raise InputError('The raw transfer needs at least one shared physical receiver ID.')
    return names,[a.coil_labels.index(name) for name in names],[b.coil_labels.index(name) for name in names]


def _separate_training_and_check(capture,support,settings):
    ny,nx=capture.shape
    dy=max(ny//6,2)
    dx=max(nx//6,2)
    default=[ny//2-dy,ny//2+dy,nx//2-dx,nx//2+dx]
    window=Crop.parse({'window':settings.get('complex_training_window',default)},capture.shape,minimum_rows=3,minimum_cols=3)
    all_ref=np.zeros((ny,nx),bool)
    all_ref[window.slices]=True
    interval=integer(settings.get('holdout_phase_row_stride',3),'Reserved original phase row stride',2,max(2,ny//2))
    index=np.arange(ny)
    held=(index-ny//2)%interval==1
    training=support&all_ref&~held[:,None]
    tested=support&held[:,None]
    if training.sum()<8 or tested.sum()<4:
        raise InputError('A source needs observed samples in both its calibration and its separately held phase rows.')
    return window,training,tested


def _fit_gain(a,b,settings):
    policy=option(settings.get('calibration_gain_model','phase-and-scale'),'Receiver transfer model',('phase-only','phase-and-scale'))
    cross=np.sum(a.conj()*b)
    prior=np.vdot(a,a).real
    if prior<=1e-12 or abs(cross)<1e-12:
        raise InputError('The actual retained training channel does not support a common complex gain.')
    magn=abs(cross)/prior if policy=='phase-and-scale' else 1.
    limit=number(settings.get('maximum_hardware_scale_ratio',12.),'Max plausible original hardware gain ratio',1.1,500.)
    if not 1/limit<=magn<=limit:
        raise InputError('A measured receiver transfer gain contradicts the declared physical range.')
    return magn*np.exp(1j*np.angle(cross)),policy


def _bin_noise(capture,channel):
    if 'noise' in capture.arrays:
        observed=fit_noise(capture,{})
        return float(np.sqrt(observed.covariance[channel,channel].real))
    return capture.prescription.known_noise_density*np.sqrt(2.)


def _complex_point_records(restored,actual,eligible,selected,native_capture,native_channel,native_echo_index,limit):
    error=abs(restored-actual)
    eligible=eligible&np.isfinite(error)
    indices=np.argwhere(eligible & selected)
    if len(indices)>limit:
        values=error[eligible & selected]
        indices=indices[np.argsort(-values)[:limit]]
    output=[]
    for row,col in indices:
        original=native_capture.point(native_echo_index,native_channel,int(row),int(col))
        output.append({'readout_cycles_mm':original['read_cycles_per_mm'],
                       'phase_cycles_mm':original['phase_cycles_per_mm'],
                       'original_kspace_rc':[int(row),int(col)],
                       'predicted_complex_real_imag_units':[float(restored[row,col].real),float(restored[row,col].imag)],
                       'held_complex_real_imag_units':[float(actual[row,col].real),float(actual[row,col].imag)],
                       'native_complex_absolute_residual':float(error[row,col])})
    return output


@dataclass(frozen=True)
class RawReplay:
    relative_error: np.ndarray
    normalized_residual: np.ndarray
    common_support: np.ndarray
    training: np.ndarray
    held: np.ndarray
    tested_success: np.ndarray
    residual_image: np.ndarray
    report: dict


def readout_transfer(first,returned,settings):
    guard_compatibility(first,returned)
    echo_a=native_echo(first,settings)
    echo_b=integer(settings.get('readout_return_echo',0),'Independent receiver echo',0,returned.echoes-1)
    times=[float(source.arrays['echo_seconds'][index]) for source,index in ((first,echo_a),(returned,echo_b))]
    tolerance=number(settings.get('complex_transfer_echo_tolerance_s',.0008),'Allowed separate echo delay mismatch',.00001,.1)
    if abs(times[0]-times[1])>tolerance:
        raise InputError('Receiver transfer cannot ignore a substantive difference in actual echo delay.')
    names,icha,ichb=_shared_native_channels(first,returned)
    a,v=canonical(first,echo_a)
    b,w=canonical(returned,echo_b)
    obs=v[icha]&w[ichb]
    m=obs.all(axis=0)
    window,fit,check=_separate_training_and_check(first,m,settings)
    gains=[]
    error_planes=[]
    weight_planes=[]
    all_results=[]
    diagnosis=[]
    magnitude=number(settings.get('maximum_qualified_receiver_sigma',4.),'Maximum independent receiver-noise multiples',.2,12.)
    for name,ind_a,ind_b in zip(names,icha,ichb):
        a_signal=a[ind_a]
        b_signal=b[ind_b]
        coefficient,policy=_fit_gain(a_signal[fit],b_signal[fit],settings)
        predicted=coefficient*a_signal
        discrepancy=predicted-b_signal
        estimated_noise=np.hypot(_bin_noise(first,ind_a)*abs(coefficient),_bin_noise(returned,ind_b))
        expected=np.maximum(np.sqrt(.5*(abs(predicted)**2+abs(b_signal)**2)),estimated_noise*.2)
        distance=np.divide(abs(discrepancy),expected,out=np.zeros(first.shape),where=expected>1e-20)
        relative=abs(discrepancy)/max(estimated_noise,1e-15)
        error_planes.append(distance**2)
        weight_planes.append(relative**2)
        all_results.append(np.where(m,discrepancy,0.))
        within=check&(relative<=magnitude)
        result_points=_complex_point_records(predicted,b_signal,m,check,returned,ind_b,echo_b,6)
        gains.append({'receiver_label':name,'model':policy,'adopted_operator_real_imaginary':[float(coefficient.real),float(coefficient.imag)],
                      'estimated_independent_receiver_error_observed':float(estimated_noise),
                      'held_rows_test_count':int(check.sum()),'native_held_receiver_points_agreeing':int(within.sum()),
                      'held_original_reconstruction_sigma_quantiles':percentiles(relative[check]),
                      'largest_actual_held_native_errors':result_points})
        diagnosis.append(within)
    joint=np.logical_and.reduce(diagnosis)
    sigma=np.sqrt(np.mean(weight_planes,axis=0))
    measured=np.sqrt(np.mean(error_planes,axis=0))
    residual=root_sum_square(inverse(np.stack(all_results)))
    receipt={'physically_common_receiver_names':names,'original_echo_delays_s':times,
             'reserved_actual_complex_samples':int(check.sum()),'support_for_training_points':int(fit.sum()),
             'held_original_rows_never_used_in_fit':True,'fit_kspace_window_rc':window.as_list(),
             'fully_retained_shared_coil_points':int(m.sum()),'true_originals_not_changed_after_comparison':True,
             'held_measurements_with_all_receivers_compatible':int(joint.sum()),
             'true_shared_unmeasured_kspace_points':int((~m).sum()),
             'independent_noise_residual_gate':magnitude,
             'held_complex_replay_error_quantiles_in_noise_units':percentiles(sigma[check]),
             'each_actual_receiver_complex_transfer':gains}
    return RawReplay(measured,sigma,m,fit,check,joint,residual,receipt)
