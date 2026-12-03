"""Compare independently sampled MR fields on actual shared physical frequencies."""

from dataclasses import dataclass

import numpy as np

from .fourier import canonical,native_coil,native_echo
from .values import InputError,integer,number,option,percentiles


def _frequency_matches(a,b,tolerance):
    mapped=np.searchsorted(b,a)
    lo=np.clip(mapped-1,0,len(b)-1)
    hi=np.clip(mapped,0,len(b)-1)
    choose=np.where(abs(a-b[lo])<=abs(a-b[hi]),lo,hi)
    difference=abs(a-b[choose])
    candidates=np.flatnonzero(difference<=tolerance)
    indices={}
    for item in candidates:
        right=int(choose[item])
        existing=indices.get(right)
        if existing is None or difference[item]<difference[existing]:
            indices[right]=int(item)
    if not indices:
        empty=np.empty(0,dtype=int)
        return empty,empty,np.empty(0),np.empty(0)
    right=np.asarray(sorted(indices))
    left=np.asarray([indices[item] for item in right])
    return left,right,.5*(a[left]+b[right]),difference[left]


def _separate_echoes(first,returned,options):
    base=native_echo(first,options)
    second=integer(options.get('repeat_echo',0),'Returned physical echo index',0,returned.echoes-1)
    one=float(first.arrays['echo_seconds'][base])
    two=float(returned.arrays['echo_seconds'][second])
    tolerance=number(options.get('matching_bands_echo_tolerance_s',.001),'Allowed two-readout echo delay mismatch',1e-7,.1)
    if abs(one-two)>tolerance:
        raise InputError('Matched wave numbers need genuinely comparable physical echo delays.')
    return base,second,[one,two]


def _choose_grid(first,returned,settings):
    physical=[]
    maximum=integer(settings.get('maximum_analysis_grid_side',144),'Maximum physical comparison grid samples per axis',16,256)
    stride=number(settings.get('physical_comparison_stride_scale',1.),'Sampling stride relative to coarser recorded pitch',1.,5.)
    for axis_name in ('x_mm','y_mm'):
        a=getattr(first,axis_name)
        b=getattr(returned,axis_name)
        start=max(a[0],b[0])
        stop=min(a[-1],b[-1])
        pixel=max(float(np.median(np.diff(a))),float(np.median(np.diff(b))))*stride
        count=min(int(np.floor((stop-start)/pixel))+1,maximum)
        if count<8:
            raise InputError('There are fewer than eight declared shared physical positions along one reconstruction axis.')
        physical.append(np.arange(count)*pixel+start)
    return tuple(physical)


def _geometry_phase(capture,ky,kx):
    vertical=capture.y_mm[capture.shape[0]//2]
    horizontal=capture.x_mm[capture.shape[1]//2]
    return np.exp(-2j*np.pi*(ky[:,None]*vertical+kx[None,:]*horizontal))


def _coefficient_plane(capture,signal,mask,left,right):
    entry=signal[np.ix_(left,right)]/np.sqrt(signal.size)
    support=mask[np.ix_(left,right)]
    plane=_geometry_phase(capture,capture.ky[left],capture.kx[right])
    return entry*plane,support


def _manual_window(ky,kx,option_):
    if option_=='rectangular':
        return np.ones((len(ky),len(kx)))
    ky_edge=max(abs(ky).max(),1e-15)
    kx_edge=max(abs(kx).max(),1e-15)
    y=.5+.5*np.cos(np.pi*ky/ky_edge)
    x=.5+.5*np.cos(np.pi*kx/kx_edge)
    return y[:,None]*x[None,:]


def _evaluate(physical_x,physical_y,common_x,common_y,spectra):
    left=np.exp(2j*np.pi*physical_y[:,None]*common_y[None,:])
    right=np.exp(2j*np.pi*physical_x[:,None]*common_x[None,:])
    return left @ spectra @ right.T


def _actual_noise_magnitude(reference,calibrated,options):
    scale=number(options.get('common_band_magnitude_floor',.10),'Measured shared-band object cell minimum fraction',.002,.95)
    maximum=max(abs(reference).max(),abs(calibrated).max())
    return (.5*(abs(reference)+abs(calibrated))>=maximum*scale)&(maximum>0.)


@dataclass(frozen=True)
class CommonBand:
    native_first: np.ndarray
    native_return: np.ndarray
    native_support: np.ndarray
    common_x: np.ndarray
    common_y: np.ndarray
    img_first: np.ndarray
    img_return: np.ndarray
    normalized_difference: np.ndarray
    field_support: np.ndarray
    field_x: np.ndarray
    field_y: np.ndarray
    qualified: np.ndarray
    report: dict


def compare(first,returned,options):
    if first.phantom!=returned.phantom or first.experiment!=returned.experiment:
        raise InputError('Two grids must record the same independently declared physical phantom.')
    if first.prescription.phase_encode_sign!=returned.prescription.phase_encode_sign:
        raise InputError('Use separate field-corrected comparison for opposite phase-encoding signs.')
    if first.sha256==returned.sha256:
        raise InputError('A physical comparison requires different original acquisition bytes.')
    base,second,times=_separate_echoes(first,returned,options)
    fcoil=native_coil(first,options)
    name=first.coil_labels[fcoil]
    if name not in returned.coil_labels:
        raise InputError('The primary selected physical receiver is missing from the second acquisition.')
    rcoil=returned.coil_labels.index(name)
    tol=number(options.get('matching_wave_number_tolerance_cycles_mm',1e-7),
               'Allowed exact physical Fourier axis difference in cycles/mm',1e-10,.001)
    f_x,s_x,kx,xdelta=_frequency_matches(first.kx,returned.kx,tol)
    f_y,s_y,ky,ydelta=_frequency_matches(first.ky,returned.ky,tol)
    if min(len(kx),len(ky))<5 or max(abs(kx).min(),abs(ky).min())>tol:
        raise InputError('The two physical grids do not share enough measured wave numbers.')
    u,s=canonical(first,base)
    v,t=canonical(returned,second)
    src_a,ok_a=_coefficient_plane(first,u[fcoil],s[fcoil],f_y,f_x)
    src_b,ok_b=_coefficient_plane(returned,v[rcoil],t[rcoil],s_y,s_x)
    known=ok_a&ok_b
    min_samples=integer(options.get('minimum_measured_shared_fourier_points',24),'Minimum original complex points in common',8,60000)
    if known.sum()<min_samples:
        raise InputError('Insufficient shared original multi-grid Fourier support.')
    xa,ya=_choose_grid(first,returned,options)
    kind=option(options.get('common_band_taper','rectangular'),'Matched original frequency range taper',('rectangular','cosine'))
    taper=_manual_window(ky,kx,kind)
    a=_evaluate(xa,ya,kx,ky,np.where(known,src_a*taper,0.))
    b=_evaluate(xa,ya,kx,ky,np.where(known,src_b*taper,0.))
    good=_actual_noise_magnitude(a,b,options)
    denominator=.5*(abs(a)+abs(b))
    error=np.divide(abs(b)-abs(a),denominator,out=np.zeros_like(denominator),where=good)
    limit=number(options.get('common_band_relative_change_limit',.22),'Matched physical field measured magnitude change limit',.001,1.8)
    calibrated=good&(abs(error)<=limit)
    data_analyzed=int(known.sum())
    original_available=np.size(known)
    raw_energy=float(np.linalg.norm(src_a[known]))
    returned_energy=float(np.linalg.norm(src_b[known]))
    report={'physical_shared_single_receiver':name,'first_and_return_original_echo_delay_s':times,
        'first_original_field_pitch_mm_xy':[float(np.median(np.diff(first.x_mm))),float(np.median(np.diff(first.y_mm)))],
        'independent_original_field_pitch_mm_xy':[float(np.median(np.diff(returned.x_mm))),float(np.median(np.diff(returned.y_mm)))],
        'native_cartesian_common_kx_and_ky_rows':[len(kx),len(ky)],
        'truly_shared_receiver_spectral_points':data_analyzed,'common_lattice_source_fraction':data_analyzed/original_available,
        'first_only_common_lattice_source_points':int((ok_a&~ok_b).sum()),
        'independent_return_only_common_lattice_source_points':int((ok_b&~ok_a).sum()),
        'largest_axis_residual_cycles_mm':float(max(xdelta.max(),ydelta.max())),
        'compared_physical_extent_mm':[[float(xa[0]),float(xa[-1])],[float(ya[0]),float(ya[-1])]],
        'compared_supported_physical_points':int(good.sum()),'qualified_actual_comparison_points':int(calibrated.sum()),
        'achieved_shared_wave_number_bounds_cycles_mm':[[float(kx[0]),float(kx[-1])],[float(ky[0]),float(ky[-1])]],
        'actual_matched_native_complex_energy':[raw_energy,returned_energy],
        'spatial_change_is_computed_on_identical_retained_frequency_coordinates':True,
        'matched_band_magnitude_change_quantiles':percentiles(error[good]),
        'temporary_zero_is_not_a_measured_spectral_coefficient':True}
    return CommonBand(src_a,src_b,known,kx,ky,a,b,error,good,xa,ya,calibrated,report)
