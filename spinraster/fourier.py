"""Cartesian receive transforms, k-space coverage and impulse-response evidence."""

from dataclasses import dataclass

import numpy as np

from .values import Crop, InputError, integer, option, percentiles


SPATIAL_AXES=(-2,-1)


def forward(image):
    centered=np.fft.ifftshift(image,axes=SPATIAL_AXES)
    return np.fft.fftshift(np.fft.fft2(centered,axes=SPATIAL_AXES,norm='ortho'),axes=SPATIAL_AXES)


def inverse(kspace):
    centered=np.fft.ifftshift(kspace,axes=SPATIAL_AXES)
    return np.fft.fftshift(np.fft.ifft2(centered,axes=SPATIAL_AXES,norm='ortho'),axes=SPATIAL_AXES)


def native_echo(capture,settings):
    return integer(settings.get('echo',0),'Acquired echo index',0,capture.echoes-1)


def native_coil(capture,settings):
    return integer(settings.get('coil',0),'Receiver coil index',0,capture.coils-1)


def chronological_rows(capture,echo):
    observed=capture.arrays['receive_support'][echo].any(axis=(0,2))
    clocks=capture.arrays['shot_seconds'][echo]
    ordered=np.flatnonzero(observed)
    order=np.argsort(clocks[ordered])
    return ordered[order],clocks[ordered][order]


def canonical(capture,echo):
    raw=capture.arrays['receive'][echo]
    support=capture.arrays['receive_support'][echo]
    if capture.prescription.phase_order=='alternating-readout':
        backwards=capture.arrays['readout_direction']<0
        raw=raw.copy()
        support=support.copy()
        raw[:,backwards]=raw[:,backwards,::-1]
        support[:,backwards]=support[:,backwards,::-1]
    return np.where(support,raw,0.),support


@dataclass(frozen=True)
class EncodingSupport:
    native: np.ndarray
    total_by_pixel: np.ndarray
    complete_rows: np.ndarray
    present_rows: np.ndarray
    middle_rows: tuple
    report: dict


def _centre_span(lines):
    centre=len(lines)//2
    if not lines[centre]:
        return centre,centre
    missing=np.flatnonzero(~lines)
    left=missing[missing<centre]
    right=missing[missing>centre]
    start=int(left[-1])+1 if left.size else 0
    stop=int(right[0]) if right.size else len(lines)
    return start,stop


def detect_regular_lines(support):
    """Return the acquired stride/residue only when all coils share whole acquired lines."""
    complete=support.all(axis=(0,2))
    measured=support.any(axis=(0,2))
    if not np.array_equal(complete,measured):
        return None
    count=len(complete)
    for stride in range(1, min(count//2,8)+1):
        if count%stride:
            continue
        for residue in range(stride):
            if np.array_equal(complete,np.arange(count)%stride==residue):
                return stride,residue
    return None


def coverage(capture,options):
    echo=native_echo(capture,options)
    _,valid=canonical(capture,echo)
    instrument_count=valid.sum(axis=0)
    complete=valid.all(axis=(0,2))
    present=valid.any(axis=(0,2))
    inner=_centre_span(complete)
    ordering,seconds=chronological_rows(capture,echo)
    increments=np.diff(seconds)
    regular=detect_regular_lines(valid)
    mask_2d=valid.all(axis=0)
    ny,nx=mask_2d.shape
    crop=Crop.parse(options,(ny,nx))
    inside=mask_2d[crop.slices]
    context={'echo_index':echo,'acquired_echo_seconds':float(capture.arrays['echo_seconds'][echo]),
             'requested_native_window':crop.as_list(),'native_image_matrix_rc':[ny,nx],
             'native_complex_samples':int(valid.size),'observed_complex_samples':int(valid.sum()),
             'native_samples_count_in_crop':int(inside.size),'all_coils_supported_in_crop':int(inside.sum()),
             'fully_sampled_phase_lines':int(complete.sum()),
             'partially_sampled_phase_lines':int((present&~complete).sum()),
             'absent_phase_lines':int((~present).sum()),
             'continuous_original_center_lines':list(inner),
             'cartesian_regular_stride_and_residue':None if regular is None else list(regular),
             'independent_native_phase_order':ordering.tolist(),
             'retained_row_first_last_seconds':[float(seconds[0]),float(seconds[-1])],
             'row_time_increment_quantiles_s':percentiles(increments),
             'radial_kspace_measured_maximum':_radial_coverage(capture,mask_2d),
             'missing_samples_are_never_actual_zero_receiver_readings':True}
    return EncodingSupport(valid,instrument_count,complete,present,inner,context)


def _radial_coverage(capture,mask):
    radius=np.hypot(capture.ky[:,None],capture.kx[None,:])
    bins=np.linspace(0,radius.max(),13)
    outf=[]
    for lower,upper in zip(bins[:-1],bins[1:]):
        slab=(radius>=lower)&(radius<=upper) if upper==bins[-1] else (radius>=lower)&(radius<upper)
        native=int(slab.sum())
        read=int((slab&mask).sum())
        outf.append({'cycles_per_mm_bounds':[float(lower),float(upper)],
                     'expected_native_samples':native,'shared_original_samples':read})
    return outf


def apodization(shape,kind):
    if kind=='none':
        return np.ones(shape)
    if kind=='hann':
        return np.hanning(shape[0])[:,None]*np.hanning(shape[1])[None,:]
    coords=[np.abs((np.arange(n)-n//2)/(n/2.)) for n in shape]
    window=[np.where(coord<.72,1.,.5*(1.+np.cos(np.pi*(coord-.72)/.28))) for coord in coords]
    return window[0][:,None]*window[1][None,:]


def weighted_samples(data,mask,options):
    window=option(options.get('window_function','none'),'Cartesian window function',('none','hann','cosine-edge'))
    weights=apodization(data.shape[-2:],window)
    return np.where(mask,data*weights,0.),window,weights


def root_sum_square(images):
    return np.sqrt(np.sum(np.abs(images)**2,axis=0))


def combine_phase_reference(images,reference,valid):
    energ=np.sum(np.abs(reference)**2,axis=0)
    support=(energ>np.finfo(float).eps)&valid
    projection=np.sum(np.conj(reference)*images,axis=0)
    complex_image=np.divide(projection,energ,out=np.zeros(projection.shape,complex),where=support)
    return complex_image,support


@dataclass(frozen=True)
class CartesianImage:
    coils: np.ndarray
    magnitude: np.ndarray
    complex_image: np.ndarray
    signal_support: np.ndarray
    impulse: np.ndarray
    summary: dict


def _phase_image(images,capture,options):
    ec=images.shape[0]
    chosen=native_coil(capture,options)
    phase_mode=option(options.get('phase_reference','coil'),'Image complex phase reference',('coil','calibrated'))
    if phase_mode=='calibrated':
        from .receiver import coil_survey
        maps=coil_survey(capture,options)
        complex_image,qualified=combine_phase_reference(images,maps.sensitivity,maps.support)
        return complex_image,qualified,phase_mode
    single=images[chosen]
    mask=np.full(single.shape,ec>0)
    return single,mask,phase_mode


def _impulse(mask,weights):
    response=np.abs(inverse(mask.astype(float)*weights))
    return response/max(float(response.max()),np.finfo(float).eps)


def impulse_evidence(impulse,dx,dy):
    height,width=impulse.shape
    centre_y,centre_x=height//2,width//2
    profile_x=impulse[centre_y]
    profile_y=impulse[:,centre_x]
    x_valid=np.flatnonzero(profile_x>=.5)
    y_valid=np.flatnonzero(profile_y>=.5)
    x_width=(x_valid[-1]-x_valid[0]+1)*dx if x_valid.size else None
    y_width=(y_valid[-1]-y_valid[0]+1)*dy if y_valid.size else None
    perimeter=np.ones_like(impulse,dtype=bool)
    perimeter[max(0,centre_y-1):centre_y+2,max(0,centre_x-1):centre_x+2]=False
    outer=impulse[perimeter]
    peak=float(outer.max()) if outer.size else 0.
    return {'central_half_maximum_extent_mm':[x_width,y_width],'largest_away_from_center':peak,
            'energy_fraction_outside_central_three_by_three':float(np.sum(outer**2)/np.sum(impulse**2)),
            'width_with_side_lobes_is_a_sampling_response_not_specimen_size':True}


def image(capture,options,k_override=None):
    echo=native_echo(capture,options)
    raw,mask=canonical(capture,echo)
    if k_override is not None:
        if k_override.shape!=raw.shape:
            raise InputError('Corrected k-space must match the selected original receive rectangle.')
        raw=k_override
    values,window,weights=weighted_samples(raw,mask,options)
    images=inverse(values)
    magnitude=root_sum_square(images)
    complex_image,phase_support,mode=_phase_image(images,capture,options)
    exact=bool(mask.all())
    impulse=_impulse(mask.all(axis=0),weights)
    support=phase_support & (abs(complex_image)>0.)
    spacing_x=capture.prescription.field_x_mm/capture.shape[1]
    spacing_y=capture.prescription.field_y_mm/capture.shape[0]
    report={'echo_index':echo,'echo_delay_s':float(capture.arrays['echo_seconds'][echo]),
            'actual_image_spacing_mm':[spacing_x,spacing_y],'reconstructed_coil_count':capture.coils,
            'window_function':window,'receiver_coordinates_are_canonical_after_declared_row_reversal':True,
            'all_original_cartesian_samples_present':exact,'loaded_phase_reference':mode,
            'observed_source_fraction':float(mask.mean()),
            'temporary_zero_fill_is_unobserved_in_the_native_coverage':not exact,
            'derived_image_requires_original_noise_or_reference_for_quantitative_qualification':True,
            'sampling_impulse':impulse_evidence(impulse,spacing_x,spacing_y)}
    return CartesianImage(images,magnitude,complex_image,support,impulse,report)
