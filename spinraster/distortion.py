"""Calibrated MR field offsets, invertibility, and physical fiducial reconciliation."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from .fourier import image
from .values import InputError,finite_or_none,number,option,percentiles


@dataclass(frozen=True)
class MeasuredField:
    hertz: np.ndarray
    mask: np.ndarray
    raw_phase: np.ndarray
    alias_period_hz: float
    receipt: dict


def frequency_field(capture,settings):
    if 'field_echo' not in capture.arrays:
        raise InputError('A separate two-echo field acquisition is required.')
    raw=capture.arrays['field_echo']
    valid=capture.arrays['field_echo_support'].all(axis=0)
    times=capture.arrays['field_echo_seconds']
    delta=float(np.diff(times)[0])
    product=raw[1]*raw[0].conj()
    amplitude=np.sqrt(abs(product))
    phase=np.angle(product)
    minimum=number(settings.get('field_amplitude_fraction',.16),'Fraction for independent phase reference amplitude',.01,.98)
    max_strength=np.max(amplitude[valid]) if valid.any() else 0.
    keep=valid&(amplitude>=minimum*max_strength)&(amplitude>0.)
    max_absolute=number(settings.get('field_absolute_bound_hz',.46/delta),'Independently declared maximum absolute B0 offset',.001,1e5)
    principal=phase/(2*np.pi*delta)
    period=1./delta
    # Only one integer phase branch is defensible when the supplied physical bound
    # admits exactly one candidate. Mask gaps are not bridged by unwrapping.
    low=np.ceil((-max_absolute-principal)/period)
    high=np.floor((max_absolute-principal)/period)
    branches=np.where(high>=low,high-low+1,0)
    unique=keep&(branches==1)
    fitted=np.where(unique,principal+low*period,0.)
    report={'field_original_echo_seconds':times.tolist(),'field_actual_elapsed_seconds':delta,
            'unambiguous_symmetric_principal_span_hz':period*.5,'possible_branch_separation_hz':period,
            'field_assumed_independent_offset_magnitude_hz':max_absolute,
            'native_shared_echo_pixels':int(valid.sum()),'frequency_field_supported_pixels':int(unique.sum()),
            'measured_but_multiple_frequency_branches':int((keep&(branches>1)).sum()),
            'measured_but_no_qualified_offset':int((keep&(branches==0)).sum()),
            'retained_field_p05_p50_p95_hz':percentiles(fitted[unique]),
            'original_mask_is_retained_for_field_and_geometry':True}
    return MeasuredField(fitted,unique,phase,period,report)


@dataclass(frozen=True)
class GeometryImage:
    corrected: np.ndarray
    input_image: np.ndarray
    support: np.ndarray
    displacement_px: np.ndarray
    inverse_jacobian: np.ndarray
    folds: np.ndarray
    report: dict


def _direction(capture,settings):
    direction=option(settings.get('warp_dimension','phase'),'Displacement axis',('phase','read'))
    return (0,capture.prescription.phase_blip_hz_per_pixel,capture.prescription.phase_encode_sign) if direction=='phase' else (
        1,capture.prescription.readout_bandwidth_hz_per_pixel,1)


def _derivative_supported(values,valid,direction):
    derivative=np.gradient(values,axis=direction)
    other=np.moveaxis(valid,direction,0)
    good=np.zeros_like(other)
    good[1:-1]=other[:-2]&other[1:-1]&other[2:]
    return derivative,np.moveaxis(good,0,direction)


def _support_bilinear(mask,coordinates):
    value=map_coordinates(mask.astype(float),coordinates,order=1,mode='constant',cval=0.,prefilter=False)
    return value>=1.-1e-9


def _interpolate_grid(field,coords,order=1):
    if np.iscomplexobj(field):
        return _interpolate_grid(field.real,coords,order)+1j*_interpolate_grid(field.imag,coords,order)
    return map_coordinates(field,coords,order=order,mode='constant',cval=0.,prefilter=False)


def _read_at(grid,valid,row,col):
    coords=np.array([[row],[col]])
    if not _support_bilinear(valid,coords)[0]:
        return None
    return float(_interpolate_grid(grid,coords)[0])


def _positions(capture,row,col):
    ny,nx=capture.shape
    dx=capture.prescription.field_x_mm/nx
    dy=capture.prescription.field_y_mm/ny
    return np.array([capture.x_mm[0]+col*dx,capture.y_mm[0]+row*dy])


def _fiducial_verification(capture,displacement,eligible,axis):
    if 'survey' not in capture.arrays:
        return {'independent_survey_rows':[],'held_real_marks_in_tolerance':0}
    proof=[]
    ny,nx=capture.shape
    pitch=(capture.prescription.field_y_mm/ny) if axis==0 else (capture.prescription.field_x_mm/nx)
    for row,col,expected_x,expected_y,tolerance in capture.arrays['survey']:
        # Held fiducials are indexed by the reported apparent sample. Seek a physical
        # location whose forward phase encoding points to that same measured sample.
        raw_axis=row if axis==0 else col
        candidates=np.linspace(max(0.,raw_axis-18.),min((ny if axis==0 else nx)-1.,raw_axis+18.),145)
        coord=np.stack((candidates,np.full_like(candidates,col))) if axis==0 else np.stack((np.full_like(candidates,row),candidates))
        usable=_support_bilinear(eligible,coord)
        observed=candidates+_interpolate_grid(displacement,coord)
        if len(candidates)>1:
            tolerance_grid=0.5*(candidates[1]-candidates[0])+1e-10
        else:
            tolerance_grid=.10
        native_intersections=np.flatnonzero(usable& (np.abs(observed-raw_axis)<=max(.18,tolerance_grid*1.4)))
        old=_positions(capture,row,col)
        anchor=np.asarray([expected_x,expected_y])
        matched=[]
        for idx in native_intersections:
            true_row=candidates[idx] if axis==0 else row
            true_col=col if axis==0 else candidates[idx]
            current=_positions(capture,true_row,true_col)
            matched.append((float(np.linalg.norm(current-anchor)),current.tolist()))
        if native_intersections.size>1:
            span=float(np.ptp(candidates[native_intersections]))*pitch
        elif native_intersections.size==1:
            span=0.
        else:
            span=None
        # The uncertainty is the visible branch extent. Using a best point alone
        # could pass a physically ambiguous mark.
        largest=max((resid for resid,_ in matched),default=None)
        smallest=min((resid for resid,_ in matched),default=None)
        proof.append({'registered_original_row_and_column':[float(row),float(col)],
                      'measured_independent_physical_xy_mm':anchor.tolist(),'held_tolerance_mm':float(tolerance),
                      'uncorrected_distance_to_real_mark_mm':float(np.linalg.norm(old-anchor)),
                      'qualified_grid_branch_candidates':int(native_intersections.size),
                      'physical_branch_interval_width_mm':span,
                      'closest_corrected_residual_mm':smallest,'largest_corrected_residual_mm':largest,
                      'passes_on_all_supported_candidates':bool(matched and largest<=tolerance)})
    return {'held_real_marks_in_tolerance':sum(row['passes_on_all_supported_candidates'] for row in proof),
            'independent_survey_rows':proof}


def corrected_geometry(capture,settings):
    source=frequency_field(capture,settings)
    reconstructed=image(capture,settings)
    axis,bw,sign=_direction(capture,settings)
    yy,xx=np.indices(capture.shape,dtype=float)
    coordinates=[yy,xx]
    shift=sign*source.hertz/bw
    coordinates[axis]=coordinates[axis]+shift
    columns=np.stack(coordinates)
    grad,connected=_derivative_supported(shift,source.mask,axis)
    derivative=1.+grad
    limit=number(settings.get('minimum_jacobian',.18),'Minimum admissible local forward distortion derivative',.01,1.)
    fold=(derivative<=limit)&connected
    direct=reconstructed.signal_support
    reached=_support_bilinear(direct,columns)
    cover=source.mask&connected&~fold&reached
    intensity=_interpolate_grid(reconstructed.magnitude,columns)
    scaling=option(settings.get('warp_intensity','interpolate'),'Intensity convention',('interpolate','conserve'))
    if scaling=='conserve':
        intensity=intensity*derivative
    observations=_fiducial_verification(capture,shift,cover,axis)
    report=source.receipt|observations|{
            'transform_axis':'phase' if axis==0 else 'readout','original_winding_sign':sign,
            'displacement_scale_hz_per_pixel':bw,'enforced_minimum_local_derivative':limit,
            'native_field_connected_pixels':int(connected.sum()),'apparent_singular_or_folded_points':int(fold.sum()),
            'corrected_bilinear_pixel_support':int(cover.sum()),
            'lost_after_original_grid_boundary':int((source.mask&~reached).sum()),
            'signed_displacement_p05_p50_p95_pixels':percentiles(shift[cover]),
            'applied_intensity_convention':scaling,'capture_fingerprint':capture.sha256}
    return GeometryImage(intensity,reconstructed.magnitude,cover,shift,derivative,fold,report)


@dataclass(frozen=True)
class DirectionRepeat:
    first: GeometryImage
    second: GeometryImage
    common: np.ndarray
    contrast: np.ndarray
    magnitude_change: np.ndarray
    report: dict


def opposing_return(first,second,settings):
    if first.phantom!=second.phantom or first.experiment!=second.experiment:
        raise InputError('Opposing encoding requires independent readouts of the same named phantom and experiment.')
    if first.shape!=second.shape or not (np.allclose(first.x_mm,second.x_mm,atol=1e-8) and
                                          np.allclose(first.y_mm,second.y_mm,atol=1e-8)):
        raise InputError('The first and independent visit must share the same physical reconstruction axes.')
    if first.prescription.phase_encode_sign==second.prescription.phase_encode_sign:
        raise InputError('The independently measured phase encoding directions must actually oppose.')
    alt=settings|{'echo':settings.get('repeat_echo',0)}
    left=corrected_geometry(first,settings|{'warp_dimension':'phase'})
    right=corrected_geometry(second,alt|{'warp_dimension':'phase'})
    common=left.support&right.support
    scale=np.sqrt(.5*(left.corrected**2+right.corrected**2))
    magnitude=right.corrected-left.corrected
    relative=np.divide(magnitude,scale,out=np.zeros_like(scale),where=scale>0)
    limit=number(settings.get('maximum_independent_relative_change',.16),'Maximum relative corrected signal change',.001,4.)
    accepted=common&(abs(relative)<=limit)
    forward_pair=left.displacement_px+right.displacement_px
    stats={'same_physical_grid':True,'common_corrected_pixels':int(common.sum()),
           'only_first_visit_physically_calibrated':int((left.support&~right.support).sum()),
           'only_independent_visit_physically_calibrated':int((right.support&~left.support).sum()),
           'accepted_relative_geometry_result_pixels':int(accepted.sum()),
           'violating_common_relative_signal_pixels':int((common&~accepted).sum()),
           'field_shift_closure_pixels_abs_p05_p50_p95':percentiles(abs(forward_pair[common])),
           'corrected_shared_relative_divergence_quantiles':percentiles(relative[common]),
           'native_independent_acquisition_receipt':[left.report,right.report]}
    return DirectionRepeat(left,right,common,relative,magnitude,stats)
