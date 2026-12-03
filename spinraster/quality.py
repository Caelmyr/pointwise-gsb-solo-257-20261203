"""Evaluate material contrast, sampled edges and physical geometry on phantom acquisitions."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates,maximum_filter
from scipy.optimize import linear_sum_assignment

from .fourier import image
from .receiver import fit_noise
from .values import Crop,InputError,integer,number,percentiles,series


@dataclass(frozen=True)
class ContrastImage:
    magnitude: np.ndarray
    spatial_support: np.ndarray
    targets: np.ndarray
    background: np.ndarray
    difference: float
    repeatable_units: float
    report: dict


def _box(default,opts,key,shape):
    descriptor=opts.get(key,default)
    return Crop.parse({'window':descriptor},shape,minimum_rows=2,minimum_cols=2)


def _default_region(capture,kind):
    height,width=capture.shape
    if capture.experiment=='bandwidth' and height==64 and width==64:
        return [34,39,31,36] if kind=='signal' else [40,44,30,37]
    if kind=='signal':
        return [height//2-height//10,height//2+height//10,width//2-width//10,width//2+width//10]
    return [height*3//4,height-height//10,width//2-width//10,width//2+width//10]


def _rectangle(capture,settings,valid,key,kind):
    crop=_box(_default_region(capture,kind),settings,key,capture.shape)
    plane=np.zeros(capture.shape,dtype=bool)
    plane[crop.slices]=True
    minimum=int(np.ceil(plane.sum()*.70))
    offered=plane&valid
    if offered.sum()<minimum:
        raise InputError(f'The {kind} window has too little reconstructed physical support.')
    return offered,crop


def _roi_record(values,roi,crop):
    data=values[roi]
    return {'actual_region_rc':crop.as_list(),'expected_grid_pixels':crop.rows*crop.columns,
            'supported_image_pixels':int(data.size),'mean_receiver_units':float(data.mean()),
            'standard_deviation_receiver_units':float(data.std(ddof=1)),'quantiles_receiver_units':percentiles(data)}


def local_contrast(capture,settings):
    reconstructed=image(capture,settings)
    magnitude=reconstructed.magnitude
    support=reconstructed.signal_support
    target,box1=_rectangle(capture,settings,support,'target_roi','signal')
    background,box2=_rectangle(capture,settings,support,'background_roi','background')
    if (target&background).any():
        raise InputError('Signal and independent background windows must be disjoint.')
    first=_roi_record(magnitude,target,box1)
    second=_roi_record(magnitude,background,box2)
    difference=first['mean_receiver_units']-second['mean_receiver_units']
    scale=second['standard_deviation_receiver_units']
    if scale<=1e-12:
        raise InputError('The actual comparison background has no quantifiable sample variation.')
    noise_sigma=None
    if 'noise' in capture.arrays:
        noise=fit_noise(capture,settings)
        noise_sigma=float(np.sqrt(np.trace(noise.covariance).real/(2*capture.coils)))
    contrast=difference/scale
    pooled=np.hypot(first['standard_deviation_receiver_units']/np.sqrt(first['supported_image_pixels']),
                    scale/np.sqrt(second['supported_image_pixels']))
    report={'actual_target':first,'actual_separate_background':second,
            'observed_contrast_receiver_units':difference,'background_normalized_contrast':contrast,
            'nominal_independent_sample_standard_error_units':float(pooled),
            'independent_receiver_complex_noise_component_rms':noise_sigma,
            'interpretation':'observed ROI contrast relative to actual background variation; residual structure can contribute',
            'cartesian_support_receipt':reconstructed.summary}
    return ContrastImage(magnitude,support,target,background,difference,contrast,report)


@dataclass(frozen=True)
class SurveyResult:
    magnitude: np.ndarray
    candidate_markers: np.ndarray
    expected_markers: np.ndarray
    accepted_sources: np.ndarray
    report: dict


def _subpixel(signal,y,x):
    height,width=signal.shape
    if not (1<=y<height-1 and 1<=x<width-1):
        return float(y),float(x)
    center=float(signal[y,x])
    yline=signal[y-1:y+2,x]
    xline=signal[y,x-1:x+2]
    innovations=[]
    for triplet in (yline,xline):
        left,mid,right=triplet
        denominator=float(left-2*mid+right)
        offset=float(.5*(left-right)/denominator) if abs(denominator)>1e-12 else 0.
        innovations.append(float(np.clip(offset,-.5,.5)))
    return y+innovations[0],x+innovations[1]


def _locate_peaks(magnitude,band,threshold,region):
    known=region&magnitude.astype(bool)
    if not known.any():
        return np.empty((0,2))
    window=np.where(known,magnitude,0.)
    candidates=known&(window>=threshold)&(window>=maximum_filter(window,size=2*band+1,mode='constant'))
    samples=np.argwhere(candidates)
    if samples.size==0:
        return np.empty((0,2))
    values=magnitude[candidates]
    candidate_indices=np.argsort(-values)[:64]
    return np.asarray([_subpixel(magnitude,int(samples[k,0]),int(samples[k,1])) for k in candidate_indices])


def _survey_region(capture,survey,settings):
    y,x=np.indices(capture.shape)
    radius=number(settings.get('survey_search_radius_pixels',7.),'Largest physical marker search radius in pixels',1.,40.)
    result=np.zeros(capture.shape,dtype=bool)
    for row,col,*_ in survey:
        result|=(y-row)**2+(x-col)**2<=radius**2
    return result


def survey_geometry(capture,settings):
    if 'survey' not in capture.arrays:
        raise InputError('Load independent surveyed phantom marker positions.')
    view=image(capture,settings)
    scout=capture.arrays['survey']
    points_rc=scout[:,:2]
    allowed=_survey_region(capture,scout,settings)&view.signal_support
    threshold=number(settings.get('survey_peak_fraction',.50),'Marker magnitude as fraction of scout peak',.05,.98)
    reference=np.max(view.magnitude[allowed]) if allowed.any() else np.inf
    half=integer(settings.get('survey_peak_separation_pixels',2),'Minimum detected marker separation radius',1,16)
    candidates=_locate_peaks(view.magnitude,half,threshold*reference,allowed)
    height,width=capture.shape
    dx=capture.prescription.field_x_mm/width
    dy=capture.prescription.field_y_mm/height
    match=np.full(len(scout),-1,dtype=int)
    physical=scout[:,2:4]
    if len(candidates):
        converted=np.stack((candidates[:,1]*dx+capture.x_mm[0],
                            candidates[:,0]*dy+capture.y_mm[0]),axis=1)
        residual=np.linalg.norm(physical[:,None,:]-converted,axis=-1)
        k,v=linear_sum_assignment(residual)
        match[k]=v
    else:
        converted=np.empty((0,2))
        residual=np.empty((len(scout),0))
    accepted=np.zeros(capture.shape,dtype=bool)
    picked=np.zeros(capture.shape,dtype=bool)
    expected=np.zeros(capture.shape,dtype=bool)
    for y,x in points_rc:
        i,j=np.rint([y,x]).astype(int)
        expected[min(i,height-1),min(j,width-1)]=True
    reference_results=[]
    for i,independent in enumerate(scout):
        j=match[i]
        occurred=j>=0
        error=float(residual[i,j]) if occurred else None
        passes=bool(occurred and error<=independent[4])
        if occurred:
            y,x=np.rint(candidates[j]).astype(int)
            y,x=min(y,height-1),min(x,width-1)
            picked[y,x]=True
            accepted[y,x]=passes
        output={'survey_source_index':i,'expected_actual_position_mm':independent[2:4].tolist(),
                'window_seed_rc':independent[:2].tolist(),'physical_tolerance_mm':float(independent[-1]),
                'one_distinct_image_peak_available':bool(occurred),
                'native_subpixel_detected_rc':candidates[j].tolist() if occurred else None,
                'native_measured_position_mm':converted[j].tolist() if occurred else None,
                'measurement_error_mm':error,'within_independent_calibration_tolerance':passes}
        reference_results.append(output)
    report={'measured_independent_markers':len(scout),'detected_distinct_image_candidate_peaks':len(candidates),
            'marks_accepted_under_true_survey_tolerance':sum(x['within_independent_calibration_tolerance'] for x in reference_results),
            'markers_without_distinct_image_peak':int((match<0).sum()),'marker_search_radius_pixels':settings.get('survey_search_radius_pixels',7.),
            'same_detected_original_peak_cannot_be_used_twice':True,'per_independent_survey_mark':reference_results,
            'acquired_bandwidth_hz_per_pixel':capture.prescription.readout_bandwidth_hz_per_pixel}
    return SurveyResult(view.magnitude,picked,expected,accepted,report)


def guard_compatibility(first,second):
    if first.sha256==second.sha256:
        raise InputError('Choose a genuinely independent original scan.')
    if first.phantom!=second.phantom or first.experiment!=second.experiment:
        raise InputError('Select two captures of the same declared physical phantom and experiment.')
    if first.shape!=second.shape or not np.allclose(first.x_mm,second.x_mm,atol=1e-9) or not np.allclose(first.y_mm,second.y_mm,atol=1e-9):
        raise InputError('Compare separately acquired images in a common declared physical reconstruction grid.')


@dataclass(frozen=True)
class VisitComparison:
    reference: np.ndarray
    returned: np.ndarray
    difference: np.ndarray
    fraction: np.ndarray
    support: np.ndarray
    stable: np.ndarray
    report: dict


def image_return(first,second,settings):
    guard_compatibility(first,second)
    left=image(first,settings)
    alt=settings|{'echo':settings.get('repeat_echo',0),'coil':settings.get('return_coil',0)}
    right=image(second,alt)
    max_amp=max(left.magnitude.max(),right.magnitude.max())
    threshold=number(settings.get('return_image_floor',.08),'Minimum reference image scale fraction',.001,.85)
    usable=(left.signal_support&right.signal_support)&((left.magnitude+right.magnitude)*.5>=max_amp*threshold)
    difference=right.magnitude-left.magnitude
    scale=(right.magnitude+left.magnitude)*.5
    normalized=np.divide(difference,scale,out=np.zeros_like(scale),where=usable&(scale>0.))
    limit=number(settings.get('return_allowed_relative_signal_change',.18),'Maximum symmetrized magnitude change',.002,2.)
    verified=usable&(abs(normalized)<=limit)
    settings_match=(first.prescription.readout_bandwidth_hz_per_pixel==second.prescription.readout_bandwidth_hz_per_pixel
                    and first.prescription.phase_encode_sign==second.prescription.phase_encode_sign)
    coil_count_match=first.coils==second.coils
    exact_both=left.summary['all_original_cartesian_samples_present'] and right.summary['all_original_cartesian_samples_present']
    report={'native_pixel_spacing_and_origin_agree':True,'original_first_sha256':first.sha256,'original_return_sha256':second.sha256,
            'same_receive_bandwidth_and_direction':settings_match,'receiver_counts_equal':coil_count_match,
            'whole_original_matrix_in_both_visits':exact_both,'both_visit_supported_material_pixels':int(usable.sum()),
            'shared_pixels_in_signal_agreement':int(verified.sum()),'shared_pixels_with_actual_magnitude_conflict':int((usable&~verified).sum()),
            'first_and_return_original_acquired_bandwidths_hz_per_pixel':
                   [first.prescription.readout_bandwidth_hz_per_pixel,second.prescription.readout_bandwidth_hz_per_pixel],
            'selected_magnitude_limit':limit,'relative_actual_signal_change':percentiles(normalized[usable]),
            'rms_readback_units':float(np.sqrt(np.mean(difference[usable]**2))) if usable.any() else None,
            'eligible_stability_claim':bool(settings_match and coil_count_match and exact_both and usable.any()),
            'common_coordinates_are_declared_acquisition_grid_without_automatic_placement_fit':True,
            'warnings':['Acquisition settings differ'] if not settings_match else []}
    return VisitComparison(left.magnitude,right.magnitude,difference,normalized,usable,verified,report)


@dataclass(frozen=True)
class BandwidthComparison:
    first: ContrastImage
    second: ContrastImage
    first_survey: SurveyResult
    second_survey: SurveyResult
    report: dict


def contrast_and_geometry(first,returned,settings):
    guard_compatibility(first,returned)
    bandwidths=[item.prescription.readout_bandwidth_hz_per_pixel for item in (first,returned)]
    if bandwidths[0]==bandwidths[1]:
        raise InputError('This comparison needs independently recorded different readout bandwidths.')
    a=local_contrast(first,settings)
    b=local_contrast(returned,settings|{'echo':settings.get('repeat_echo',0)})
    fa=survey_geometry(first,settings)
    fb=survey_geometry(returned,settings|{'echo':settings.get('repeat_echo',0)})
    read={'first_and_return_actual_bandwidth_hz_per_pixel':bandwidths,
          'physical_marker_candidate_counts':[fa.report['detected_distinct_image_candidate_peaks'],fb.report['detected_distinct_image_candidate_peaks']],
          'actual_target_background_contrasts':[a.repeatable_units,b.repeatable_units],
          'independent_survey_accept_counts':[fa.report['marks_accepted_under_true_survey_tolerance'],fb.report['marks_accepted_under_true_survey_tolerance']],
          'first_contrast':a.report,'returned_contrast':b.report,'first_survey':fa.report,'returned_survey':fb.report,
          'no_unobserved_original_samples_are_used_as_readout':True}
    return BandwidthComparison(a,b,fa,fb,read)


def line_profile(capture,settings):
    out=image(capture,settings)
    ny,nx=capture.shape
    a=series(settings.get('profile_start_rc',[ny//2,nx//5]),'Physical profile start [row,column]',2,2)
    b=series(settings.get('profile_stop_rc',[ny//2,nx*4//5]),'Physical profile stop [row,column]',2,2)
    start=np.array([number(a[0],'Start row',0,ny-1),number(a[1],'Start column',0,nx-1)])
    stop=np.array([number(b[0],'Stop row',0,ny-1),number(b[1],'Stop column',0,nx-1)])
    steps=integer(settings.get('profile_points',120),'Number of physical sampled profile positions',8,1000)
    delta=stop-start
    mm=delta*np.asarray([capture.prescription.field_y_mm/ny,capture.prescription.field_x_mm/nx])
    real_length=float(np.linalg.norm(mm))
    if real_length<1e-6:
        raise InputError('Use two distinct physical endpoints.')
    path=np.linspace(start,stop,steps).T
    acquired=map_coordinates(out.signal_support.astype(float),path,order=1,mode='constant',cval=0.,prefilter=False)>=1.-1e-10
    signal=map_coordinates(out.magnitude,path,order=1,mode='nearest',prefilter=False)
    axis=np.linspace(0.,real_length,steps)
    gradients=np.gradient(signal,axis)
    verified=acquired.copy()
    verified[1:-1]&=acquired[:-2]&acquired[2:]
    return signal,gradients,verified,axis,{'physical_profile_extent_mm':real_length,
             'chosen_raw_pixel_grid_endpoints_rc':[start.tolist(),stop.tolist()],
             'measured_profile_points':int(acquired.sum()),'derivative_neighbor_supported_points':int(verified.sum()),
             'sampled_original_echo':out.summary['echo_index'],'physical_gradient_receiver_units_per_mm':percentiles(gradients[verified])}
