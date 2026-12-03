"""Validate independent signed-motion images without borrowing a prior wrap choice."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label

from .quality import guard_compatibility
from .values import Crop,InputError,integer,number,percentiles
from .velocity import motion_map,phase_contrast


@dataclass(frozen=True)
class MotionReturn:
    prior: np.ndarray
    present: np.ndarray
    change: np.ndarray
    combined_uncertainty: np.ndarray
    common: np.ndarray
    categories: np.ndarray
    report: dict


def _check_witness_interval(capture,velocity,base_id,confidence):
    source=capture.arrays.get('motion_witness')
    if source is None:
        return {'recorded_mechanically_qualified_window':[],'observed_independent_witness_count':0}
    absolute_count=0
    records=[]
    for y,x,speed,time,uncertainty in source:
        r,c=np.floor([y,x]).astype(int)
        proven=velocity.accepted[r,c]
        value=float(velocity.value[r,c]) if proven else None
        exact=float(velocity.data.sigma_velocity[r,c]) if proven else None
        if proven:
            discrepancy=abs(value-speed)
            width=np.hypot(exact,uncertainty)*confidence
            flag=bool(discrepancy<=width)
        else:
            discrepancy=width=None
            flag=False
        absolute_count+=flag
        records.append({'actual_source_role':base_id,'native_image_rc':[int(r),int(c)],
              'independent_mechanical_time_s':float(time),'independent_speed_m_s':float(speed),
              'adopted_current_phase_speed_m_s':value,'observed_discrepancy_m_s':discrepancy,
              'coincident_measured_error_bound_m_s':width,'independent_witness_agrees':flag})
    return {'recorded_mechanically_qualified_window':records,'observed_independent_witness_count':absolute_count}


def _regional_burden(connected,return_values,limit):
    labels,n=label(connected)
    output=[]
    for k in range(1,n+1):
        zone=labels==k
        if zone.sum()<limit:
            continue
        rows,cols=np.nonzero(zone)
        output.append({'physical_changed_region_native_frame_rc':[int(rows.min()),int(rows.max()+1),int(cols.min()),int(cols.max()+1)],
             'truly_changed_native_pixel_count':int(zone.sum()),
             'velocity_residual_summary_m_s':percentiles(return_values[zone])})
    return sorted(output,key=lambda r:-r['truly_changed_native_pixel_count'])[:25]


def independent_motion_return(first,returned,settings):
    guard_compatibility(first,returned)
    first_result=motion_map(first,settings)
    replacement=settings.copy()
    for name in ('first_motion_echo','second_motion_echo','stationary_roi'):
        replacement.pop(name,None)
    if 'return_stationary_roi' in replacement:
        replacement['stationary_roi']=replacement['return_stationary_roi']
    returned_result=motion_map(returned,replacement)
    common=first_result.accepted&returned_result.accepted
    observed=first_result.data.support&returned_result.data.support
    change=returned_result.value-first_result.value
    statistical=np.hypot(first_result.data.sigma_velocity,returned_result.data.sigma_velocity)
    limit=number(settings.get('maximum_physical_velocity_change_m_s',.018),'Physical change threshold (m/s)',.0001,5.)
    uncertainty=number(settings.get('independent_motion_comparison_uncertainty',2.0),'Same physical change interval multiplier',.25,14.)
    low=abs(change)-statistical*uncertainty
    high=abs(change)+statistical*uncertainty
    stable=common&(high<=limit)
    changed=common&(low>limit)
    unresolved=common&~stable&~changed
    code=np.select([stable,changed,unresolved,observed,first_result.data.support,returned_result.data.support],
                   [4,5,3,2,1,6],0).astype(np.uint8)
    min_area=integer(settings.get('minimum_reported_changed_motion_region',4),'Smallest reported real changed area in pixels',1,1024)
    report={'same_phantom_true_axes':True,'unique_both_observation_velocity_pixels':int(common.sum()),
         'stability_within_true_motion_bound_pixels':int(stable.sum()),'verified_changed_motion_pixels':int(changed.sum()),
         'possible_change_due_to_uncertainty_pixels':int(unresolved.sum()),
         'both_phases_but_one_or_more_wrap_choices_unresolved':int((observed&~common).sum()),
         'one_sided_physical_support_from_first_pixels':int((first_result.data.support&~returned_result.data.support).sum()),
         'one_sided_physical_support_from_returned_pixels':int((~first_result.data.support&returned_result.data.support).sum()),
         'independent_velocity_model_p05_p50_p95_m_s':percentiles(change[common]),
         'measured_combined_source_uncertainty_p05_p50_p95_m_s':percentiles(statistical[common]),
         'authorizing_mechanical_originals_first_and_return':[_check_witness_interval(first,first_result,'first',uncertainty),
                                                               _check_witness_interval(returned,returned_result,'return',uncertainty)],
         'connected_changed_regions':_regional_burden(changed,change,min_area),
         'independent_wrap_reconstruction_is_per_visit':True,'physical_motion_change_limit_m_s':limit}
    return MotionReturn(first_result.value,returned_result.value,change,statistical,common,code,report)


@dataclass(frozen=True)
class StationResponse:
    motion: np.ndarray
    sigma: np.ndarray
    valid: np.ndarray
    qualifying: np.ndarray
    report: dict


def roi_summary(capture,settings):
    native=phase_contrast(capture,settings)
    h,w=capture.shape
    window=settings.get('motion_summary_roi',[0,h,0,w])
    region=Crop.parse({'window':window},capture.shape,minimum_rows=3,minimum_cols=3)
    chosen=np.zeros(capture.shape,bool)
    chosen[region.slices]=True
    eligible=chosen&native.support
    level=number(settings.get('maximum_local_motion_noise_m_s',.025),'Maximum local phase motion precision (m/s)',1e-5,2.)
    ready=eligible&(native.sigma_velocity<=level)
    if not eligible.any():
        raise InputError('The requested physical region has no usable original complex source support.')
    range_=.5*native.alias_period
    risk=ready&(range_-abs(native.principal_velocity)<=2.5*native.sigma_velocity)
    trimmed=np.ma.masked_array(native.principal_velocity,mask=~ready)
    physical_x=trimmed.mean(axis=0).filled(np.nan)
    report={'original_roi_rc':region.as_list(),'actual_local_retained_motion_samples':int(eligible.sum()),
            'original_samples_below_selected_motion_noise':int(ready.sum()),
            'original_samples_near_principal_wrap_boundary':int(risk.sum()),
            'sample_median_in_selected_principal_branch_m_s':percentiles(native.principal_velocity[eligible]),
            'measured_motion_noise_quantiles_m_s':percentiles(native.sigma_velocity[eligible]),
            'velocity_minimum_precision_m_s':level,
            'roi_is_checked_before_being_used_as_a_discrete_mechanical_witness':True,
            'mean_by_physical_column_when_qualified_m_s':[float(x) if np.isfinite(x) else None for x in physical_x]}
    return StationResponse(native.principal_velocity,native.sigma_velocity,eligible,ready,report)
