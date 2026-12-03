"""Resolve the observed native field branch from independently delayed field echoes."""

from dataclasses import dataclass

import numpy as np

from .quality import guard_compatibility
from .values import InputError,number,percentiles


def _phase_source(capture,settings):
    native=capture.arrays.get('field_echo')
    if native is None:
        raise InputError('Each selected field observation requires its separate raw complex echo pair.')
    timestamps=capture.arrays['field_echo_seconds']
    dt=float(timestamps[1]-timestamps[0])
    product=native[1]*native[0].conj()
    magnitude=np.sqrt(abs(product))
    common=capture.arrays['field_echo_support'].all(axis=0)
    observed=magnitude[common]
    if observed.size==0:
        raise InputError('The field echo pair has no shared observed image support.')
    threshold=number(settings.get('field_joint_minimum_amplitude',.09),'Relative measured field echo quality floor',.005,.95)
    selected=common&(magnitude>=threshold*observed.max())&(magnitude>0.)
    phase=np.angle(product)
    noise_level=capture.prescription.known_noise_density
    nominal=np.divide(np.sqrt(2.)*noise_level,magnitude,out=np.full(magnitude.shape,np.pi),where=selected)
    return phase/(2*np.pi*dt),selected,nominal/(2*np.pi*dt),dt,timestamps


def _branches(value,span,lo,hi):
    low=np.ceil((lo-value)/span).astype(int)
    high=np.floor((hi-value)/span).astype(int)
    return low,high


def _search(minimum,maximum,left,right,error_factor,absolute_tolerance):
    x,sx,ex,dt1,_=left
    y,sy,ey,dt2,_=right
    f=1./dt1
    g=1./dt2
    first_lo,first_hi=_branches(x,f,minimum,maximum)
    second_lo,second_hi=_branches(y,g,minimum,maximum)
    if (maximum-minimum)*max(dt1,dt2)>24:
        raise InputError('The independently declared field range admits too many possible phase branches.')
    common=sx&sy
    candidates=np.zeros(x.shape,np.int16)
    best=np.full(x.shape,np.inf)
    fitted=np.zeros(x.shape)
    second_min=np.full(x.shape,np.inf)
    second_max=np.full(x.shape,-np.inf)
    var_a=np.maximum(ex**2,1e-16)
    var_b=np.maximum(ey**2,1e-16)
    uncertainty=np.sqrt(var_a+var_b)
    half=error_factor*uncertainty+absolute_tolerance
    for k in range(int(np.min(first_lo)),int(np.max(first_hi))+1):
        one=x+k*f
        eligible=common&(k>=first_lo)&(k<=first_hi)
        for l in range(int(np.min(second_lo)),int(np.max(second_hi))+1):
            two=y+l*g
            degree=abs(one-two)
            selected=eligible&(l>=second_lo)&(l<=second_hi)&(degree<=half)
            centre=(one*var_b+two*var_a)/(var_a+var_b)
            change=selected&(degree<best)
            best[change]=degree[change]
            fitted[change]=centre[change]
            candidates+=selected
            second_min[selected]=np.minimum(second_min[selected],centre[selected])
            second_max[selected]=np.maximum(second_max[selected],centre[selected])
    spread=np.zeros(x.shape)
    spread[candidates>0]=(second_max-second_min)[candidates>0]
    return fitted,candidates,best,common,spread


@dataclass(frozen=True)
class FieldBranches:
    frequency: np.ndarray
    accepted: np.ndarray
    actual_joint_support: np.ndarray
    branch_count: np.ndarray
    nearest_mismatch_hz: np.ndarray
    hypothesis_width_hz: np.ndarray
    report: dict


def common_field(a,b,options):
    guard_compatibility(a,b)
    u=_phase_source(a,options)
    v=_phase_source(b,options)
    if abs(u[3]-v[3])<1e-7:
        raise InputError('Field branch comparison needs genuinely different observed echo separation times.')
    lo=number(options.get('joint_physical_field_min_hz',-300.),'Minimum independently plausible B0 offset Hz',-50000,50000)
    hi=number(options.get('joint_physical_field_max_hz',300.),'Maximum independently plausible B0 offset Hz',-50000,50000)
    if lo>=hi:
        raise InputError('Independently plausible field limits need an increasing interval.')
    factor=number(options.get('joint_field_uncertainty_factor',3.),'Joint reconstructed phase measurement errors',.05,12.)
    drift=number(options.get('joint_field_allowed_instrument_drift_hz',.4),'Measured field reproduction allowance Hz',0.,40.)
    fields,count,residual,common,span=_search(lo,hi,u,v,factor,drift)
    selected=common&(count==1)
    multi=common&(count>1)
    report={'first_independent_original_echo_clock_s':u[4].tolist(),
          'second_independent_original_echo_clock_s':v[4].tolist(),
          'first_and_reproducible_field_alias_period_hz':[1/u[3],1/v[3]],
          'physical_report_range_hz':[lo,hi],'separate_field_uncertainty_multiple':factor,
          'allowed_single_field_return_drift_hz':drift,'genuinely_observed_common_field_pixels':int(common.sum()),
          'unique_joint_field_candidates':int(selected.sum()),'unresolved_distinct_field_candidates':int(multi.sum()),
          'shared_originals_with_no_compatible_branch':int((common&(count==0)).sum()),
          'first_only_original_supported':int((u[1]&~v[1]).sum()),
          'returned_only_original_supported':int((v[1]&~u[1]).sum()),
          'actual_common_field_hz_quantiles':percentiles(fields[selected]),
          'possible_but_unresolved_separation_hz':percentiles(span[multi]),
          'fitted_phase_replay_difference_hz':percentiles(residual[selected]),
          'no_spatial_jump_or_global_unwrap_is_forced_on_disconnected_originals':True}
    return FieldBranches(fields,selected,common,count,residual,span,report)
