"""Two-echo phase-contrast motion, observable wrap counts and independent witnesses."""

from dataclasses import dataclass

import numpy as np

from .fourier import canonical,inverse
from .receiver import fit_noise
from .values import Crop,InputError,circular,integer,number,percentiles


@dataclass(frozen=True)
class NativeMotion:
    phase: np.ndarray
    principal_velocity: np.ndarray
    sigma_velocity: np.ndarray
    support: np.ndarray
    strength: np.ndarray
    alias_period: float
    report: dict


def _pair(capture,options):
    selected=capture.prescription.reference_echo_pair
    index_a=integer(options.get('first_motion_echo',selected[0]),'Balanced echo',0,capture.echoes-1)
    index_b=integer(options.get('second_motion_echo',selected[1]),'Motion encoded echo',0,capture.echoes-1)
    if index_a==index_b:
        raise InputError('Select independently acquired balanced and motion-encoded echoes.')
    return index_a,index_b


def _normal_phase(products,support,options):
    if 'stationary_roi' not in options:
        return 0.,None
    crop=Crop.parse({'window':options['stationary_roi']},products.shape,minimum_rows=2,minimum_cols=2)
    keep=support[crop.slices]
    if keep.sum()<4:
        raise InputError('The stationary reference needs four held, valid physical pixels.')
    point=products[crop.slices][keep]
    relative=float(abs(point.mean())/(np.mean(abs(point))+1e-20))
    if relative<.65:
        raise InputError('The declared stationary reference lacks consistent actual phase.')
    return float(np.angle(point.mean())),{'real_stationary_roi_rc':crop.as_list(),'supported_points':int(keep.sum()),
                                        'measured_stationary_phase_concentration':relative}


def phase_contrast(capture,settings):
    venc=capture.prescription.velocity_encoding_m_s
    if venc is None:
        raise InputError('Upload a pair with a declared gradient moment expressed as actual VENC.')
    a,b=_pair(capture,settings)
    raw_a,s_a=canonical(capture,a)
    raw_b,s_b=canonical(capture,b)
    common_mask=(s_a&s_b).all(axis=0)
    fraction=float(common_mask.mean())
    coverage=number(settings.get('motion_minimum_native_fraction',.99),'Minimum common complex input support for motion',.1,1.)
    if fraction<coverage:
        raise InputError('A full complex authorized echo pair is needed for this phase-contrast measurement.')
    # A shared raw mask prevents an apparent phase change caused only by differing
    # Fourier support. Coil pair products retain the relative measured phase.
    reference=inverse(np.where(common_mask,raw_a,0.))
    encoded=inverse(np.where(common_mask,raw_b,0.))
    products=np.sum(encoded*reference.conj(),axis=0)
    va=np.sum(abs(reference)**2,axis=0)
    vb=np.sum(abs(encoded)**2,axis=0)
    geom=np.sqrt(va*vb)
    alpha=number(settings.get('motion_signal_floor_fraction',.06),'Fraction of strongest balanced × encoded magnitude',.001,.95)
    support=(geom>=geom.max()*alpha)&(geom>0.)
    phase_offset,stationary=_normal_phase(products,support,settings)
    raw_phase=circular(np.angle(products)-phase_offset)
    mean_noise=capture.prescription.known_noise_density
    recorded=False
    if 'noise' in capture.arrays:
        covariance=fit_noise(capture,settings)
        mean_noise=float(np.sqrt(np.median(np.diag(covariance.covariance).real)/2))
        recorded=True
    a_noise=np.divide(mean_noise**2,va,out=np.zeros_like(va),where=va>0.)
    b_noise=np.divide(mean_noise**2,vb,out=np.zeros_like(vb),where=vb>0.)
    std=np.sqrt(a_noise+b_noise)*venc/np.pi
    velocity=raw_phase*venc/np.pi
    report={'first_original_echo_index':a,'encoded_original_echo_index':b,
            'first_and_encoded_echo_times_s':[float(capture.arrays['echo_seconds'][a]),float(capture.arrays['echo_seconds'][b])],
            'native_gradient_velocity_encoding_m_s':venc,'raw_echo_support_fraction_in_common':fraction,
            'shared_stationary_phase_rad':phase_offset,'independent_stationary_phase_reference':stationary,
            'raw_phase_convention':'angle(encoded × conjugate(balanced)) with one common stationary phase',
            'separate_receiver_noise_was_observed':recorded,'real_component_noise_rms':mean_noise,
            'native_supported_phase_contrast_pixels':int(support.sum()),
            'velocity_noise_quantiles_m_s':percentiles(std[support]),
            'aliases_are_spaced_at_twice_venc_m_s':2*venc}
    return NativeMotion(raw_phase,velocity,std,support,geom,2*venc,report)


def _physical_speed_domain(settings,venc):
    low=number(settings.get('minimum_possible_speed_m_s',-venc),'Smallest allowed physical speed m/s',-50,50)
    high=number(settings.get('maximum_possible_speed_m_s',venc),'Largest allowed physical speed m/s',-50,50)
    if low>=high:
        raise InputError('Physical speed range endpoints must increase.')
    if (high-low)/(2*venc)>48:
        raise InputError('Use an independently reasonable speed range so the original phase admits at most 49 branches.')
    return low,high


def _branches(source,lo,hi):
    lower=np.ceil((lo-source.principal_velocity)/source.alias_period)
    upper=np.floor((hi-source.principal_velocity)/source.alias_period)
    counts=np.maximum(upper-lower+1,0).astype(np.int16)
    return counts,lower,upper


def _motion_witness(capture,supported,phase_velocity,sigma):
    evidence=capture.arrays.get('motion_witness')
    if evidence is None:
        return {'independent_motion_instrument_points':[],'witness_speed_match_count':0}
    summary=[]
    for row,col,speed,clock,sd in evidence:
        y=int(np.floor(row))
        x=int(np.floor(col))
        ready=bool(supported[y,x])
        calc=float(phase_velocity[y,x]) if ready else None
        spread=float(sigma[y,x]) if ready else None
        if ready:
            passes=abs(speed-calc)<=2*np.hypot(sd,spread)
        else:
            passes=False
        summary.append({'independent_mechanical_point_rc':[y,x],'independent_time_s':float(clock),
                        'independent_actual_speed_m_s':float(speed),'independent_sd_m_s':float(sd),
                        'coil_phase_derived_speed_m_s':calc,'coil_derived_sigma_m_s':spread,
                        'separate_motion_witness_agrees':bool(passes)})
    return {'independent_motion_instrument_points':summary,
            'witness_speed_match_count':sum(x['separate_motion_witness_agrees'] for x in summary),
            'witness_is_not_a_fitted_phase_term':True}


@dataclass(frozen=True)
class QualifiedMotion:
    data: NativeMotion
    accepted: np.ndarray
    value: np.ndarray
    branch_count: np.ndarray
    signed_direction: np.ndarray
    report: dict


def motion_map(capture,settings):
    result=phase_contrast(capture,settings)
    minimum,maximum=_physical_speed_domain(settings,result.alias_period/2)
    n,lo,hi=_branches(result,minimum,maximum)
    branch_ready=(n==1)&result.support
    chosen=result.principal_velocity+lo*result.alias_period
    factor=number(settings.get('motion_noise_multiplier',2.),'Confidence multiple of observed velocity uncertainty',.25,8.)
    safe=abs(chosen)>result.sigma_velocity*factor
    confidence=branch_ready&safe
    signed=np.where(confidence,np.sign(chosen),0).astype(np.int8)
    actual=percentiles(chosen[branch_ready])
    table=_motion_witness(capture,branch_ready,chosen,result.sigma_velocity)
    report=result.report|table|{'declared_physical_speed_range_m_s':[minimum,maximum],
            'uniquely_allowed_modulo_velocity_pixels':int(branch_ready.sum()),
            'several_allowed_modulo_velocity_pixels':int((result.support&(n>1)).sum()),
            'no_compatible_original_phase_pixels':int((result.support&(n==0)).sum()),
            'direction_sign_above_measured_phase_noise_pixels':int(confidence.sum()),
            'motion_certified_range_p05_p50_p95_m_s':actual,'direction_uncertainty_multiple':factor,
            'possible_branch_counts_on_original_support':percentiles(n[result.support])}
    return QualifiedMotion(result,branch_ready,chosen,n,signed,report)


@dataclass(frozen=True)
class EncodingPair:
    first: NativeMotion
    second: NativeMotion
    joint: np.ndarray
    ready: np.ndarray
    number_of_branches: np.ndarray
    mismatch: np.ndarray
    uncertainty: np.ndarray
    report: dict


def _compatible(first,returned):
    shape=first.shape==returned.shape
    axes=shape and np.allclose(first.x_mm,returned.x_mm) and np.allclose(first.y_mm,returned.y_mm)
    if not axes or first.phantom!=returned.phantom or first.experiment!=returned.experiment:
        raise InputError('Select separate observations of one phantom on the same physical motion grid.')
    if not all(v.prescription.velocity_encoding_m_s is not None for v in (first,returned)):
        raise InputError('Each return uses its own measured velocity encoding.')
    if first.sha256==returned.sha256:
        raise InputError('Choose different actual raw acquisitions.')


def _weighted_pairs(low,high,range_min,range_max,factor):
    first_count,first_lo,first_hi=_branches(low,range_min,range_max)
    second_count,second_lo,second_hi=_branches(high,range_min,range_max)
    common=low.support&high.support
    votes=np.zeros(common.shape,dtype=np.int16)
    best=np.full(common.shape,np.inf)
    choice=np.zeros(common.shape)
    varlo=np.maximum(low.sigma_velocity**2,1e-13)
    varhi=np.maximum(high.sigma_velocity**2,1e-13)
    noise=np.sqrt(varlo+varhi)
    std=np.sqrt(varlo*varhi/(varlo+varhi))
    for u in range(int(np.min(first_lo)),int(np.max(first_hi))+1):
        value1=low.principal_velocity+u*low.alias_period
        looked=common&(first_count>0)&(value1>=range_min)&(value1<=range_max)
        if not looked.any():
            continue
        for v in range(int(np.min(second_lo)),int(np.max(second_hi))+1):
            value2=high.principal_velocity+v*high.alias_period
            difference=abs(value1-value2)
            allowed=looked&(second_count>0)&(value2>=range_min)&(value2<=range_max)&(difference<=noise*factor)
            scores=np.divide(difference,noise)
            closer=allowed&(scores<best)
            choice[closer]=((value1*varhi+value2*varlo)/(varlo+varhi))[closer]
            best[closer]=scores[closer]
            votes+=allowed
    qualified=common&(votes==1)
    return choice,qualified,votes,best,std


def compare_encoded_motion(first,returned,settings):
    _compatible(first,returned)
    left=phase_contrast(first,settings)
    replacement=settings.copy()
    for name in ('first_motion_echo','second_motion_echo','stationary_roi'):
        replacement.pop(name,None)
    right=phase_contrast(returned,replacement)
    if abs(left.alias_period-right.alias_period)<1e-8:
        raise InputError('Joint alias checking needs two actually different encoding moments.')
    smaller=min(left.alias_period,right.alias_period)/2
    greater=max(left.alias_period,right.alias_period)/2
    ext=settings.copy()
    ext.setdefault('minimum_possible_speed_m_s',-greater)
    ext.setdefault('maximum_possible_speed_m_s',greater)
    lower,upper=_physical_speed_domain(ext,smaller)
    noise_factor=number(settings.get('pair_velocity_noise_multiplier',2.5),'Allowed matched uncertainty multiple',.25,8.)
    merged,ready,count,error,std=_weighted_pairs(left,right,lower,upper,noise_factor)
    common=left.support&right.support
    check=_motion_witness(returned,ready,merged,std)
    report=check|{'readout_encodings_m_s':[left.alias_period/2,right.alias_period/2],
          'physical_overlap_pixels':int(common.sum()),'unique_joint_physical_branches':int(ready.sum()),
          'joint_possible_but_indistinguishable_pixels':int((common&(count>1)).sum()),
          'coincident_source_conflict_pixels':int((common&(count==0)).sum()),
          'declared_motion_domain_m_s':[lower,upper],'joint_uncertainty_multiple':noise_factor,
          'conditioned_joint_velocity_quantiles_m_s':percentiles(merged[ready]),
          'joint_phase_error_in_measured_noise_units':percentiles(error[ready]),
          'original_independent_receipts':[left.report,right.report],
          'scope':'common velocity is a physical assumption of the paired phantom runs'}
    return EncodingPair(left,right,merged,ready,count,error,std,report)
