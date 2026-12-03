"""Complex multi-echo composition, frequency alias checks and held-echo evidence."""

from dataclasses import dataclass

import numpy as np

from .fourier import canonical,inverse,native_coil,root_sum_square
from .values import InputError,integer,number,option,percentiles,series,unique


@dataclass(frozen=True)
class EchoData:
    signal: np.ndarray
    magnitude: np.ndarray
    support: np.ndarray
    time_s: np.ndarray
    observed_fraction: np.ndarray
    report: dict


def acquired_echoes(capture,options):
    coil=native_coil(capture,options)
    receiver=[]
    magnitudes=[]
    fractions=[]
    for index in range(capture.echoes):
        native,support=canonical(capture,index)
        all_images=inverse(native)
        receiver.append(all_images[coil])
        magnitudes.append(root_sum_square(all_images))
        fractions.append(float(support[coil].mean()))
    signal=np.stack(receiver)
    magnitude=np.stack(magnitudes)
    fraction=np.asarray(fractions)
    limit=number(options.get('minimum_echo_coverage',.97),'Minimum retained complex samples per echo',.25,1.)
    floor=number(options.get('echo_signal_floor',.055),'Minimum observed echo magnitude as peak fraction',.0001,.9)
    maximum=np.max(abs(signal),axis=0)
    eligible=(maximum>np.max(maximum)*floor)&(maximum>0)
    native_ok=fraction>=limit
    times=capture.arrays['echo_seconds']
    return EchoData(signal,magnitude,eligible,times,fraction,
             {'echo_delays_s':times.tolist(),'complex_signal_receiver':capture.coil_labels[coil],
              'observed_kspace_fraction_per_echo':fractions,'supported_complex_echoes':native_ok.tolist(),
              'signal_support_cells_in_reconstructed_echo_train':int(eligible.sum()),
              'minimum_native_fraction_per_echo':limit,'echo_amplitude_floor_fraction':floor})


def _used_echoes(data,options,minimum=3):
    count=len(data.time_s)
    offered=series(options.get('fit_echoes',list(range(count))),'Acquired echo indices in fit',minimum,count)
    used=unique([integer(x,'Native echo index',0,count-1) for x in offered],'Native echo indices')
    usable=np.asarray(data.report['supported_complex_echoes'],bool)
    if not usable[used].all():
        raise InputError('At least one selected echo has insufficient truly acquired complex samples.')
    stamps=data.time_s[used]
    if len(np.unique(stamps))!=len(used):
        raise InputError('Fit with distinct actually observed echo delays.')
    if np.ptp(stamps)<1e-5:
        raise InputError('The separate observed echoes need a measurable span in seconds.')
    return np.asarray(used)[np.argsort(stamps)]


def _field_domain(options):
    low=number(options.get('material_field_min_hz',-95.),'Lowest fitted field offset Hz',-5000.,5000.)
    high=number(options.get('material_field_max_hz',95.),'Highest fitted field offset Hz',-5000.,5000.)
    if low>=high:
        raise InputError('The field offset search endpoints must increase.')
    count=integer(options.get('material_field_steps',77),'Number of field offset grid values',9,241)
    return np.linspace(low,high,count)


def _decay_domain(options):
    start=number(options.get('material_rate_min_s_inv',0.),'Lowest apparent R2* (s⁻¹)',0.,10000.)
    end=number(options.get('material_rate_max_s_inv',80.),'Highest apparent R2* (s⁻¹)',0.,10000.)
    if start>end:
        raise InputError('Relaxation search endpoints must be ordered.')
    count=integer(options.get('material_rate_steps',9),'Number of apparent decay trial values',1,31)
    return np.linspace(start,end,count)


def _basis(times,shift):
    return np.stack((np.ones(len(times),complex),np.exp(2j*np.pi*shift*times)),axis=1)


def _difference_envelope(time,base,rate):
    return base * np.exp(-rate*time)[:,None]


def _fit_field_rates(data,times,matrix,field_values,rates):
    voxels=data.shape[1]
    maximum=140_000_000
    if voxels*data.shape[0]*len(field_values)*len(rates)>maximum:
        raise InputError('Reduce the field or decay search resolution or use a smaller supported object.')
    scale=np.maximum(np.mean(abs(data)**2,axis=0),1e-15)
    best=np.full(voxels,np.inf)
    best_field=np.zeros(voxels)
    best_rate=np.zeros(voxels)
    coeffs=np.zeros((2,voxels),complex)
    alt=np.full((len(field_values),voxels),np.inf)
    for pos,field in enumerate(field_values):
        phase=np.exp(2j*np.pi*field*times)[:,None]
        for rate in rates:
            basis=_difference_envelope(times,matrix,rate)*phase
            operator=np.linalg.pinv(basis,rcond=1e-9)
            coeff=operator@data
            remainder=basis@coeff-data
            loss=np.mean(abs(remainder)**2,axis=0)/scale
            alt[pos]=np.minimum(alt[pos],loss)
            take=loss<best
            best[take]=loss[take]
            best_field[take]=field
            best_rate[take]=rate
            coeffs[:,take]=coeff[:,take]
    return best,best_field,best_rate,coeffs,alt


def _sum_components(coeff):
    magn=np.abs(coeff)
    total=magn.sum(axis=0)
    mixed=np.divide(magn[1],total,out=np.zeros_like(total),where=total>0)
    phase=np.angle(coeff[1]*coeff[0].conj())
    return mixed,phase,total


def _find_second(values,minimum_cost,best_field,fields,max_gap):
    diffs=abs(fields[:,None]-best_field)
    masked=np.where(diffs>=max_gap,values,np.inf)
    second=np.min(masked,axis=0)
    closest=np.argmin(masked,axis=0)
    gap=second-minimum_cost
    return gap,fields[closest],np.isfinite(second)


def _with_observed_echo(data,used,field,rate,components,shift,keep):
    hold=[index for index in range(data.signal.shape[0]) if index not in used and data.report['supported_complex_echoes'][index]]
    if not hold:
        return np.zeros(data.support.shape),np.zeros(data.support.shape,dtype=bool),{'held_echo_indices':[],'held_echo_relative_rms_p05_p50_p95':None}
    row=[]
    for index in hold:
        time=data.time_s[index]
        expected=np.exp((2j*np.pi*field-rate)*time)*(components[0]+components[1]*np.exp(2j*np.pi*shift*time))
        actual=data.signal[index]
        denominator=np.maximum(abs(actual),.1*np.max(abs(actual)))
        error=np.divide(abs(actual-expected),denominator,out=np.zeros_like(expected.real),where=denominator>0)
        row.append(error)
    combined=np.sqrt(np.mean(np.stack(row)**2,axis=0))
    return combined,keep,{'held_echo_indices':hold,'held_echo_relative_rms_p05_p50_p95':percentiles(combined[keep]),
                           'held_echo_origin':'genuinely acquired complex echo planes not used to fit this result'}


def _values_on_grid(data,matrix,fill=0):
    result=np.full(data.shape,fill,dtype=np.asarray(matrix).dtype)
    result[data]=matrix
    return result


def _witness_map(capture,fit_support,fractions,rates):
    if 'material_witness' not in capture.arrays:
        return {'material_witness':[],'actual_independent_material_points_in_tolerance':0}
    report=[]
    for row,col,reference,rate,error in capture.arrays['material_witness']:
        y,x=int(np.rint(row)),int(np.rint(col))
        if not (y<fit_support.shape[0] and x<fit_support.shape[1]):
            continue
        include=bool(fit_support[y,x])
        current=float(fractions[y,x]) if include else None
        residual=abs(current-reference) if include else None
        report.append({'actual_native_rc':[y,x],'independent_material_fraction':float(reference),
                       'independent_rate_s_minus1':float(rate),'fraction_tolerance':float(error),
                       'estimated_material_fraction':current,'observed_rate_s_minus1':float(rates[y,x]) if include else None,
                       'absolute_fraction_residual':residual,'within_independent_material_witness':bool(include and residual<=error)})
    return {'material_witness':report,
            'actual_independent_material_points_in_tolerance':sum(one['within_independent_material_witness'] for one in report)}


@dataclass(frozen=True)
class Composition:
    fraction: np.ndarray
    field_hz: np.ndarray
    rate: np.ndarray
    rms: np.ndarray
    support: np.ndarray
    phase_disagreement: np.ndarray
    displaced_alias: np.ndarray
    alias_possible: np.ndarray
    withheld_error: np.ndarray
    withheld_support: np.ndarray
    report: dict


def composition(capture,settings):
    data=acquired_echoes(capture,settings)
    used=_used_echoes(data,settings,4)
    given=capture.prescription.resonance_delta_hz
    if given is None and 'material_offset_hz' not in settings:
        raise InputError('This composition analysis needs the independently declared second-material frequency separation.')
    shift=number(settings.get('material_offset_hz',given),'Signed second material resonance Hz',-6000.,6000.)
    if abs(shift)<1e-6:
        raise InputError('Two constituents with indistinguishable resonance cannot support this fit.')
    t=data.time_s[used]
    basis=_basis(t,shift)
    if np.linalg.cond(basis)>10.:
        raise InputError('The original echo delays do not independently mix the two chemical phases.')
    fields=_field_domain(settings)
    rates=_decay_domain(settings)
    responsive=data.support
    source=data.signal[used][:,responsive]
    loss,freq,decay,coeff,aliases=_fit_field_rates(source,t,basis,fields,rates)
    expected=number(settings.get('maximum_material_relative_fit_rms',.18),'Maximum complex fit residual fraction',.002,1.)
    phase_limit=number(settings.get('maximum_material_phase_difference_rad',.70),'Maximum residual phase disagreement between constituents',.05,np.pi)
    min_separation=number(settings.get('material_alias_separation_hz',37.),'Minimum alternate field difference in Hz',2.,5000.)
    tolerance=number(settings.get('material_alias_loss_difference',.011),'Relative residual gap for alternate field branch',1e-5,1.)
    mixture,phase,magnitude=_sum_components(coeff)
    mixture_resolvable=(np.minimum(mixture,1-mixture)<.06)|(abs(phase)<=phase_limit)
    gap,alternate,has_alternative=_find_second(aliases,loss,freq,fields,min_separation)
    possible=(gap<=tolerance)&has_alternative
    keep=(loss<=expected**2)&~possible&(magnitude>0)&mixture_resolvable
    fit=_values_on_grid(responsive,keep)
    fractions=_values_on_grid(responsive,mixture)
    rate=_values_on_grid(responsive,decay)
    frequencies=_values_on_grid(responsive,freq)
    err=_values_on_grid(responsive,np.sqrt(loss))
    real_phase=_values_on_grid(responsive,phase)
    other=_values_on_grid(responsive,alternate)
    alias_possible=_values_on_grid(responsive,possible)
    comp=np.stack([_values_on_grid(responsive,value) for value in coeff])
    hold,hold_mask,hold_report=_with_observed_echo(data,used,frequencies,rate,comp,shift,fit)
    witnesses=_witness_map(capture,fit,fractions,rate)
    report=data.report|witnesses|hold_report|{
        'used_original_echo_indices':used.tolist(),'independent_signed_material_resonance_hz':shift,
        'field_hz_grid_bounds':[float(fields[0]),float(fields[-1])],
        'field_hz_grid_count':len(fields),'physical_candidate_rate_s_minus1':rates.tolist(),
        'qualified_composition_grid_pixels':int(fit.sum()),'alternative_field_branch_candidate_pixels':int(alias_possible.sum()),
        'magnitude_derived_mixture_is_conditional_on_phase_qualified_components':True,
        'complex_residual_rms_p05_p50_p95':percentiles(err[fit]),'measured_material_fraction_summary':percentiles(fractions[fit]),
        'maximum_shared_relative_fit_rms':expected,'maximum_component_phase_rad':phase_limit}
    return Composition(fractions,frequencies,rate,err,fit,real_phase,other,alias_possible,hold,hold_mask,report)


def relaxometry(capture,settings):
    data=acquired_echoes(capture,settings)
    used=_used_echoes(data,settings,3)
    t=data.time_s[used]
    measured=abs(data.signal[used])
    y=np.log(np.maximum(measured,np.finfo(float).eps))
    design=np.stack((np.ones(len(t)),t),axis=1)
    inverse=np.linalg.pinv(design,rcond=1e-12)
    coefficients=np.einsum('ij,jkl->ikl',inverse,y)
    predicted=np.einsum('ij,jkl->ikl',design,coefficients)
    residual=np.sqrt(np.mean((y-predicted)**2,axis=0))
    slope=-coefficients[1]
    limit=number(settings.get('maximum_log_decay_residual',.17),'Maximum log-amplitude residual',.002,1.2)
    keep=data.support&(slope>0)&(residual<=limit)
    half=np.divide(np.log(2.),slope,out=np.zeros_like(slope),where=keep)*1e3
    report=data.report|{'used_original_echo_indices':used.tolist(),'qualified_decay_pixels':int(keep.sum()),
          'conditional_decay_rates_s_minus1':percentiles(slope[keep]),'observed_log_rms':percentiles(residual[keep]),
          'reconstruction_model':'single apparent exponential on observed magnitude; mixed resonances can fail the residual gate'}
    return slope,half,residual,keep,report
