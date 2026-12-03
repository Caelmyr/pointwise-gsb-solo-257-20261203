"""Estimate alternating readout phase from independent same-clock navigators."""

from dataclasses import dataclass

import numpy as np

from .fourier import canonical,inverse,native_echo,root_sum_square
from .values import InputError,circular,integer,number,option,percentiles


@dataclass(frozen=True)
class PhaseEvidence:
    raw_ratios: np.ndarray
    valid: np.ndarray
    model: np.ndarray
    model_support: np.ndarray
    rows: np.ndarray
    row_parameters: np.ndarray
    report: dict


def _measurement(capture):
    if 'navigator' not in capture.arrays:
        raise InputError('Load independent even and odd original navigator pairs.')
    data=capture.arrays['navigator'].astype(complex)
    support=capture.arrays['navigator_support'].all(axis=1)
    difference=data[:,1]*data[:,0].conj()
    amplitude=np.sqrt(np.abs(difference))
    return difference,amplitude,support,capture.arrays['navigator_rows']


def _basis(length,degree):
    coordinate=np.linspace(-1.,1.,length)
    return np.vander(coordinate,degree+1,increasing=True)


def _seed_phase(ratio,valid):
    columns=np.flatnonzero(valid)
    if not columns.size:
        return np.empty(0)
    measured=np.angle(ratio[columns])
    unwrapped=np.unwrap(measured)
    centre=np.argmin(np.abs(columns-(len(valid)-1)/2.))
    branch=np.rint((unwrapped[centre]-measured[centre])/(2*np.pi))
    return unwrapped-2*np.pi*branch


def _balanced_fit(design,response,strength,max_error):
    raw_weights=strength/max(np.median(strength),1e-12)
    weights=np.sqrt(np.clip(raw_weights,.2,4.))
    matrix=design*weights[:,None]
    estimate,_,rank,_=np.linalg.lstsq(matrix,response*weights,rcond=None)
    if rank<design.shape[1]:
        return None
    wraps=circular(response-design@estimate)
    supported=np.abs(wraps)<=max_error
    if supported.sum()<design.shape[1]+2:
        return None
    selected=matrix[supported]
    # Refit in the already adopted local branch, rejecting inconsistent raw measurements.
    vector=(design@estimate+wraps)*weights
    final,_,rank,singular=np.linalg.lstsq(selected,vector[supported],rcond=None)
    if rank<design.shape[1] or singular[0]/singular[-1]>300:
        return None
    return final,supported


def _per_row(ratios,magnitude,valid,basis,limit,min_columns):
    coefficients=np.zeros((ratios.shape[0],basis.shape[1]))
    ready=np.zeros(ratios.shape[0],bool)
    fitted_support=np.zeros(ratios.shape,bool)
    statistics=[]
    for index,(rate,power,existing) in enumerate(zip(ratios,magnitude,valid)):
        record={'joint_native_columns':int(existing.sum()),'fit_ready':False}
        columns=np.flatnonzero(existing)
        if columns.size>=min_columns and (columns[-1]-columns[0])>=len(rate)*.48:
            design=basis[existing]
            fit=_balanced_fit(design,_seed_phase(rate,existing),power[existing],limit)
            if fit is not None:
                row,used=fit
                coefficients[index]=row
                ready[index]=True
                fitted_support[index,columns[used]]=True
                residual=circular(np.angle(rate[columns[used]])-basis[columns[used]]@row)
                record={'joint_native_columns':int(existing.sum()),'fit_ready':True,
                        'calibration_columns_used':int(used.sum()),'phase_coefficients_in_order':row.tolist(),
                        'robust_phase_error_rms_rad':float(np.sqrt(np.mean(residual**2)))}
        statistics.append(record)
    return coefficients,ready,fitted_support,statistics


def _match_branches(coefficients,ready):
    picked=coefficients.copy()
    if ready.sum()>1:
        picked[ready,0]=np.unwrap(picked[ready,0])
    return picked


def _across_rows(rows,parameters,qualified,height,mode,gap):
    desired=np.arange(height)
    usable=rows[qualified]
    retained=parameters[qualified]
    if not usable.size:
        raise InputError('No real navigator pair supports a usable readout phase model.')
    if mode=='global':
        median=np.median(retained,axis=0)
        return np.broadcast_to(median,(height,len(median))),np.ones(height,bool)
    curves=np.stack([np.interp(desired,usable,one) for one in retained.T],axis=1)
    if usable.size==1:
        return curves,abs(desired-usable[0])<=gap
    right=np.searchsorted(usable,desired)
    lo=usable[np.clip(right-1,0,len(usable)-1)]
    hi=usable[np.clip(right,0,len(usable)-1)]
    edge=(desired<usable[0])|(desired>usable[-1])
    near=np.min(abs(desired[:,None]-usable),axis=1)
    is_original=(desired[:,None]==usable).any(axis=1)
    use=is_original | ((hi-lo <= gap)&~edge) | (edge&(near<=gap*.5))
    return curves,use


def _held_validation(ratios,source_rows,coef,ready,valid,basis,mode,gap):
    if ready.sum()<3:
        return {'test_rows_with_an_independent_prediction':0,'recorded_squared_phase_residual':None,
                'held_original_rows':[]}
    tests=[]
    residuals=[]
    for source in np.flatnonzero(ready):
        hidden=ready.copy()
        hidden[source]=False
        actual_row=int(source_rows[source])
        model,available=_across_rows(source_rows,coef,hidden,int(source_rows[-1])+1,mode,gap)
        if not available[actual_row]:
            continue
        values=valid[source]
        error=circular(np.angle(ratios[source,values])-basis[values]@model[actual_row])
        residuals.extend((error**2).tolist())
        tests.append({'original_navigator_row':actual_row,'used_joint_samples':int(values.sum()),
                      'test_phase_rms_rad':float(np.sqrt(np.mean(error**2)))})
    return {'test_rows_with_an_independent_prediction':len(tests),
            'recorded_squared_phase_residual':float(np.mean(residuals)) if residuals else None,
            'held_original_rows':tests}


def identify(capture,settings):
    ratio,amplitude,observed,rows=_measurement(capture)
    width=capture.shape[1]
    degree=integer(settings.get('navigator_phase_degree',1),'Readout phase polynomial degree',0,3)
    model_kind=option(settings.get('navigator_row_model','local'),'Navigator row model',('global','local'))
    unsigned=number(settings.get('navigator_amplitude_floor',.15),'Relative amplitude floor for navigator phase',.01,.95)
    threshold=number(settings.get('navigator_fit_error_rad',.40),'Maximum direct navigator phase disagreement',.04,2.9)
    gap=integer(settings.get('maximum_navigator_gap_rows',26),'Largest allowed measured phase interval',1,capture.shape[0])
    min_columns=integer(settings.get('minimum_navigator_columns',max(degree+3,width//3)),
                        'Minimum joint original columns per navigator',degree+3,width)
    amplitude_floor=unsigned*np.max(amplitude[observed]) if observed.any() else np.inf
    observed=observed&(amplitude>=amplitude_floor)&(amplitude>0.)
    basis=_basis(width,degree)
    fit,ready,rebased,stats=_per_row(ratio,amplitude,observed,basis,threshold,min_columns)
    fit=_match_branches(fit,ready)
    predicted,source_rows=_across_rows(rows,fit,ready,capture.shape[0],model_kind,gap)
    phase=predicted@basis.T
    enough=np.broadcast_to(source_rows[:,None],phase.shape).copy()
    unsupported_count=int((~source_rows).sum())
    held=_held_validation(ratio,rows,fit,ready,observed,basis,model_kind,gap)
    raw_stats=[dict(content,source_phase_row=int(row)) for content,row in zip(stats,rows)]
    report={'paired_native_navigators':int(ratio.shape[0]),
            'qualified_navigator_pairs':int(ready.sum()),'estimated_phase_rows':int(source_rows.sum()),
            'unsupported_phase_rows':unsupported_count,'raw_polarity_phase_model':model_kind,
            'direct_phase_fit_degree':degree,'native_navigator_fits':raw_stats,
            'held_navigator_test':held,'observed_complex_pair_amplitude_range':percentiles(amplitude[observed]),
            'raw_phase_support_count':int(observed.sum()),'native_phase_fit_support_count':int(rebased.sum()),
            'phase_data_origin':'measured complex ratio of independent positive and negative readout navigator pairs'}
    return PhaseEvidence(ratio,observed,phase,enough,rows,fit,report)


@dataclass(frozen=True)
class NavigatedImage:
    uncorrected: np.ndarray
    corrected: np.ndarray
    phase_model: PhaseEvidence
    ingested_original_support: np.ndarray
    corrected_support: np.ndarray
    report: dict


def correction(capture,options):
    evidence=identify(capture,options)
    echo=native_echo(capture,options)
    values,native_support=canonical(capture,echo)
    negative=capture.arrays['readout_direction']<0
    phase=np.exp(-1j*evidence.model)
    kept=(~negative[:,None])|evidence.model_support
    restored=np.where(negative[:,None],values*phase,values)
    restored=np.where(kept,restored,0.)
    before=root_sum_square(inverse(values))
    after=root_sum_square(inverse(restored))
    full_kept=kept&native_support.all(axis=0)
    switched=int((negative[:,None]&full_kept).sum())
    proof={'echo_index':echo,'actually_correctable_native_kspace_samples':switched,
           'negative_readout_rows':int(negative.sum()),
           'original_input_support_fraction':float(native_support.mean()),
           'phase_model_confirmed_support_fraction':float(full_kept.mean()),
           'phase_correction_does_not_fill_missing_native_samples':True}
    return NavigatedImage(before,after,evidence,native_support.all(axis=0),full_kept,evidence.report|proof)
