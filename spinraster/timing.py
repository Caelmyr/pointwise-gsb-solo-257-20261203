"""Audit the recorded MR trigger train and distinguish source timing from echo delay."""

from dataclasses import dataclass

import numpy as np

from .fourier import chronological_rows
from .values import InputError,integer,number,percentiles


@dataclass(frozen=True)
class TimingEvidence:
    raw_time: np.ndarray
    phase_row_available: np.ndarray
    slot_residual: np.ndarray
    event_class: np.ndarray
    report: dict


def _typical_period(sorted_times,declared):
    if len(sorted_times)<5:
        return None
    separation=np.diff(sorted_times)
    if declared is not None:
        return declared
    lower=np.percentile(separation,40)
    plausible=separation[(separation>=lower*.55)&(separation<=lower*1.7)]
    return float(np.median(plausible)) if plausible.size else None


def _estimated_grid(times,period):
    gaps=np.diff(times)
    nearest=np.maximum(np.rint(gaps/period).astype(int),1)
    predicted=np.r_[0,np.cumsum(nearest)]*period+times[0]
    residual=times-predicted
    adjusted=predicted+np.median(residual)
    return adjusted,times-adjusted,nearest


def _chunks(entries,actions):
    pieces=[]
    total=len(entries)
    begin=0
    while begin<total:
        label=actions[begin]
        stop=begin+1
        while stop<total and actions[stop]==label:
            stop+=1
        pieces.append({'first_chronological_slot':begin,'last_chronological_slot_exclusive':stop,
                       'first_and_last_phase_rows':[int(entries[begin]),int(entries[stop-1])],
                       'classification':int(label),'retained_original_rows':stop-begin})
        begin=stop
    return pieces


def _read_one(capture,echo,nominal,limit):
    rows,times=chronological_rows(capture,echo)
    estimated=_typical_period(times,nominal)
    if estimated is None or estimated<=1e-9:
        return rows,times,np.zeros(len(rows)),np.ones(len(rows),np.uint8),{
               'echo_index':echo,'measured_delay_in_seconds':float(capture.arrays['echo_seconds'][echo]),
               'records_without_estimated_trigger_period':len(rows),'timing_grid_establishable':False}
    grid,difference,number_of_expected=_estimated_grid(times,estimated)
    classes=np.full(len(rows),2,dtype=np.uint8)
    trust=abs(difference)<=limit*estimated
    classes[~trust]=3
    skipped=np.r_[False,number_of_expected>1]
    classes[skipped&trust]=4
    origin=float(grid[0])
    jump=number_of_expected.copy()
    intervals=np.diff(times)
    missing=int(np.sum(np.maximum(jump-1,0)))
    fit={'echo_index':echo,'acquired_echo_delay_s':float(capture.arrays['echo_seconds'][echo]),
         'timing_grid_establishable':True,'period_from_declared_independent_s':nominal,
         'retained_trigger_period_s':estimated,'chronological_origin_relative_s':origin,
         'native_phase_rows_in_actual_chronological_order':rows.tolist(),
         'measured_observed_inter_trigger_duration_p05_p50_p95_s':percentiles(intervals),
         'estimated_gaps_not_filled_as_observations':missing,
         'retained_supported_trigger_count':len(rows),'retained_timing_grid_inlier_count':int(trust.sum()),
         'remaining_timing_residual_quantiles_s':percentiles(difference),
         'integer_slot_tests_where_trigger_exists':_chunks(rows,classes)}
    return rows,times,difference,classes,fit


def _cross_echo(capture,available,settings):
    echo_count=capture.echoes
    match_min=integer(settings.get('minimum_cross_echo_rows',max(3,capture.shape[0]//3)),
                      'Minimum common physical rows of two echo trains',2,capture.shape[0])
    drift_gate=number(settings.get('echo_clock_drift_fraction',.045),'Fraction of shared delay change supporting one common offset',.001,2.)
    reports=[]
    for j in range(1,echo_count):
        valid=available[j]&available[0]
        frames=capture.arrays['shot_seconds']
        time_pair=frames[j]-frames[0]
        ready=int(valid.sum())>=match_min
        if ready:
            pair=time_pair[valid]
            middle=float(np.median(pair))
            err=float(np.sqrt(np.mean((pair-middle)**2)))
            flag=err<=max(abs(middle)*drift_gate,1e-7)
        else:
            middle=err=None
            flag=False
        reports.append({'reference_echo_index':0,'independently_observed_echo_index':j,
                  'joint_original_phase_row_count':int(valid.sum()),'actual_same_row_repeat_clock_offset_s':middle,
                  'retained_clock_offset_rms_s':err,'timing_compatible_with_one_clock_offset':bool(flag),
                  'independent_echo_delay_difference_s':float(capture.arrays['echo_seconds'][j]-capture.arrays['echo_seconds'][0]),
                  'clock_offset_is_different_from_physical_echo_delay':True})
    return reports


def audit_timing(capture,settings):
    original=capture.arrays['shot_seconds']
    elapsed=np.zeros_like(original)
    support=np.zeros_like(original,bool)
    phase=np.zeros_like(original)
    classes=np.zeros_like(original,np.uint8)
    declared=settings.get('nominal_observed_trigger_period_s')
    if declared is not None:
        declared=number(declared,'Independent measured nominal trigger period s',1e-6,60.)
    limit=number(settings.get('maximum_trigger_timing_residual_fraction',.32),'Max residual relative to source trigger spacing',.01,.95)
    evidence=[]
    for n in range(capture.echoes):
        rows,times,err,label,observation=_read_one(capture,n,declared,limit)
        elapsed[n,rows]=times
        support[n,rows]=True
        phase[n,rows]=err
        classes[n,rows]=label
        evidence.append(observation)
    cross=_cross_echo(capture,support,settings)
    report={'qualified_echo_trains_with_trigger_grid':sum(x['timing_grid_establishable'] for x in evidence),
             'native_trigger_observation_count':int(support.sum()),
             'actual_observed_phase_row_clock_classes':{'0':'not acquired','1':'period not identified','2':'aligned',
                                                            '3':'outside selected timing residual','4':'aligned after actual missing slots'},
             'native_per_echo_timing_evidence':evidence,'inter_echo_clock_comparisons':cross}
    return TimingEvidence(elapsed,support,phase,classes,report)


@dataclass(frozen=True)
class ReadoutTrace:
    real: np.ndarray
    imaginary: np.ndarray
    retained: np.ndarray
    measured_rms: np.ndarray
    times: np.ndarray
    receiver_index: int
    report: dict


def _trace_window(capture,index,settings,chronological):
    start=integer(settings.get('trace_first_acquired_row',0),'First chronological original row',0,len(chronological)-1)
    stop=integer(settings.get('trace_last_acquired_row',len(chronological)),'Final chronological original row (exclusive)',
                 start+1,len(chronological))
    selected=chronological[start:stop]
    raw=capture.arrays['receive'][index]
    valid=capture.arrays['receive_support'][index]
    return raw,valid,selected,[start,stop]


def _raw_direction_series(capture,index,rows):
    source=capture.arrays.get('readout_direction')
    if source is None:
        return np.ones(len(rows),dtype=np.int8)
    return source[rows]


def original_readout_chronology(capture,settings):
    echo=integer(settings.get('echo',0),'Acquired echo index',0,capture.echoes-1)
    receiver=integer(settings.get('coil',0),'Acquired coil index',0,capture.coils-1)
    ordered,_=chronological_rows(capture,echo)
    raw,valid,rows,span=_trace_window(capture,echo,settings,ordered)
    magnitude_gate=number(settings.get('trace_raw_voltage_limit',1e6),'Independently declared raw readout magnitude alarm level',1e-10,1e10)
    selected=raw[receiver,rows]
    selected_support=valid[receiver,rows]
    native_time=capture.arrays['shot_seconds'][echo,rows]
    raw_direction=_raw_direction_series(capture,echo,rows)
    reference=np.where(selected_support,abs(selected)**2,0.)
    count=selected_support.sum(axis=1)
    root_mean=np.sqrt(np.divide(reference.sum(axis=1),count,out=np.zeros(len(count)),where=count>0.))
    alarms=selected_support&(abs(selected)>=magnitude_gate)
    error=np.sqrt(np.sum(reference,axis=0))
    total=float(np.linalg.norm(error))
    if total<=0.:
        maximum_corner=None
    else:
        sampled=np.argmax(error)
        maximum_corner=int(sampled)
    records=[]
    for row,timestamp,n,way,level,alarm in zip(rows,native_time,count,raw_direction,root_mean,alarms):
        records.append({'native_phase_row':int(row),'actual_trigger_seconds':float(timestamp),
                        'raw_read_direction':int(way),'original_complex_samples':int(n),
                        'independently_triggered_readout_received_rms':float(level) if n else None,
                        'original_values_above_declared_alarm':int(alarm.sum())})
    proof={'acquired_raw_echo':echo,'acquired_physical_receiver':capture.coil_labels[receiver],
           'actual_original_echo_delay_seconds':float(capture.arrays['echo_seconds'][echo]),
           'retained_original_natural_trigger_order_span':span,
           'physical_receive_samples_in_requested_chronological_block':int(selected_support.sum()),
           'original_samples_above_selected_magnitude_alarm':int(alarms.sum()),
           'peak_energy_physical_raw_read_sample_index':maximum_corner,
           'separate_first_and_last_trigger_s':[float(native_time[0]),float(native_time[-1])],
           'ordered_actual_rows':records,'raw_sample_direction_is_not_reversed_for_this_view':True}
    return ReadoutTrace(selected.real,selected.imag,selected_support,root_mean,native_time,receiver,proof)
