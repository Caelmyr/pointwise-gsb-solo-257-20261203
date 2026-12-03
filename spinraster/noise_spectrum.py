"""Inspect chronological receiver noise rather than assuming white time samples."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from .receiver import fit_noise
from .values import InputError,integer,number,percentiles


@dataclass(frozen=True)
class NoiseSpectrum:
    frequencies: np.ndarray
    spectra: np.ndarray
    residual: np.ndarray
    coherence_rt: np.ndarray
    report: dict


def _working_blocks(data,mask,length,step,common_count):
    window=np.hanning(length)
    scale=np.sqrt(np.sum(window**2))
    dc=np.mean(data[:,mask],axis=1)[:,None]
    blocks=[]
    spans=[]
    for left in range(0,data.shape[1]-length+1,step):
        right=left+length
        inside=mask[left:right]
        if inside.sum()<common_count:
            continue
        nd=data[:,left:right]-dc
        original=np.where(inside,nd,0.)
        energy=np.sqrt(np.sum((window*inside)**2))
        if energy<=scale*.4:
            continue
        spectrum=np.fft.fftshift(np.fft.fft(original*window/energy,axis=1),axes=1)
        spans.append({'first_chronological_sample':left,'last_chronological_sample_exclusive':right,
                      'shared_original_points':int(inside.sum())})
        blocks.append(spectrum)
    return blocks,spans


def _outlier_frequencies(log_power,axis,settings):
    peak_min=number(settings.get('noise_peak_min_db',5.),'Minimum spectral line prominence dB',.5,50.)
    distance=integer(settings.get('noise_peak_distance_bins',3),'Minimum separate receiver noise spectral peaks',1,max(1,len(axis)//4))
    points,props=find_peaks(log_power,prominence=peak_min,distance=distance)
    results=[]
    rank=np.argsort(-props['prominences'])
    for i in rank[:12]:
        idx=int(points[i])
        results.append({'position_native_bin':idx,'cycles_per_receiver_sample':float(axis[idx]),
                        'measured_prominence_db':float(props['prominences'][i]),
                        'power_above_broadband_median_db':float(log_power[idx])})
    return results


def _coherence(blocks):
    c=np.stack(blocks)
    across=np.mean(c*c[:,0:1].conj(),axis=0)
    energy=np.mean(abs(c)**2,axis=0)
    joint=energy*energy[0]
    return np.divide(abs(across)**2,joint,out=np.zeros_like(joint),where=joint>0.)


def _variance_windows(noise,n,mask,unit):
    groups=[]
    for start in range(0,noise.shape[1],n):
        end=min(noise.shape[1],start+n)
        present=mask[start:end]
        if present.sum()<16:
            continue
        block=noise[:,start:end][:,present]
        level=np.std(block,axis=1,ddof=1)
        groups.append({'measured_sample_window':[start,end],'joint_count':int(block.shape[1]),
             'complex_receiver_rms_multiple_of_independent_global_rms':(level/unit).tolist()})
    return groups


def spectral_noise(capture,settings):
    observations=fit_noise(capture,settings)
    quiet=capture.arrays['noise']
    native_count=quiet.shape[1]
    width=integer(settings.get('noise_spectral_window',min(128,native_count)),
                  'Receiver spectral window samples',32,min(1024,native_count))
    step=integer(settings.get('noise_spectral_stride',max(16,width//2)),
                 'Chronological noise spectral stride',1,width)
    support_level=number(settings.get('noise_temporal_minimum_support',.96),'Minimum original noise block fraction',.6,1.)
    n=int(np.ceil(width*support_level))
    blocks,used=_working_blocks(quiet,observations.sample_mask,width,step,n)
    if len(blocks)<3:
        raise InputError('At least three independently supported noise blocks are needed for a spectral read.')
    placed=np.stack(blocks)
    spectra=np.mean(abs(placed)**2,axis=0)
    base=np.maximum(np.median(spectra,axis=1,keepdims=True),1e-18)
    db=10*np.log10(np.maximum(spectra/base,1e-18))
    axis=np.fft.fftshift(np.fft.fftfreq(width))
    coherence=_coherence(blocks)
    channel=[]
    for i,label in enumerate(capture.coil_labels):
        line=_outlier_frequencies(db[i],axis,settings)
        channel.append({'independent_receiver_id':label,'spectral_colour_balance_p05_p50_p95_db':percentiles(db[i]),
                         'band_power_midrange_estimating_floor':float(base[i,0]),
                         'observed_prominent_complex_noise_lines':line,
                         'coherence_to_first_receiver_percentiles':percentiles(coherence[i])})
    declared=number(settings.get('noise_nonuniformity_db',8.),'Noise variation gate across spectral bins dB',.5,40.)
    spread=np.percentile(db,95,axis=1)-np.percentile(db,5,axis=1)
    unit=np.sqrt(np.diag(observations.covariance).real)
    windows=_variance_windows(quiet,width,observations.sample_mask,unit)
    report={'source_independent_noise_duration_in_samples':native_count,'window_native_samples':width,
            'chronological_stride_samples':step,'retained_window_count':len(used),
            'qualified_noise_spectral_windows':used[:64],
            'remaining_qualifying_windows_not_tabulated':max(0,len(used)-64),
            'report_frequency_units':'cycles per original receiver sample; acquisition clock is not invented',
            'number_of_receivers_exceeding_selected_spectral_spread':int((spread>declared).sum()),
            'receivers':channel,'measured_block_variance_checks':windows[:40],
            'used_actual_common_support_across_receivers':True}
    return NoiseSpectrum(axis,spectra,db,coherence,report)


@dataclass(frozen=True)
class QuietInventory:
    moments: np.ndarray
    quality: np.ndarray
    starts: np.ndarray
    labels: np.ndarray
    report: dict


def quiet_windows(capture,settings):
    base=fit_noise(capture,settings)
    raw=capture.arrays['noise']
    windows=integer(settings.get('quiet_windows',8),'Number of native chronological quiet blocks',2,min(128,raw.shape[1]//16))
    n=raw.shape[1]
    boundaries=np.linspace(0,n,windows+1).astype(int)
    threshold=number(settings.get('quiet_offset_uncertainty_scale',3.),'Absolute relative noise offset bound',.25,15.)
    absolute=np.sqrt(np.diag(base.covariance).real)
    estimated=np.zeros((raw.shape[0],windows))
    valid=np.zeros_like(estimated,bool)
    class_=np.zeros_like(estimated,np.int8)
    records=[]
    for k,(lo,hi) in enumerate(zip(boundaries[:-1],boundaries[1:])):
        inside=base.sample_mask[lo:hi]
        count=int(inside.sum())
        if count<16:
            records.append({'native_block':[int(lo),int(hi)],'shared_original_count':count,'fit_quality':'missing original support'})
            continue
        block=raw[:,lo:hi][:,inside]
        distance=abs(np.mean(block,axis=1))
        nominal=absolute/np.sqrt(count)
        ratio=np.divide(distance,nominal,out=np.zeros_like(nominal),where=nominal>0.)
        eligible=ratio<=threshold
        estimated[:,k]=ratio
        valid[:,k]=True
        class_[:,k]=np.where(eligible,2,3)
        fields=[{'receiver':label,'normalized_dc_imbalance':float(score),'within_selected_bound':bool(ok)}
                for label,score,ok in zip(capture.coil_labels,ratio,eligible)]
        records.append({'native_block':[int(lo),int(hi)],'shared_original_count':count,
                        'fit_quality':'qualified quantitative block','receiver_status':fields})
    statement={'selected_number_of_independent_time_blocks':windows,
               'whole_original_receiver_periods_eligible':int(valid.any(axis=0).sum()),
               'valid_chronological_receiver_block_checks':int(valid.sum()),
               'observed_block_checks_above_expected_noise_centering':int((class_==3).sum()),
               'declared_noise_offset_confidence_multiple':threshold,'original_receiver_block_details':records}
    return QuietInventory(estimated,valid,boundaries[:-1],class_,statement)
