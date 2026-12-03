"""Physical MRI edge-spread and line-pair resolution analysis on a surveyed phantom."""

from dataclasses import dataclass

import numpy as np

from .fourier import image
from .values import Crop,InputError,integer,number,option,percentiles,series


def _point(raw,shape,name):
    value=series(raw,name,2,2)
    return np.array([number(value[0],name+' row',0,shape[0]-1),
                     number(value[1],name+' column',0,shape[1]-1)])


def _edge_inputs(capture,options):
    ny,nx=capture.shape
    a=_point(options.get('edge_first_rc',[ny*.25,nx*.36]),capture.shape,'First actual edge endpoint')
    b=_point(options.get('edge_second_rc',[ny*.75,nx*.42]),capture.shape,'Second actual edge endpoint')
    pitch=np.asarray([capture.prescription.field_y_mm/ny,capture.prescription.field_x_mm/nx])
    delta=(b-a)*pitch
    length=np.linalg.norm(delta)
    if length<4*np.min(pitch):
        raise InputError('The observed physical edge must run along at least four native pixel pitches.')
    tangent=delta/length
    normal=np.asarray([tangent[1],-tangent[0]])
    half=number(options.get('edge_half_width_mm',float(min(pitch)*6)),'Physical edge sampling half-width in mm',min(pitch)*1.5,max(pitch)*45)
    return a,b,pitch,tangent,normal,half


def _observations(shape,pitch,start,stop,tangent,normal,half):
    y,x=np.indices(shape)
    relative=np.stack((y-start[0],x-start[1]),axis=-1)*pitch
    forward=relative@tangent
    transverse=relative@normal
    length=np.linalg.norm((stop-start)*pitch)
    keep=(forward>=0)&(forward<=length)&(abs(transverse)<=half)
    return forward,transverse,keep


def _summarize_bins(signal,distance,supported,edges):
    bin_id=np.searchsorted(edges,distance[supported],side='right')-1
    nb=len(edges)-1
    good=(bin_id>=0)&(bin_id<nb)
    indices=bin_id[good]
    values=signal[supported][good]
    count=np.bincount(indices,minlength=nb)
    means=np.bincount(indices,weights=values,minlength=nb)
    square=np.bincount(indices,weights=values**2,minlength=nb)
    averages=np.divide(means,count,out=np.zeros_like(means),where=count>0)
    variance=np.divide(square-count*averages**2,np.maximum(count-1,1))
    return count,averages,np.sqrt(np.maximum(variance,0.))


def _bridge(grid,values,usable,maximum_gap):
    result=values.copy()
    support=usable.copy()
    indices=np.flatnonzero(usable)
    if indices.size<7:
        raise InputError('Too few physical bins contain independent samples to establish an edge spread.')
    for left,right in zip(indices[:-1],indices[1:]):
        if 1<right-left<=maximum_gap+1:
            result[left+1:right]=np.interp(grid[left+1:right],grid[[left,right]],values[[left,right]])
            support[left:right+1]=True
    return result,support


def _crossing(axis,values,valid,level):
    left=valid[:-1]&valid[1:]&(values[:-1]<=level)&(values[1:]>=level)
    loc=np.flatnonzero(left)
    if not loc.size:
        return None
    centre=len(axis)//2
    i=int(loc[np.argmin(abs(loc-centre))])
    delta=values[i+1]-values[i]
    if delta<=1e-16:
        return float(axis[i])
    return float(axis[i]+(axis[i+1]-axis[i])*(level-values[i])/delta)


def _plateaus(values,grid,valid,half):
    negative=valid&(grid<=-.60*half)
    positive=valid&(grid>=.60*half)
    if min(negative.sum(),positive.sum())<3:
        raise InputError('The real edge profile is missing one of its two independent physical plateaus.')
    low=float(np.median(values[negative]))
    high=float(np.median(values[positive]))
    diff=high-low
    if abs(diff)<1e-12:
        raise InputError('The measured source does not have two distinct physical edge plateaus.')
    return low,high,diff


def _frequency_read(lsf,bin_mm,options):
    window=option(options.get('edge_spectrum_window','hann'),'Line spread transform window',('hann','rectangular'))
    weights=np.hanning(len(lsf)) if window=='hann' else np.ones(len(lsf))
    output=abs(np.fft.rfft(lsf*weights))
    if output[0]<=1e-12:
        raise InputError('The supported edge derivative has insufficient nonzero DC amplitude.')
    spectrum=output/output[0]
    axis=np.fft.rfftfreq(len(lsf),bin_mm)
    return axis,spectrum,window


def _falling_cut(axis,curve,limit):
    crossed=np.flatnonzero(curve[1:]<=limit)
    if not crossed.size:
        return None
    i=int(crossed[0])
    value=curve[i+1]-curve[i]
    if abs(value)<=1e-15:
        return float(axis[i])
    return float(axis[i]+(limit-curve[i])*(axis[i+1]-axis[i])/value)


@dataclass(frozen=True)
class EdgeEvaluation:
    source: np.ndarray
    source_support: np.ndarray
    window: np.ndarray
    physical_axis: np.ndarray
    spread: np.ndarray
    counts: np.ndarray
    inferred_support: np.ndarray
    spectrum_axis: np.ndarray
    spectrum: np.ndarray
    report: dict


def edge_spread(capture,settings):
    reference=image(capture,settings)
    start,stop,pitch,tangent,normal,half=_edge_inputs(capture,settings)
    _,distance,geometric=_observations(capture.shape,pitch,start,stop,tangent,normal,half)
    acquired=geometric&reference.signal_support
    if acquired.sum()<24:
        raise InputError('The physical edge aperture has too few source-supported pixels.')
    segments=integer(settings.get('edge_subpixels',3),'Observed subpixel bin factor',1,8)
    n=int(np.clip(np.floor(2*half/(min(pitch)/segments)),8,400))
    edges=np.linspace(-half,half,n+1)
    centres=.5*(edges[1:]+edges[:-1])
    counts,values,sd=_summarize_bins(reference.magnitude,distance,acquired,edges)
    present=counts>0
    low,high,amplitude=_plateaus(values,centres,present,half)
    maximum_gap=integer(settings.get('edge_maximum_aligned_bin_gap',2),'Maximum bridged unobserved edge bins',0,12)
    interpolated,support=_bridge(centres,(values-low)/amplitude,present,maximum_gap)
    tenth=_crossing(centres,interpolated,support,.10)
    nine=_crossing(centres,interpolated,support,.90)
    near=np.flatnonzero(support)
    centre=n//2
    lower=near[near<centre]
    upper=near[near>=centre]
    if lower.size==0 or upper.size==0 or not support[centre]:
        raise InputError('A central measured edge profile is required for modulation transfer.')
    # Use only the connected span through the calibrated centre. A gap in a
    # plateau is not made part of the line-spread Fourier transform.
    start_idx=centre
    stop_idx=centre+1
    while start_idx and support[start_idx-1]:
        start_idx-=1
    while stop_idx<n and support[stop_idx]:
        stop_idx+=1
    if stop_idx-start_idx<8:
        raise InputError('The measured central edge profile has too few connected bins.')
    span=interpolated[start_idx:stop_idx]
    dx=edges[1]-edges[0]
    ls=np.gradient(span,dx)
    freq,spectrum,window=_frequency_read(ls,dx,settings)
    nyquist=0.5/np.linalg.norm(normal*pitch)
    observed_freq=freq<=nyquist+1e-12
    mtf50=_falling_cut(freq[observed_freq],spectrum[observed_freq],.50)
    mtf10=_falling_cut(freq[observed_freq],spectrum[observed_freq],.10)
    report={'original_edge_endpoints_rc':[start.tolist(),stop.tolist()],'actual_native_pixel_pitch_mm_rc':pitch.tolist(),
            'original_normal_and_tangent_mm_rc':[normal.tolist(),tangent.tolist()],
            'participating_original_physical_pixels':int(acquired.sum()),
            'sampled_oversampling_bins':n,'observed_true_bins':int(present.sum()),
            'interpolated_only_bins':int((support&~present).sum()),
            'native_observed_low_high_plateaus':[low,high],
            'original_bin_amplitude_sd_quantiles':percentiles(sd[present]),
            'measured_edge_rise_10_to_90_mm':None if tenth is None or nine is None or nine<tenth else nine-tenth,
            'limited_wavelength_mtf50_cycles_mm':mtf50,'limited_wavelength_mtf10_cycles_mm':mtf10,
            'projected_native_nyquist_cycles_mm':float(nyquist),'edge_spread_window':window,
            'connected_bins_used_for_transform':[start_idx,stop_idx],
            'edge_spread_uses_physical_coordinates_for_each_original_grid_cell':True}
    return EdgeEvaluation(reference.magnitude,reference.signal_support,acquired,centres,interpolated,counts,support,
                          freq[observed_freq],spectrum[observed_freq],report)
