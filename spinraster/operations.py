"""Expose the normal MR reconstruction and qualification operations as numeric layers."""

from dataclasses import dataclass

import numpy as np

from . import (acquisition_qa,coil_device,common_band,constituent,distortion,echo,echo_return,field_authority,fourier,geometry_grid,
               motion_review,navigator,noise_spectrum,partial,quality,raw_replay,receiver,resolution,timing,velocity)
from .layers import axis,index_axis,raster
from .values import InputError,sample_at


def counted(value,unit):
    return {'value':int(value),'unit':unit}


def measured(value,unit):
    return {'value':None if value is None else float(value),'unit':unit}


@dataclass(frozen=True)
class View:
    layers: tuple
    details: dict
    metric: dict

    def public(self):
        return {'layers':[one.spec() for one in self.layers],'details':self.details,'metric':self.metric,'traces':[]}

    def layer(self,layer_id):
        for item in self.layers:
            if item.id==layer_id:
                return item
        raise InputError('Choose a measured numerical layer available in this result.')


def k_axes(capture):
    return axis('Readout wave number','cycles/mm',capture.kx),axis('Phase wave number','cycles/mm',capture.ky)


def xy_axes(capture):
    return axis('Physical read direction','mm',capture.x_mm),axis('Physical phase direction','mm',capture.y_mm)


def mask_layer(id,title,values,axes):
    return raster(id,title,'class',np.asarray(values,dtype=np.float32),np.ones(values.shape,bool),
                  *axes,'blue',layer_type='status',extent=(0,max(1,int(np.max(values)))))


def native(capture,options,other):
    xaxis,yaxis=k_axes(capture)
    alternate='readout_direction' in capture.arrays
    horizontal=index_axis('Raw per-row readout sample',capture.shape[1]) if alternate else xaxis
    k_axes_real=(horizontal,yaxis)
    point_rc=sample_at(options,capture.shape)
    echo_id=fourier.native_echo(capture,options)
    coil=fourier.native_coil(capture,options)
    signal=capture.arrays['receive'][echo_id,coil]
    mask=capture.arrays['receive_support'][echo_id,coil]
    layers=(raster('native-magnitude','Original complex receiver magnitude','receiver units',abs(signal),mask,
                   *k_axes_real,'spectrum',layer_type='source'),
            raster('native-real','Original receiver I','receiver units',signal.real,mask,
                   *k_axes_real,'balance',layer_type='source'),
            raster('native-imaginary','Original receiver Q','receiver units',signal.imag,mask,
                   *k_axes_real,'balance',layer_type='source'),
            mask_layer('native-support','Independent original support',mask,k_axes_real))
    raw=capture.point(echo_id,coil,*point_rc)
    return View(layers,{'native_point':raw,'native_source':capture.public(),
                        'signal_and_acquisition_support_are_separate':True,
                        'raw_alternating_rows_use_native_index_horizontal_axis':alternate},
                counted(mask.sum(),'original samples'))


def coverage(capture,options,other):
    out=fourier.coverage(capture,options)
    axes=k_axes(capture)
    lines=np.broadcast_to(out.complete_rows[:,None],capture.shape)
    sampled=out.total_by_pixel
    return View((raster('acquired-coils','Original receiver count by sample','coils',sampled,np.ones(sampled.shape,bool),
                        *axes,'blue',layer_type='source',extent=(0,capture.coils)),
                 mask_layer('whole-rows','Complete original phase rows',lines,axes)),
                out.report,counted(out.complete_rows.sum(),'complete source lines'))


def receiver_noise(capture,options,other):
    rx=receiver.fit_noise(capture,options)
    t=index_axis('Reference receiver',capture.coils,'coil index')
    s=index_axis('Compared receiver',capture.coils,'coil index')
    support=np.ones(rx.covariance.shape,bool)
    layers=(raster('noise-magnitude','Normalized receiver noise correlation','fraction',
                   abs(rx.correlation),support,t,s,'blue',layer_type='comparison',extent=(0,1)),
            raster('noise-real','Recorded complex-noise covariance: real','receiver units squared',
                   rx.covariance.real,support,t,s,'balance',layer_type='comparison'),
            raster('noise-phase','Recorded covariance relative phase','rad',
                   np.angle(rx.covariance),support,t,s,'phase',layer_type='comparison',extent=(-np.pi,np.pi)))
    return View(layers,rx.report,counted(rx.sample_mask.sum(),'joint quiet samples'))


def cartesian(capture,options,other):
    view=fourier.image(capture,options)
    axes=xy_axes(capture)
    selected=fourier.native_coil(capture,options)
    good=view.signal_support
    layers=(raster('reconstruction','Cartesian root-sum-square image','receiver units',view.magnitude,good,*axes,'gray'),
            raster('coil-magnitude','Selected complex coil magnitude','receiver units',abs(view.coils[selected]),good,*axes,'gray'),
            raster('complex-phase','Complex physical image phase','rad',np.angle(view.complex_image),good,
                   *axes,'phase',extent=(-np.pi,np.pi)),
            raster('sampling-impulse','Sampling point response','relative',view.impulse,np.ones(view.impulse.shape,bool),
                   *axes,'spectrum',extent=(0,1)))
    return View(layers,view.summary,counted(good.sum(),'image grid cells'))


def coil_reference(capture,options,other):
    made=receiver.coil_survey(capture,options)
    idx=fourier.native_coil(capture,options)
    axes=xy_axes(capture)
    good=made.support
    signal=made.sensitivity[idx]
    proof=(raster('coil-sensitivity','Calibrated coil sensitivity magnitude','relative',abs(signal),good,*axes,'blue',extent=(0,1)),
           raster('reference-sensitivity-phase','Calibrated coil phase relative to reference','rad',
                  np.angle(signal),good,*axes,'phase',extent=(-np.pi,np.pi)),
           raster('source-reference-rss','Reference acquisition composite magnitude','receiver units',
                  made.reference_magnitude,good,*axes,'gray'))
    return View(proof,made.report,counted(good.sum(),'calibrated pixels'))


def parallel(capture,options,other):
    out=receiver.parallel_recovery(capture,options)
    axes=xy_axes(capture)
    masks=fourier.coverage(capture,options).native.all(axis=0)
    obvious=np.isfinite(out.physical_condition)
    proofs=(raster('unfolded-image','Independent coil-encoded reconstructed image','receiver units',
                   abs(out.full_image),out.support,*axes,'gray'),
            raster('foldover-uncorrected','Zero-filled original foldover image','receiver units',
                   out.alias_image,np.ones(out.alias_image.shape,bool),*axes,'gray'),
            raster('local-conditioning','Noise-calibrated unfolding condition','ratio',out.physical_condition,obvious,*axes,'spectrum'),
            raster('parallel-noise','Conditional received noise gain','receiver units',
                   out.variance_gain,out.support,*axes,'spectrum'),
            raster('forward-kspace-residual','Complex replay residual on actually measured k-space','receiver units',
                   out.forward_residual,masks,*k_axes(capture),'blue',layer_type='comparison'))
    return View(proofs,out.summary,counted(out.support.sum(),'qualified reconstructed pixels'))


def navigated(capture,options,other):
    result=navigator.correction(capture,options)
    grid=xy_axes(capture)
    native_grid=k_axes(capture)
    corrected=np.ones(capture.shape,bool)
    layers=(raster('after-navigator','Image corrected by independent navigator','receiver units',
                   result.corrected,corrected,*grid,'gray'),
            raster('before-navigator','Image with raw odd/even phase displacement','receiver units',
                   result.uncorrected,corrected,*grid,'gray'),
            raster('modelled-navigator-phase','Predicted readout phase offset','rad',
                   result.phase_model.model,result.phase_model.model_support,*native_grid,'phase'),
            mask_layer('navigator-supported','Actually measured corrected k-space support',result.corrected_support,native_grid))
    return View(layers,result.report,counted(result.report['qualified_navigator_pairs'],'independent navigator pairs'))


def field(capture,options,other):
    output=distortion.frequency_field(capture,options)
    xy=xy_axes(capture)
    parts=(raster('frequency-field','Independent two-echo off-resonance','Hz',output.hertz,output.mask,*xy,'balance'),
           raster('wrapped-field-phase','Original relative field phase','rad',output.raw_phase,
                  capture.arrays['field_echo_support'].all(axis=0),*xy,'phase',extent=(-np.pi,np.pi)))
    return View(parts,output.receipt,counted(output.mask.sum(),'calibrated field points'))


def corrected_geometry(capture,options,other):
    geom=distortion.corrected_geometry(capture,options)
    xy=xy_axes(capture)
    layers=(raster('geometry-corrected','Physically supported distortion correction','receiver units',
                   geom.corrected,geom.support,*xy,'gray'),
            raster('geometry-observed','Original reconstructed image','receiver units',geom.input_image,
                   np.ones(geom.support.shape,bool),*xy,'gray'),
            raster('native-field-displacement','Signed readout displacement','pixels',geom.displacement_px,geom.support,*xy,'balance'),
            raster('encoding-jacobian','Local forward encoding derivative','ratio',geom.inverse_jacobian,
                   geom.support|geom.folds,*xy,'spectrum'),
            mask_layer('encoding-folds','Local compression/fold rejected',geom.folds,xy))
    return View(layers,geom.report,counted(geom.report['held_real_marks_in_tolerance'],'independent length checks'))


def opposing(capture,options,other):
    result=distortion.opposing_return(capture,other,options)
    xy=xy_axes(capture)
    layers=(raster('corrected-first','First visit after independent field correction','receiver units',
                   result.first.corrected,result.first.support,*xy,'gray'),
            raster('corrected-opposed','Opposing frequency direction corrected independently','receiver units',
                   result.second.corrected,result.second.support,*xy,'gray'),
            raster('qualified-opposed-divergence','Physical magnitude difference on common support','fraction',
                   result.contrast,result.common,*xy,'balance',layer_type='comparison'))
    return View(layers,result.report,counted(result.common.sum(),'shared corrected pixels'))


def _chamber_map(capture,fill=None):
    regions=np.zeros(capture.shape)
    values=np.zeros(capture.shape)
    for index,chamber in enumerate(('L','R'),start=1):
        mask=constituent.chamber_mask(capture,chamber)
        regions[mask]=index
        if fill is not None:
            values[mask]=fill.get(chamber,0.)
    return regions,values,regions>0


def _region_layer(capture,regions,inside):
    return raster('chamber-regions','FV19 work-card chamber regions','class',regions,inside,*xy_axes(capture),'blue',
                  layer_type='status',extent=(0,2))


def material(capture,options,other):
    outcome=echo.composition(capture,options)
    xy=xy_axes(capture)
    valid=outcome.support
    supported_signal=valid|outcome.alias_possible
    layers=(raster('second-material','Second constituent estimate from complex echoes','fraction',
                   outcome.fraction,valid,*xy,'blue',extent=(0,1)),
            raster('material-field','Estimated common field offset','Hz',outcome.field_hz,valid,*xy,'balance'),
            raster('apparent-decay','Complex mixture decay rate','s⁻¹',outcome.rate,valid,*xy,'spectrum'),
            raster('echo-complex-residual','Complex original echo fit residual','relative',outcome.rms,
                   supported_signal,*xy,'spectrum'),
            raster('alternate-field','Other still compatible field branch','Hz',outcome.displaced_alias,
                   outcome.alias_possible,*xy,'balance'),
            raster('held-original-echo','Independent withheld complex echo error','fraction',
                   outcome.withheld_error,outcome.withheld_support,*xy,'spectrum'))
    details=outcome.report
    if constituent.is_fv19(capture):
        dual=constituent.main_scan_reading(capture,options)
        counts={chamber:float(len(entry['branches'])) for chamber,entry in dual['chambers'].items()}
        regions,branch_count,inside=_chamber_map(capture,counts)
        layers=layers+(_region_layer(capture,regions,inside),
                       raster('chamber-branch-count','Compatible work-card branches per chamber','branches',
                              branch_count,inside,*xy,'spectrum',layer_type='status'))
        details=details|{'dual_chamber':dual}
    return View(layers,details,counted(valid.sum(),'qualified mixture pixels'))


def material_chamber_witness(capture,options,other):
    review=constituent.review_pair(capture,other,options)
    codes={chamber:float(constituent.OUTCOME_CODES[entry['outcome']]) for chamber,entry in review['chambers'].items()}
    medians={chamber:min(entry['witness_median_magnitude_per_echo']) if entry.get('witness_median_magnitude_per_echo') else 0.
             for chamber,entry in review['chambers'].items()}
    xy=xy_axes(capture)
    regions,outcomes,inside=_chamber_map(capture,codes)
    _,floor,_=_chamber_map(capture,medians)
    evaluated={chamber:1. if entry.get('witness_median_magnitude_per_echo') else 0. for chamber,entry in review['chambers'].items()}
    _,seen,_=_chamber_map(capture,evaluated)
    layers=(_region_layer(capture,regions,inside),
            raster('chamber-witness-outcome','Two-echo witness chamber outcome','status',outcomes,inside,*xy,'status',
                   layer_type='status',extent=(0,max(constituent.OUTCOME_CODES.values()))),
            raster('witness-echo-median','Weaker witness echo median magnitude in chamber','receiver units',
                   floor,inside&(seen>0),*xy,'spectrum'))
    return View(layers,{'dual_chamber_witness':review},counted(review['chambers_with_unique_label'],'chambers with unique composition label'))


def mono_decay(capture,options,other):
    rates,half,error,valid,report=echo.relaxometry(capture,options)
    xy=xy_axes(capture)
    layers=(raster('mono-rate','Single apparent magnitude relaxation rate','s⁻¹',rates,valid,*xy,'blue'),
            raster('observed-half-decay','Single apparent magnitude half-decay','ms',half,valid,*xy,'blue'),
            raster('mono-residual','Log-magnitude fit error','log amplitude',error,valid,*xy,'balance'))
    return View(layers,report,counted(valid.sum(),'qualified decay pixels'))


def motion(capture,options,other):
    result=velocity.motion_map(capture,options)
    grid=xy_axes(capture)
    source=result.data
    limit=source.alias_period/2.
    layers=(raster('qualified-motion','Physically allowed signed motion','m/s',result.value,result.accepted,
                   *grid,'balance'),
            raster('wrapped-velocity','Native principal phase-contrast velocity','m/s',
                   source.principal_velocity,source.support,*grid,'balance',extent=(-limit,limit)),
            raster('motion-noise','Measured motion uncertainty','m/s',source.sigma_velocity,source.support,
                   *grid,'blue'),
            raster('motion-branches','Allowed physical velocity branch count','branches',result.branch_count,
                   source.support,*grid,'spectrum',layer_type='status'),
            raster('signed-phase','Relative encoded echo phase','rad',source.phase,source.support,*grid,'phase',extent=(-np.pi,np.pi)),
            raster('verified-motion-sign','Sign separated from measured noise','sign',result.signed_direction,
                   result.accepted,*grid,'balance',layer_type='status',extent=(-1,1)))
    return View(layers,result.report,counted(result.accepted.sum(),'single compatible velocity pixels'))


def motion_pair(capture,options,other):
    result=velocity.compare_encoded_motion(capture,other,options)
    grid=xy_axes(capture)
    layers=(raster('matched-velocity','Shared unaliased physical speed','m/s',result.joint,result.ready,
                   *grid,'balance'),
            raster('matched-velocity-sigma','Conditioned physical motion uncertainty','m/s',result.uncertainty,
                   result.ready,*grid,'blue'),
            raster('between-encodings','Common velocity reconciliation residual','sigma',result.mismatch,
                   result.ready,*grid,'blue'),
            mask_layer('competing-velocity-branches','Possible shared physical branches',result.number_of_branches,grid))
    return View(layers,result.report,counted(result.ready.sum(),'unique shared velocity pixels'))


def repeated(capture,options,other):
    verified=quality.image_return(capture,other,options)
    xy=xy_axes(capture)
    return View((raster('compared-first','First acquisition magnitude','receiver units',verified.reference,
                        verified.support,*xy,'gray'),
                 raster('compared-return','Independent original return magnitude','receiver units',verified.returned,
                        verified.support,*xy,'gray'),
                 raster('physical-repeat-difference','Magnitude change at shared physical pixels','fraction',
                        verified.fraction,verified.support,*xy,'balance',layer_type='comparison'),
                 mask_layer('observed-repeat-agreement','Original magnitude agreement within tolerance',verified.stable,xy)),
                 verified.report,counted(verified.stable.sum(),'common pixels agree'))


def survey(capture,options,other):
    found=quality.survey_geometry(capture,options)
    xy=xy_axes(capture)
    return View((raster('survey-phantom','Surveyed phantom original reconstruction','receiver units',
                        found.magnitude,np.ones(found.magnitude.shape,bool),*xy,'gray'),
                 mask_layer('independent-marker-points','Independent marker reference positions',found.expected_markers,xy),
                 mask_layer('candidate-marker-points','One-to-one independent detected markers',found.candidate_markers,xy),
                 mask_layer('accepted-marker-points','Markers passing held physical positions',found.accepted_sources,xy)),
                 found.report,counted(found.report['marks_accepted_under_true_survey_tolerance'],'physically accepted markers'))


def contrast(capture,options,other):
    observed=quality.local_contrast(capture,options)
    xy=xy_axes(capture)
    region=observed.targets.astype(int)+2*observed.background.astype(int)
    return View((raster('contrast-input','Original reconstructed magnitude','receiver units',
                        observed.magnitude,observed.spatial_support,*xy,'gray'),
                 mask_layer('contrast-physical-windows','Original comparison regions',region,xy)),
                 observed.report,measured(observed.repeatable_units,'measured CNR'))


def bandwidth(capture,options,other):
    record=quality.contrast_and_geometry(capture,other,options)
    grid=xy_axes(capture)
    layers=(raster('bandwidth-first','First bandwidth phantom image','receiver units',record.first.magnitude,
                   record.first.spatial_support,*grid,'gray'),
            raster('bandwidth-return','Independent bandwidth phantom image','receiver units',record.second.magnitude,
                   record.second.spatial_support,*grid,'gray'),
            mask_layer('first-bandwidth-marks','Original first-bandwidth marker peaks',record.first_survey.candidate_markers,grid),
            mask_layer('second-bandwidth-marks','Original second-bandwidth marker peaks',record.second_survey.candidate_markers,grid))
    return View(layers,record.report,measured(record.second.repeatable_units-record.first.repeatable_units,'observed CNR change'))


def profile(capture,options,other):
    values,gradient,usable,distance,report=quality.line_profile(capture,options)
    coordinates=(axis('Distance from first endpoint','mm',distance),index_axis('Measured line',1))
    layers=(raster('physical-line-signal','Original physical line profile','receiver units',
                   values[None,:],usable[None,:],*coordinates,'blue',layer_type='trace'),
            raster('physical-line-gradient','Original physical magnitude gradient','receiver units/mm',
                   gradient[None,:],usable[None,:],*coordinates,'balance',layer_type='trace'))
    return View(layers,report,measured(report['physical_profile_extent_mm'],'mm'))


def recover_partial(capture,options,other):
    result=partial.recover(capture,options)
    grid=xy_axes(capture)
    layers=(raster('recover-partial','Pre-existing incomplete acquisition, projected image','receiver units',
                   result.magnitude,result.phase_support,*grid,'gray'),
            raster('partial-original-transform','Observed coefficients and temporary zeros','receiver units',
                   result.zero_filled,np.ones(capture.shape,bool),*grid,'gray'),
            raster('partial-phase-residual','Low-resolution phase consistency residual','fraction',
                   result.relative_phase_error,result.phase_support,*grid,'spectrum'),
            mask_layer('separately-inferred-kspace','Independently acquired source coefficients',result.calculated_original,k_axes(capture)))
    return View(layers,result.report,counted(result.phase_support.sum(),'phase-qualified pixels'))


def replay_partial(capture,options,other):
    run=partial.independent_replay(capture,other,options)
    physical=xy_axes(capture)
    layers=(raster('derived-recovery','Partial Fourier phase projection','receiver units',
                   run.recovered.magnitude,run.recovered.phase_support,*physical,'gray'),
            raster('independently-actual-fft','Withheld native receiver magnitude reconstruction error','receiver units',
                   run.withheld_error,run.withheld_support,*k_axes(other),'spectrum'),
            raster('verified-partial-error','Independent physical magnitude discrepancy','fraction',
                   run.shared_relative_error,run.recovered.phase_support,*physical,'balance',layer_type='comparison'),
            mask_layer('verified-partial','Physical pixels passing independent full return',run.accepted_image,physical))
    return View(layers,run.report,counted(run.accepted_image.sum(),'independent full-return pixels agree'))


def virtual_calibration(capture,options,other):
    v=coil_device.virtual_receivers(capture,options)
    physical=xy_axes(capture)
    layers=(raster('all-receiver-image','Uncompressed whitened receiver composite','noise units',
                   v.full_image,v.spatial_support,*physical,'gray'),
            raster('virtual-receiver-image','Retained virtual receiver composite','noise units',
                   v.compressed_image,v.spatial_support,*physical,'gray'),
            raster('retained-actual-energy','Retained local measured Fourier image energy','fraction',
                   v.content_fraction,v.spatial_support,*physical,'blue',extent=(0,1)))
    return View(layers,v.report,measured(v.report['observed_global_reference_energy_fraction'],'retained survey energy'))


def independent_coil_transfer(capture,options,other):
    v=coil_device.compare_calibrations(capture,other,options)
    grid=xy_axes(capture)
    layers=(raster('coil-overlap','Independent coil calibration overlap','fraction',v.similarity,v.support,*grid,'blue',extent=(0,1)),
            raster('coil-complex-difference','Phase-aligned coil sensitivity residual','relative',v.error,v.support,*grid,'spectrum'),
            raster('coil-independent-phase','Measured shared reference phase adjustment','rad',v.phase,v.support,*grid,'phase'),
            mask_layer('real-coil-reuse-qualification','Sensitivity and noise share independent support',v.accepted,grid))
    return View(layers,v.report,counted(v.accepted.sum(),'independent calibration pixels pass'))


def ghost_check(capture,options,other):
    visible=acquisition_qa.ghost_qualification(capture,options)
    axes=xy_axes(capture)
    layers=(raster('corrected-ghost-signal','Navigator-corrected original magnitude','receiver units',
                   visible.applied,visible.physical_support,*axes,'gray'),
            mask_layer('ghost-windows','Independent phantom and reference windows',visible.spatial_regions,axes),
            raster('ghost-signed-change','Magnitude change after actual navigator correction','receiver units',
                   visible.residual,visible.physical_support,*axes,'balance'))
    score=visible.report['independently_navigated_image']['ghost_to_signal_ratio']
    return View(layers,visible.report,measured(score,'observed ghost fraction'))


def uniform_check(capture,options,other):
    u=acquisition_qa.uniformity(capture,options)
    axes=xy_axes(capture)
    layers=(raster('original-uniform-plate','Declared homogeneous region on original image','receiver units',
                   u.measured,u.regional_support,*axes,'gray'),
            raster('local-uniformity-bias','Observed separate local sensitivity envelope','fraction',
                   u.bias,u.intrinsic_support,*axes,'spectrum'),
            raster('uniformity-residual','Local physical uniformity residual','fraction',
                   u.signed_residual,u.intrinsic_support,*axes,'balance'))
    return View(layers,u.report,measured(u.report['nonuniformity_p95_minus_p05_normalized'],'measured nonuniformity'))


def test_sampling(capture,options,other):
    result=acquisition_qa.retrospective_sampling(capture,options)
    xy=xy_axes(capture)
    source=k_axes(capture)
    layers=(raster('trial-reconstruction','Retrospective subset image','receiver units',result.withheld,result.image_eligible,*xy,'gray'),
            raster('trial-physical-relative-change','Measured reference to subset discrepancy','fraction',
                   result.image_error,result.image_eligible,*xy,'balance'),
            mask_layer('real-source-acquired','Actual original supported sample grid',result.source_mask,source),
            mask_layer('proposed-retained-grid','Proposed sampling on real available source',result.trial_support,source))
    return View(layers,result.report,counted(result.report['actual_original_samples_withheld_by_trial'],'actual test samples held'))


def physical_grid(capture,options,other):
    fit=geometry_grid.physical_grid(capture,options)
    axes=xy_axes(capture)
    layers=(raster('calibrated-geometry-grid','Physical geometry within the fitted independent grid','receiver units',
                   fit.reconstructed,fit.grid_valid,*axes,'gray'),
            raster('physical-geometry-shift-x','Mapped shift along the native read direction','mm',
                   fit.residual_x,fit.image_support,*axes,'balance'),
            raster('physical-geometry-shift-y','Mapped shift along the native phase direction','mm',
                   fit.residual_y,fit.image_support,*axes,'balance'),
            mask_layer('outside-calibration-grid','Image samples outside the real calibration hull',fit.far_outside,axes))
    return View(layers,fit.report,counted(fit.report['separate_held_points_passed'],'held physical markers pass'))


def resolution_read(capture,options,other):
    curve=resolution.edge_spread(capture,options)
    physical=xy_axes(capture)
    sampling=(axis('Position normal to physical edge','mm',curve.physical_axis),index_axis('Measured edge',1))
    frequency=(axis('Measured spatial frequency','cycles/mm',curve.spectrum_axis),index_axis('Measured edge',1))
    valid_frequency=np.ones((1,len(curve.spectrum_axis)),bool)
    layers=(raster('edge-original-physical','Measured source around original slanted edge','receiver units',
                   curve.source,curve.source_support,*physical,'gray'),
            mask_layer('participating-edge-footprint','Actually observed physical edge aperture',curve.window,physical),
            raster('edge-physical-profile','Normalized supported edge profile','relative',
                   curve.spread[None,:],curve.inferred_support[None,:],*sampling,'blue',layer_type='trace'),
            raster('edge-mtf','Qualified edge-based modulation transfer','relative',
                   curve.spectrum[None,:],valid_frequency,*frequency,'blue',layer_type='trace'))
    return View(layers,curve.report,measured(curve.report['limited_wavelength_mtf50_cycles_mm'],'MTF50 cycles/mm'))


def echo_comparison(capture,options,other):
    compare=echo_return.echo_agreement(capture,other,options)
    axes=xy_axes(capture)
    layers=(raster('complex-independent-echo-error','Measured independently produced complex echo discrepancy','fraction',
                   compare.complex_error,compare.supported,*axes,'spectrum'),
            raster('complex-independent-echo-phase','Mean actual relative phase after independent calibration','rad',
                   compare.phase_residual,compare.supported,*axes,'phase',extent=(-np.pi,np.pi)),
            mask_layer('echo-replay-object-support','Actual rebuilt echo agreement',compare.agreement,axes))
    return View(layers,compare.report,counted(compare.agreement.sum(),'physical echo cells agree'))


def material_comparison(capture,options,other):
    result=echo_return.compare_material(capture,other,options)
    axes=xy_axes(capture)
    layers=(raster('independent-material-shift','Actual established fraction change','fraction',result.composition_change,
                   result.eligible,*axes,'balance'),
            raster('independent-material-field-shift','Physical off-resonance change associated with separate original','Hz',
                   result.field_change,result.eligible,*axes,'balance'),
            mask_layer('independent-material-provenance','Independently observed phase and material statuses',result.classification,axes))
    return View(layers,result.report,counted(result.agree.sum(),'shared mixture pixels agree'))


def noise_spectral(capture,options,other):
    v=noise_spectrum.spectral_noise(capture,options)
    freq=axis('Chronological complex receiver frequency','cycles/sample',v.frequencies)
    coils=index_axis('Physical coil index',capture.coils)
    valid=np.ones(v.residual.shape,dtype=bool)
    layers=(raster('receiver-noise-spectrum','Measured receiver noise relative to original broadband floor','dB',
                   v.residual,valid,freq,coils,'balance',layer_type='spectrum'),
            raster('receiver-coherence-spectrum','Observed cross-coherence to first receiver','fraction',
                   v.coherence_rt,valid,freq,coils,'blue',layer_type='spectrum',extent=(0,1)))
    return View(layers,v.report,counted(v.report['retained_window_count'],'independent noise windows'))


def noise_blocks(capture,options,other):
    v=noise_spectrum.quiet_windows(capture,options)
    axes=axis('First chronological sample','native index',v.starts),index_axis('Physical coil index',capture.coils)
    layers=(raster('receiver-block-dc','Normalized centering error from original quiet blocks','standard errors',
                   v.moments,v.quality,*axes,'spectrum'),
            mask_layer('receiver-block-status','Status of original supported quiet block',v.labels,axes))
    return View(layers,v.report,counted(v.quality.sum(),'receiver blocks compared'))


def scan_timing(capture,options,other):
    found=timing.audit_timing(capture,options)
    axes=axis('Physical phase encode','cycles/mm',capture.ky),index_axis('Original echo index',capture.echoes)
    layers=(raster('timing-original-clock','Actual chronological trigger time','s',found.raw_time,
                   found.phase_row_available,*axes,'blue',layer_type='source'),
            raster('trigger-clock-residual','Deviation from calculated receiver trigger slots','s',found.slot_residual,
                   found.phase_row_available&(found.event_class>1),*axes,'balance'),
            mask_layer('trigger-physical-status','Explicit observed trigger status',found.event_class,axes))
    return View(layers,found.report,counted(found.phase_row_available.sum(),'native recorded trigger rows'))


def complex_receiver_transfer(capture,options,other):
    check=raw_replay.readout_transfer(capture,other,options)
    axes=k_axes(capture)
    layers=(raster('raw-complex-held-error','Reserved measured raw complex residual','noise units',
                   check.normalized_residual,check.held,*axes,'spectrum',layer_type='comparison'),
            raster('complex-transfer-model-remaining-image','Unmodelled difference on common native coordinates','receiver units',
                   check.residual_image,np.ones(capture.shape,bool),*xy_axes(capture),'gray'),
            mask_layer('held-and-trained-complex-evidence','Separate training and held original samples',
                       check.training.astype(int)+2*check.held.astype(int),axes))
    return View(layers,check.report,counted(check.tested_success.sum(),'held complex receive samples agree'))


def repeat_motion(capture,options,other):
    received=motion_review.independent_motion_return(capture,other,options)
    axes=xy_axes(capture)
    layers=(raster('same-physical-motion-change','Independent signed velocity change','m/s',
                   received.change,received.common,*axes,'balance'),
            raster('independent-velocity-error-bound','Combined separately recorded uncertainty','m/s',
                   received.combined_uncertainty,received.common,*axes,'spectrum'),
            mask_layer('independent-motion-categories','Resolved motion, change, uncertainty or missing phase',received.categories,axes))
    return View(layers,received.report,counted(received.report['verified_changed_motion_pixels'],'verified motion changes'))


def motion_region(capture,options,other):
    result=motion_review.roi_summary(capture,options)
    axes=xy_axes(capture)
    layers=(raster('regional-principal-motion','Local physical velocity on principal phase branch','m/s',
                   result.motion,result.valid,*axes,'balance'),
            raster('regional-motion-uncertainty','Local measured phase-contrast noise','m/s',
                   result.sigma,result.valid,*axes,'blue'),
            mask_layer('motion-region-qualified','Motion precision qualification in drawn window',result.qualifying,axes))
    return View(layers,result.report,counted(result.qualifying.sum(),'region points qualify'))


def paired_field(capture,options,other):
    layer=field_authority.common_field(capture,other,options)
    axes=xy_axes(capture)
    layers=(raster('independent-joint-field','Uniquely measured common off-resonance','Hz',
                   layer.frequency,layer.accepted,*axes,'balance'),
            raster('competing-field-span','Surviving physical B0 branch span','Hz',
                   layer.hypothesis_width_hz,layer.actual_joint_support&(layer.branch_count>1),*axes,'spectrum'),
            mask_layer('joint-field-branch-count','Number of compatible original B0 branches',layer.branch_count,axes))
    return View(layers,layer.report,counted(layer.accepted.sum(),'uniquely qualified physical frequency pixels'))


def frequency_matched_images(capture,options,other):
    result=common_band.compare(capture,other,options)
    grid=(axis('Shared physical read direction','mm',result.field_x),
          axis('Shared physical phase direction','mm',result.field_y))
    native=(axis('Genuine common read wave number','cycles/mm',result.common_x),
            axis('Genuine common phase wave number','cycles/mm',result.common_y))
    layers=(raster('same-band-first','First field on physically common frequencies','receiver units',
                   abs(result.img_first),result.field_support,*grid,'gray'),
            raster('same-band-return','Independent return on physically common frequencies','receiver units',
                   abs(result.img_return),result.field_support,*grid,'gray'),
            raster('common-resolution-actual-change','Shared-band physical signal difference','fraction',
                   result.normalized_difference,result.field_support,*grid,'balance',layer_type='comparison'),
            mask_layer('common-native-physical-frequency-mask','Common independently observed receiver wave numbers',
                       result.native_support,native))
    return View(layers,result.report,counted(result.qualified.sum(),'common-band physical points agree'))


def chronological_readouts(capture,options,other):
    replay=timing.original_readout_chronology(capture,options)
    axes=index_axis('Original readout sample',capture.shape[1]),axis('Actual trigger time','s',replay.times)
    row_axis=axis('Actual trigger time','s',replay.times),index_axis('Selected original receiver',1)
    layers=(raster('triggered-readout-real','Actual chronological receiver real values','receiver units',
                   replay.real,replay.retained,*axes,'balance',layer_type='source'),
            raster('triggered-readout-imaginary','Actual chronological receiver imaginary values','receiver units',
                   replay.imaginary,replay.retained,*axes,'balance',layer_type='source'),
            raster('real-readout-rms','Physical source signal RMS at native time','receiver units',
                   replay.measured_rms[None,:],replay.retained.any(axis=1)[None,:],*row_axis,'blue',layer_type='trace'))
    return View(layers,replay.report,counted(replay.retained.sum(),'original receiver samples'))


@dataclass(frozen=True)
class Operation:
    id: str
    title: str
    group: str
    description: str
    handler: object
    comparison: bool=False

    def as_dict(self):
        return {'id':self.id,'title':self.title,'group':self.group,'description':self.description,
                'requires_return':self.comparison}


OPERATIONS={step.id:step for step in (
    Operation('native','Original complex readouts','Source','Inspect the original k-space I/Q, echo, source mask and row clock.',native),
    Operation('coverage','Physical encoding coverage','Source','Qualify shared coil cells, true phase stride and measured radial extent.',coverage),
    Operation('receiver-noise','Independent coil noise calibration','Calibration','Estimate complex noise covariance from true quiet receiver samples.',receiver_noise),
    Operation('coil-reference','Independent coil sensitivity','Calibration','Read reference complex coil maps and common phase orientation.',coil_reference),
    Operation('cartesian','Cartesian image and sampling response','Reconstruction','Reconstruct the acquired complex grid and view the sampling impulse.',cartesian),
    Operation('parallel','Recover regularly undersampled coil data','Reconstruction','Unfold physical alias sites with same-array independent sensitivities.',parallel),
    Operation('navigator','Correct alternating readout ghost','Reconstruction','Use the independent odd and even phases and their held original rows.',navigated),
    Operation('frequency-field','Two-echo field offset map','Calibration','Recover the physically admissible phase branch from independent echoes.',field),
    Operation('distortion','Correct signed encoding distortion','Reconstruction','Use the actual field and independent calibrated geometry to remap supported pixels.',corrected_geometry),
    Operation('opposing-encoding','Verify opposing corrected encoding','Review','Compare independently measured positive and negative phase directions.',opposing,True),
    Operation('material','Complex multi-echo material separation','Quantitate','Separate two known resonances with a shared field offset, actual timing and held out test.',material),
    Operation('material-chamber-witness','Dual-chamber two-echo witness review','Review','Rank FV19 chamber field/fraction branches by the paired two-echo original internal phase difference.',material_chamber_witness,True),
    Operation('apparent-decay','Measure apparent single-component decay','Quantitate','Fit the observed magnitude after qualifying selected independent echo rows.',mono_decay),
    Operation('signed-motion','Map actual signed phantom motion','Quantitate','Recover relative motion phase, wrap alternatives and observed speed uncertainty.',motion),
    Operation('motion-pair','Verify two independent motion encodings','Review','Accept a physical velocity only if the original phases constrain one common branch.',motion_pair,True),
    Operation('independent-return','Compare an independent phantom visit','Review','Reconstruct the physical grid in both scans and verify shared magnitude.',repeated,True),
    Operation('survey-markers','Check independently surveyed phantom marks','Review','Use authentic physical coordinates and detect distinct reconstruction peaks.',survey),
    Operation('contrast','Measure physical target and reference contrast','Quantitate','Use disjoint actual supported material and background windows.',contrast),
    Operation('read-bandwidth','Compare geometry and contrast at different bandwidths','Review','Measure independently acquired geometry and contrast across physical bandwidth.',bandwidth,True),
    Operation('physical-profile','Read a physical image line','Quantitate','Sample a physical line with explicit interpolation support.',profile),
    Operation('partial-fourier','Recover asymmetrically sampled Fourier image','Reconstruction','Estimate unacquired coefficients from an actual symmetric phase pilot.',recover_partial),
    Operation('partial-full-return','Verify partial recovery against a full return','Review','Check a partial image and the withheld original grid against an independent full read.',replay_partial,True),
    Operation('virtual-receivers','Check virtual receiver calibration','Calibration','Compress real coil modes via an independent complex survey and measured noise.',virtual_calibration),
    Operation('coil-transfer','Compare independent coil calibration','Review','Verify spatial overlap, shared phase and independent noise in the returned array.',independent_coil_transfer,True),
    Operation('ghost-qualification','Verify measured ghost suppression','Quantitate','Quantify out-of-object ghost energy against a separate background.',ghost_check),
    Operation('uniformity','Measure reference phantom uniformity','Quantitate','Qualify local support and apparent spatial receive bias.',uniform_check),
    Operation('sampling-trial','Check a retrospective sampling pattern','Source','Hold out real original points and compare the resulting sampling signatures.',test_sampling),
    Operation('surveyed-grid','Measure the independently surveyed physical grid','Calibration','Fit anchor and orientation on training marks with reserved survey evidence.',physical_grid),
    Operation('edge-resolution','Measure physical edge resolution','Quantitate','Recover the slanted edge and physical modulation transfer on measured bins.',resolution_read),
    Operation('echo-agreement','Verify an independent complex echo train','Review','Check real matched delay pairs without inheriting the other acquisition phase.',echo_comparison,True),
    Operation('material-return','Verify material on an independent echo visit','Review','Separate physical mixture change from independent field change.',material_comparison,True),
    Operation('noise-spectrum','Measure chronological receive noise spectrum','Calibration','Read common dark samples, spectral shape, and measured coil coherence.',noise_spectral),
    Operation('noise-blocks','Check original quiet time blocks','Calibration','Read measured chronological centering variance.',noise_blocks),
    Operation('chronological-raw','Inspect readout voltages in chronological order','Source','Read actual receiver polarity, alarm evidence and shot clock before reconstruction.',chronological_readouts),
    Operation('trigger-clock','Audit original trigger chronology','Source','Reconstruct the recorded receiver row order and audit timing gaps.',scan_timing),
    Operation('raw-transfer','Verify held original complex receive transfer','Review','Fit selected samples and verify untouched complex readout rows.',complex_receiver_transfer,True),
    Operation('motion-return','Verify independent physical motion','Review','Validate the unsigned uncertainty and independent physical phase witness.',repeat_motion,True),
    Operation('motion-region','Check local motion measurement precision','Quantitate','Count phase uncertainty and principal wrap risk in an actual physical window.',motion_region),
    Operation('matching-bands','Compare matching physical Fourier bands','Review','Compare original samples from different declared physical grids on actual same wave numbers.',frequency_matched_images,True),
    Operation('shared-field','Resolve the field across separate echo visits','Review','Find the common B0 branch across two measured echo spacings.',paired_field,True),

)}
