"""Compare separately sampled array calibrations and virtual receiver subspaces."""

from dataclasses import dataclass

import numpy as np

from .fourier import canonical,inverse,native_echo,root_sum_square
from .quality import guard_compatibility
from .receiver import apply_whitening,coil_survey,fit_noise
from .values import Crop,InputError,integer,number,percentiles,series,unique


def _select_coils(capture,settings):
    offered=settings.get('receiver_subset',list(capture.coil_labels))
    listed=unique(list(series(offered,'Selected physical receivers',1,capture.coils)),'Selected receiver IDs')
    if any(not isinstance(item,str) or item not in capture.coil_labels for item in listed):
        raise InputError('Every selected physical receiver ID must exist in that native archive.')
    return [capture.coil_labels.index(one) for one in listed]


def _noise_covariance_for(noise,indices,floor):
    cov=noise.covariance[np.ix_(indices,indices)]
    eigen,vectors=np.linalg.eigh(cov)
    threshold=floor*float(eigen.max())
    basis=(vectors/np.sqrt(np.maximum(eigen,threshold)))@vectors.conj().T
    return cov,basis


def _phase_roi(capture,options):
    ny,nx=capture.shape
    chosen=options.get('coil_training_roi',[ny//5,ny-ny//5,nx//5,nx-nx//5])
    selection=Crop.parse({'window':chosen},capture.shape,minimum_rows=3,minimum_cols=3)
    return selection


def _principal_receivers(calibration,calibration_support,region,rx_equivalence,indices):
    clip=calibration_support[region.slices]
    if clip.sum()<len(indices)+3:
        raise InputError('The selected survey region has too few independent receiver calibration samples.')
    selected=calibration[indices,region.first_row:region.last_row,region.first_col:region.last_col]
    whitened=rx_equivalence@selected[:,clip]
    data=whitened@whitened.conj().T/whitened.shape[1]
    values,directions=np.linalg.eigh(data)
    sort=np.argsort(values)[::-1]
    return values[sort],directions[:,sort],int(clip.sum())


def _measurement_columns(array,whitener):
    return np.einsum('ij,j...->i...',whitener,array,optimize=True)


def _project_virtual(signal,vectors,total):
    selected=vectors[:,:total]
    return np.einsum('ij,i...->j...',selected.conj(),signal,optimize=True)


def _receiver_image(capture,options,whitener,indices):
    index=native_echo(capture,options)
    acquired,support=canonical(capture,index)
    picked=support[indices]
    common=picked.all(axis=0)
    if not common.any():
        raise InputError('The selected receiver paths have no common native sample support.')
    signal=inverse(np.where(common,acquired[indices],0.))
    combined=_measurement_columns(signal,whitener)
    return combined,common


@dataclass(frozen=True)
class VirtualReceiver:
    full_image: np.ndarray
    compressed_image: np.ndarray
    content_fraction: np.ndarray
    spatial_support: np.ndarray
    retained_channels: np.ndarray
    receiver_selection: list
    report: dict


def virtual_receivers(capture,settings):
    declared=_select_coils(capture,settings)
    noise=fit_noise(capture,settings)
    survey=coil_survey(capture,settings)
    region=_phase_roi(capture,settings)
    floor=number(settings.get('virtual_eigenvalue_floor',.00001),'Relative measured receiver variance floor',1e-9,.2)
    cov,white=_noise_covariance_for(noise,declared,floor)
    eigen,basis,count=_principal_receivers(survey.reference_original,survey.support,region,white,declared)
    channels=integer(settings.get('virtual_coils',max(1,len(declared)//2)),'Retained virtual receiver count',1,len(declared))
    source,common=_receiver_image(capture,settings,white,declared)
    projection=_project_virtual(source,basis,channels)
    usual=root_sum_square(source)
    shrunk=root_sum_square(projection)
    valid=survey.support&(usual>=.06*usual.max())&(usual>0)
    fraction=np.divide(shrunk**2,usual**2,out=np.zeros_like(usual),where=valid)
    input_noise=white@cov@white.conj().T
    operator=basis[:,:channels]
    virtual_noise=operator.conj().T@input_noise@operator
    calibration_fraction=float(eigen[:channels].sum()/max(eigen.sum(),1e-16))
    info={'retained_virtual_receiver_count':channels,'listed_physical_receiver_indices':declared,
          'listed_physical_receiver_names':[capture.coil_labels[i] for i in declared],
          'actual_original_encoding_fraction':float(common.mean()),'calibration_training_roi_rc':region.as_list(),
          'true_training_support_pixels':count,'sorted_reference_energy_per_noise_unit':eigen.tolist(),
          'observed_global_reference_energy_fraction':calibration_fraction,
          'local_reconstructed_signal_energy_fraction_quantiles':percentiles(fraction[valid]),
          'virtual_noise_covariance_deviation_from_white':float(np.linalg.norm(virtual_noise-np.eye(channels))),
          'physically_supported_reconstruction_pixels':int(valid.sum()),
          'receiver_noise_whitening_uses_same_capture_independent_quiet_samples':True,
          'virtual_channel_projection_is_measured_from_separate_coil_survey':True}
    return VirtualReceiver(usual,shrunk,fraction,valid,projection,declared,info)


def _coil_alignments(survey_a,survey_b,matches):
    one=survey_a.sensitivity[matches[0]]
    two=survey_b.sensitivity[matches[1]]
    norm_a=root_sum_square(one)
    norm_b=root_sum_square(two)
    strength=np.sqrt(norm_a*norm_b)
    covariance=np.einsum('ijk,ijk->jk',one.conj(),two,optimize=True)
    phase=np.angle(covariance)
    normal=np.divide(abs(covariance),norm_a*norm_b,out=np.zeros_like(norm_a),where=strength>0.)
    # Absolute phase of separately measured maps has arbitrary common local
    # phase. Rotate by the one shared phase estimated from all retained coils.
    aligned=two*np.exp(-1j*phase)[None]
    deviation=root_sum_square(aligned-one)
    return normal,deviation,phase,strength


def _common_receiver_ids(a,b):
    common=[name for name in a.coil_labels if name in b.coil_labels]
    if len(common)<2:
        raise InputError('Array calibration transfer needs at least two common original receiver identities.')
    indices=[[a.coil_labels.index(name) for name in common],[b.coil_labels.index(name) for name in common]]
    return common,indices


@dataclass(frozen=True)
class IndependentArray:
    similarity: np.ndarray
    error: np.ndarray
    phase: np.ndarray
    support: np.ndarray
    accepted: np.ndarray
    report: dict


def compare_calibrations(first,returned,settings):
    guard_compatibility(first,returned)
    names,indices=_common_receiver_ids(first,returned)
    first_noise=fit_noise(first,settings)
    returned_noise=fit_noise(returned,settings)
    sa=coil_survey(first,settings)
    sb=coil_survey(returned,settings)
    a=first_noise.covariance[np.ix_(indices[0],indices[0])]
    b=returned_noise.covariance[np.ix_(indices[1],indices[1])]
    level=np.sqrt(np.sqrt(np.diag(a).real*np.diag(b).real))
    diff=np.linalg.norm((b-a)/np.outer(level,level))
    floor=number(settings.get('minimum_array_overlap',.95),'Minimum observed complex sensitivity overlap',.05,1.)
    maximum=number(settings.get('maximum_array_covariance_change',.33),'Maximum scaled receiver covariance change',.005,30.)
    similarity,error,phase,strength=_coil_alignments(sa,sb,indices)
    attached=sa.support&sb.support&(strength>1e-6)
    accepted=attached&(similarity>=floor)&(diff<=maximum)
    report={'shared_physical_coil_labels':names,'same_site_survey_supported_cells':int(attached.sum()),
            'relative_coil_overlap_quantiles':percentiles(similarity[attached]),
            'coherently_aligned_sensitivity_error_quantiles':percentiles(error[attached]),
            'separately_measured_whitened_noise_covariance_change':float(diff),
            'maximum_allowed_covariance_change':maximum,'minimum_spatial_coil_overlap':floor,
            'original_places_passing_both_independent_calibrations':int(accepted.sum()),
            'same_receiver_variances_not_assumed':True,
            'relative_shared_phase_is_optimized_on_each_actual_common_site':True,
            'first_separate_noise_samples':first_noise.report['common_supported_receiver_samples'],
            'independent_return_noise_samples':returned_noise.report['common_supported_receiver_samples']}
    return IndependentArray(similarity,error,phase,attached,accepted,report)
