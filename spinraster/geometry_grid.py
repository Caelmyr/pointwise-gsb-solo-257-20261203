"""Recover an independently surveyed physical grid and test reserved fiducial positions."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import ConvexHull,QhullError

from .distortion import corrected_geometry
from .fourier import image
from .values import InputError,integer,number,option,percentiles,series,unique


def _survey(capture):
    if 'survey' not in capture.arrays:
        raise InputError('A physical calibration grid needs an independently surveyed array of original marks.')
    data=capture.arrays['survey']
    if data.shape[0]<4:
        raise InputError('At least four physically surveyed marks are needed for fitted and reserved roles.')
    source=data[:,[1,0]].copy()
    source[:,0]*=capture.prescription.field_x_mm/capture.shape[1]
    source[:,1]*=capture.prescription.field_y_mm/capture.shape[0]
    source+=np.asarray(capture.prescription.coordinate_origin_mm)
    native=data.copy()
    return source,native[:,2:4],native[:,-1],native[:,:2]


def _training_selection(settings,count,minimum):
    hold=series(settings.get('held_geometry_rows',[count-1]),'Survey markers reserved for physical validation',1,count-minimum)
    idx=unique([integer(one,'Reserved survey row',0,count-1) for one in hold],'Reserved survey rows')
    fit=np.ones(count,bool)
    fit[idx]=False
    return fit


def _fit_seed(source,physical,training):
    x=source[training]
    y=physical[training]
    centre=x.mean(axis=0)
    scale=np.maximum(x.std(axis=0),1e-8)
    return (x-centre)/scale,y,centre,scale


def _similarity(source,physical,weights,settings):
    source_mean=np.average(source,axis=0,weights=weights)
    physical_mean=np.average(physical,axis=0,weights=weights)
    x=source-source_mean
    y=physical-physical_mean
    cross=(x*weights[:,None]).T@y
    u,s,v=np.linalg.svd(cross)
    signs=np.diag((1.,np.linalg.det(u@v)))
    rot=u@signs@v
    spread=float(np.sum(weights[:,None]*x*x))
    if spread<1e-12 or s[1]<s[0]*1e-4:
        raise InputError('The training fiducials do not independently define anchor, orientation and scale.')
    absolute=float(np.trace(np.diag(s)@signs)/spread)
    transformation=rot*absolute
    delta=physical_mean-source_mean@transformation
    return transformation,delta,float(s[0]/s[1])


def _affine(source,physical,training,weights):
    x,y,mean,scale=_fit_seed(source,physical,training)
    design=np.column_stack((x,np.ones(len(x))))
    strength=np.sqrt(weights)
    coef,_,rank,singular=np.linalg.lstsq(design*strength[:,None],y*strength[:,None],rcond=None)
    if rank<3 or singular[0]/singular[-1]>400:
        raise InputError('The training survey does not span two physically independent grid directions.')
    basis=coef[:2]/scale[:,None]
    translation=coef[2]-mean@basis
    return basis,translation,float(singular[0]/singular[-1])


def _within_hull(points,train):
    try:
        hull=ConvexHull(train)
    except QhullError as exc:
        raise InputError('The surveyed training grid needs a nonzero physical area.') from exc
    inequality=points@hull.equations[:,:2].T+hull.equations[:,2]
    valid=(inequality<=1e-8).all(axis=-1)
    return valid,float(hull.volume),hull.vertices.tolist()


def _remeasure(capture,settings):
    mode=option(settings.get('geometry_original_mode','cartesian'),'Remapped source measurement',('cartesian','field-corrected'))
    if mode=='field-corrected':
        corrected=corrected_geometry(capture,settings)
        return corrected.corrected,corrected.support
    output=image(capture,settings)
    return output.magnitude,output.signal_support


def _raw_grid(capture):
    x,y=np.meshgrid(capture.x_mm,capture.y_mm)
    return np.stack((x,y),axis=-1)


def _inverse_sample(capture,value,valid,basis,shift):
    physical=_raw_grid(capture)
    inverse=(physical-shift)@np.linalg.inv(basis)
    xs=(inverse[...,0]-capture.x_mm[0])*(capture.shape[1]/capture.prescription.field_x_mm)
    ys=(inverse[...,1]-capture.y_mm[0])*(capture.shape[0]/capture.prescription.field_y_mm)
    coords=np.stack((ys,xs))
    expression=map_coordinates(value,coords,order=1,mode='constant',cval=0.,prefilter=False)
    supported=map_coordinates(valid.astype(float),coords,order=1,mode='constant',cval=0.,prefilter=False)>=1.-1e-9
    return expression,supported,inverse


@dataclass(frozen=True)
class GeometryGrid:
    reconstructed: np.ndarray
    source_support: np.ndarray
    grid_valid: np.ndarray
    far_outside: np.ndarray
    residual_x: np.ndarray
    residual_y: np.ndarray
    image_support: np.ndarray
    report: dict


def physical_grid(capture,settings):
    raw,physical,tolerance,marked=_survey(capture)
    kind=option(settings.get('physical_grid_model','affine'),'Physical scanner grid model',('similarity','affine'))
    fitting=_training_selection(settings,len(raw),3)
    floor=number(settings.get('survey_fit_noise_floor_mm',.05),'Minimum independent survey error scale mm',.0001,10.)
    weights=1/np.maximum(tolerance[fitting],floor)**2
    if kind=='similarity':
        mat,dx,condition=_similarity(raw[fitting],physical[fitting],weights,settings)
    else:
        mat,dx,condition=_affine(raw,physical,fitting,weights)
    determinant=float(np.linalg.det(mat))
    if not np.isfinite(mat).all() or determinant<=.01:
        raise InputError('The measured non-reflected physical geometry does not have a stable inverse.')
    transformed=raw@mat+dx
    error=np.linalg.norm(transformed-physical,axis=1)
    unbiased=~fitting
    consensus=error<=np.maximum(tolerance,floor)
    sample,evidence=_remeasure(capture,settings)
    adjusted,returned,inverse=_inverse_sample(capture,sample,evidence,mat,dx)
    outer=_raw_grid(capture)
    known,space,poly=_within_hull(inverse,raw[fitting])
    supported=returned&known
    proof=[]
    for idx,t in enumerate(marked):
        proof.append({'source_measured_rc':t.tolist(),'reserved_physical_witness':bool(unbiased[idx]),
                      'survey_certified_xy_mm':physical[idx].tolist(),'model_mapped_xy_mm':transformed[idx].tolist(),
                      'absolute_held_or_fit_error_mm':float(error[idx]),'independent_tolerance_mm':float(tolerance[idx]),
                      'source_marker_agrees':bool(consensus[idx])})
    residual=np.linalg.norm(mat,axis=0)
    info={'qualified_independent_survey_rows':int(unbiased.sum()),
          'fitted_physical_grid_model':kind,'training_original_marker_count':int(fitting.sum()),
          'training_hull_original_area_mm_squared':space,'training_hull_vertex_training_indices':poly,
          'same_physical_grid_map_xy':mat.tolist(),'physical_grid_shift_mm':dx.tolist(),
          'directional_scale_factor_xy':residual.tolist(),'estimation_condition_number':condition,
          'mapped_geometry_jacobian':determinant,
          'fit_error_mm_quantiles':percentiles(error[fitting]),'held_error_mm_quantiles':percentiles(error[unbiased]),
          'separate_held_points_passed':int((consensus&unbiased).sum()),'each_original_survey_mark':proof,
          'interpolated_within_real_original_hull_pixels':int(supported.sum()),
          'sampled_outside_calibration_hull_pixels':int((returned&~known).sum()),
          'real_original_surveys_are_not_refitted_after_held_validation':True}
    difference=outer-inverse
    return GeometryGrid(adjusted,evidence,supported,returned&~known,difference[...,0],difference[...,1],returned,info)
