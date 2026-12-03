"""Validate and preserve complex Cartesian MR receiver acquisitions byte for byte."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from numpy.lib import format as np_format

from .values import InputError, hash_value, integer, key, mapping, number, series, string, unique


SCHEMA = 'spinraster-cartesian/1'
MAX_UPLOAD = 30*1024**2
MAX_EXPANDED = 72*1024**2
MAX_CELLS = 6_000_000
ZIP_DATE = (2025,1,1,0,0,0)


def digest(payload):
    return sha256(payload).hexdigest()


def stable_json(value):
    try:
        return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
    except (ValueError,TypeError) as exc:
        raise InputError('Numbers in a source or evidence receipt must be finite JSON values.') from exc


def _no_duplicate(pairs):
    result = {}
    for value, item in pairs:
        if value in result:
            raise InputError(f'The JSON field {value} appears more than once.')
        result[value] = item
    return result


def read_json(payload,name,limit=250_000):
    if len(payload)>limit:
        raise InputError(f'{name} exceeds its manifest size limit.')
    try:
        return json.loads(payload.decode('utf-8'),object_pairs_hook=_no_duplicate,
                          parse_constant=lambda value: (_ for _ in ()).throw(InputError(f'{value} is not finite JSON.')))
    except (UnicodeError,json.JSONDecodeError) as exc:
        raise InputError(f'{name} must be a valid UTF-8 JSON object.') from exc


def zip_member(name,payload,compression=ZIP_DEFLATED):
    info = ZipInfo(name,date_time=ZIP_DATE)
    info.compress_type = compression
    info.external_attr = 0o100644 << 16
    return info,payload


def package(members):
    output = BytesIO()
    with ZipFile(output,'w',compression=ZIP_DEFLATED,compresslevel=5) as archive:
        for name,payload in members.items():
            archive.writestr(*zip_member(name,payload),compresslevel=5)
    return output.getvalue()


def npy_bytes(array):
    buffer = BytesIO()
    np.save(buffer,np.asarray(array),allow_pickle=False)
    return buffer.getvalue()


def array_from_bytes(raw,name,allowed_kinds,expected=None,maximum_cells=MAX_CELLS):
    try:
        buffer=BytesIO(raw)
        version=np_format.read_magic(buffer)
        if version==(1,0):
            shape,fortran,dtype=np_format.read_array_header_1_0(buffer,max_header_size=2048)
        elif version==(2,0):
            shape,fortran,dtype=np_format.read_array_header_2_0(buffer,max_header_size=2048)
        else:
            raise InputError(f'{name} requires a version 1 or 2 NPY header.')
        start=buffer.tell()
        if dtype.kind not in allowed_kinds or dtype.hasobject or fortran:
            raise InputError(f'{name} must use the declared numerical dtype and native row-major order.')
        if expected is not None and shape!=tuple(expected):
            raise InputError(f'{name} shape differs from the acquisition manifest.')
        total=1
        for dimension in shape:
            if not 1<=dimension<=maximum_cells:
                raise InputError(f'{name} contains dimensions outside the decoded amount limit.')
            total*=dimension
        if total>maximum_cells or total*dtype.itemsize!=len(raw)-start:
            raise InputError(f'{name} storage length differs from the decoded size or exceeds the limit.')
        array=np.frombuffer(raw,dtype=dtype,count=total,offset=start).reshape(shape)
        if array.dtype.kind=='f' and not np.isfinite(array).all():
            raise InputError(f'{name} contains a nonfinite observed code.')
        return array
    except (ValueError,TypeError,EOFError) as exc:
        if isinstance(exc,InputError):
            raise
        raise InputError(f'{name} requires a valid NumPy array with no serialized objects.') from exc


ARRAYS = {
    'receive': 'c',
    'receive_support': 'bu',
    'shot_seconds': 'f',
    'echo_seconds': 'f',
    'noise': 'c',
    'noise_support': 'bu',
    'coil_reference': 'c',
    'coil_reference_support': 'bu',
    'navigator': 'c',
    'navigator_support': 'bu',
    'navigator_rows': 'iu',
    'readout_direction': 'i',
    'field_echo': 'c',
    'field_echo_support': 'bu',
    'field_echo_seconds': 'f',
    'survey': 'f',
    'motion_witness': 'f',
    'material_witness': 'f',
}
REQUIRED = frozenset(('receive','receive_support','shot_seconds','echo_seconds'))
COMPLEMENTS = (
    ('noise','noise_support'),
    ('coil_reference','coil_reference_support'),
    ('navigator','navigator_support','navigator_rows','readout_direction'),
    ('field_echo','field_echo_support','field_echo_seconds'),
)


def mask_array(array,name):
    if array.dtype.itemsize!=1 or np.any(array>1):
        raise InputError(f'{name} must store original Boolean or byte 0/1 support.')
    return array.astype(bool,copy=False)


@dataclass(frozen=True)
class Prescription:
    field_x_mm: float
    field_y_mm: float
    coordinate_origin_mm: tuple
    readout_bandwidth_hz_per_pixel: float
    phase_blip_hz_per_pixel: float
    phase_encode_sign: int
    velocity_encoding_m_s: float | None
    reference_echo_pair: tuple
    resonance_delta_hz: float | None
    phase_order: str
    known_noise_density: float

    @classmethod
    def read(cls,raw):
        card=mapping(raw,'Cartesian acquisition prescription')
        fov=series(card.get('fov_mm'),'Field of view in X, Y mm',2,2)
        origin=series(card.get('origin_mm',[0,0]),'Native acquisition origin',2,2)
        direction=integer(card.get('phase_encode_sign',1),'Phase encode winding sign',-1,1)
        if not direction:
            raise InputError('The phase encoding direction must be either +1 or −1.')
        venc=card.get('venc_m_s')
        secondary=card.get('material_offset_hz')
        pair=series(card.get('phase_echo_pair',[0,1]),'Balanced and encoded echo indices',2,2)
        order=card.get('phase_row_order','canonical')
        if order not in ('canonical','alternating-readout'):
            raise InputError('Choose canonical or alternating readout row order.')
        return cls(number(fov[0],'Read FOV mm',1,2500),number(fov[1],'Phase FOV mm',1,2500),
                   tuple(number(x,'Coordinate origin mm',-10000,10000) for x in origin),
                   number(card.get('bandwidth_hz_per_pixel'),'Read bandwidth Hz/pixel',1,250000),
                   number(card.get('phase_blip_hz_per_pixel',20),'Phase blip Hz/pixel',.1,25000),
                   direction,None if venc is None else number(venc,'Velocity encoding m/s',.0001,30),
                   tuple(integer(x,'Velocity echo index',0,15) for x in pair),
                   None if secondary is None else number(secondary,'Signed second material offset Hz',-6000,6000),
                   order,number(card.get('noise_density',.01),'Reference noise level',1e-9,10000))

    def public(self):
        return {'field_of_view_mm':[self.field_x_mm,self.field_y_mm],'origin_mm':list(self.coordinate_origin_mm),
                'readout_bandwidth_hz_per_pixel':self.readout_bandwidth_hz_per_pixel,
                'phase_blip_hz_per_pixel':self.phase_blip_hz_per_pixel,'phase_encode_sign':self.phase_encode_sign,
                'velocity_encoding_m_s':self.velocity_encoding_m_s,'velocity_echo_pair':list(self.reference_echo_pair),
                'second_material_offset_hz':self.resonance_delta_hz,'phase_row_order':self.phase_order,
                'reference_noise_level':self.known_noise_density}


@dataclass(frozen=True)
class Capture:
    manifest: dict
    arrays: dict
    sha256: str
    prescription: Prescription
    coil_labels: tuple

    @property
    def id(self):
        return 'scan-'+self.sha256[:28]

    @property
    def title(self):
        return self.manifest['title']

    @property
    def visit(self):
        return self.manifest['visit']

    @property
    def phantom(self):
        return self.manifest['phantom']

    @property
    def experiment(self):
        return self.manifest['experiment']

    @property
    def native_orientation(self):
        return 'positive phase encode' if self.prescription.phase_encode_sign>0 else 'negative phase encode'

    @property
    def shape(self):
        return self.arrays['receive'].shape[-2:]

    @property
    def echoes(self):
        return self.arrays['receive'].shape[0]

    @property
    def coils(self):
        return self.arrays['receive'].shape[1]

    @property
    def x_mm(self):
        return np.arange(self.shape[1],dtype=float)*self.prescription.field_x_mm/self.shape[1]+self.prescription.coordinate_origin_mm[0]

    @property
    def y_mm(self):
        return np.arange(self.shape[0],dtype=float)*self.prescription.field_y_mm/self.shape[0]+self.prescription.coordinate_origin_mm[1]

    @property
    def kx(self):
        return (np.arange(self.shape[1],dtype=float)-self.shape[1]//2)/self.prescription.field_x_mm

    @property
    def ky(self):
        return (np.arange(self.shape[0],dtype=float)-self.shape[0]//2)/self.prescription.field_y_mm

    def point(self,echo,coil,row,col):
        value=self.arrays['receive'][echo,coil,row,col]
        direction=1 if 'readout_direction' not in self.arrays else int(self.arrays['readout_direction'][row])
        kx_index=col if direction>0 else self.shape[1]-col-1
        return {'source_id':self.id,'source_sha256':self.sha256,'echo_index':echo,'coil_index':coil,
                'coil_label':self.coil_labels[coil],'row':row,'column':col,
                'real_receiver_units':float(value.real),'imaginary_receiver_units':float(value.imag),
                'original_sample_supported':bool(self.arrays['receive_support'][echo,coil,row,col]),
                'phase_cycles_per_mm':float(self.ky[row]),'read_cycles_per_mm':float(self.kx[kx_index]),
                'raw_readout_direction':direction,'canonical_readout_sample_after_real_reversal':kx_index,
                'echo_delay_seconds':float(self.arrays['echo_seconds'][echo]),
                'row_trigger_seconds':float(self.arrays['shot_seconds'][echo,row])}

    def public(self):
        data=self.arrays['receive']
        supported=self.arrays['receive_support']
        return {'id':self.id,'sha256':self.sha256,'title':self.title,'visit':self.visit,'phantom':self.phantom,
                'experiment':self.experiment,'orientation':self.native_orientation,
                'provenance':self.manifest['provenance'],'source_note':self.manifest['source_note'],
                'shape':list(data.shape),'echo_count':self.echoes,'coil_count':self.coils,
                'coil_labels':list(self.coil_labels),'original_samples_retained':int(data.size),
                'original_samples_supported':int(supported.sum()),'array_members':sorted(self.arrays),
                'echo_seconds':self.arrays['echo_seconds'].tolist(),'encoding':self.prescription.public(),
                'calibration_parts_independent':bool(self.manifest.get('calibrations_independent',False))}


def array_shape(arrays,name,wanted):
    if arrays[name].shape!=wanted:
        raise InputError(f'Original {name} has shape {arrays[name].shape}. Expected {wanted}.')


def _paired_arrays(arrays):
    for group in COMPLEMENTS:
        have=[element in arrays for element in group]
        if any(have) and not all(have):
            raise InputError(f'The independent original {group[0]} requires {", ".join(group[1:])}.')
    for name,data in arrays.items():
        if name.endswith('_support'):
            arrays[name]=mask_array(data,name)
        elif data.dtype.kind in 'cf' and not np.isfinite(data).all():
            raise InputError(f'Original {name} has nonfinite recorded values.')


def _validate_cartesian(arrays):
    raw=arrays['receive']
    if raw.dtype.itemsize not in (8,16) or raw.ndim!=4:
        raise InputError('Original receive has [echo, coil, phase-encode, readout] dimensions and complex numerical dtype.')
    echoes,coils,height,width=raw.shape
    if not (1<=echoes<=16 and 1<=coils<=12 and 12<=height<=256 and 12<=width<=256 and raw.size<=MAX_CELLS):
        raise InputError('Native Cartesian dimensions exceed this offline workbench budget.')
    array_shape(arrays,'receive_support',raw.shape)
    array_shape(arrays,'shot_seconds',(echoes,height))
    array_shape(arrays,'echo_seconds',(echoes,))
    elapsed=arrays['echo_seconds']
    if (elapsed<0).any() or (elapsed>4.).any():
        raise InputError('Recorded echo delays must be within 0–4 seconds.')
    if np.max(np.abs(arrays['shot_seconds']))>1e9:
        raise InputError('The recorded time origin is outside the elapsed-clock range.')
    native=arrays['receive_support'].any(axis=(1,3))
    for index,flags in enumerate(native):
        if not flags.any():
            raise InputError(f'Echo {index} has no supported source rows.')
        times=arrays['shot_seconds'][index,flags]
        if np.unique(times).size!=times.size:
            raise InputError('Supported phase rows require distinct original trigger times per echo.')
    return echoes,coils,height,width


def _validate_calibration(arrays,coils,height,width):
    if 'noise' in arrays:
        noise=arrays['noise']
        if noise.ndim!=2 or noise.shape[0]!=coils or not 32<=noise.shape[1]<=64000:
            raise InputError('Independent noise uses [coil, chronological sample], at least 32 each.')
        array_shape(arrays,'noise_support',noise.shape)
    if 'coil_reference' in arrays:
        array_shape(arrays,'coil_reference',(coils,height,width))
        array_shape(arrays,'coil_reference_support',(coils,height,width))
    if 'navigator' in arrays:
        n=arrays['navigator'].shape[0]
        if not 1<=n<=min(height,48):
            raise InputError('Independent navigators need between 1 and 48 paired rows.')
        array_shape(arrays,'navigator',(n,2,width))
        array_shape(arrays,'navigator_support',(n,2,width))
        array_shape(arrays,'navigator_rows',(n,))
        array_shape(arrays,'readout_direction',(height,))
        row=arrays['navigator_rows']
        direction=arrays['readout_direction']
        if not (0<=row).all() or not (row<height).all() or not (np.diff(row.astype(np.int64))>0).all():
            raise InputError('The navigator phase row keys must increase inside the native phase extent.')
        if not np.isin(direction,(-1,1)).all() or np.unique(direction).size!=2:
            raise InputError('Alternating readout must retain both signed readout polarities.')
    if 'field_echo' in arrays:
        array_shape(arrays,'field_echo',(2,height,width))
        array_shape(arrays,'field_echo_support',(2,height,width))
        array_shape(arrays,'field_echo_seconds',(2,))
        source=arrays['field_echo_seconds']
        if source[0]<0 or source[1]>2. or not 10e-6<source[1]-source[0]:
            raise InputError('Independent field echoes need separately timed increasing delays.')


def _validate_witness(arrays,height,width):
    for name,columns in (('survey',5),('motion_witness',5),('material_witness',5)):
        if name not in arrays:
            continue
        witness=arrays[name]
        if witness.ndim!=2 or witness.shape[1]!=columns or not 1<=witness.shape[0]<=128:
            raise InputError(f'{name} must carry 1–128 independent five-column observations with the declared column layout.')
        r,c=witness[:,:2].T
        if not ((r>=0)&(r<height)&(c>=0)&(c<width)).all():
            raise InputError(f'{name} keys must lie within the physical image grid.')
        if name=='survey':
            if ((witness[:,-1]<0)|(witness[:,-1]>50)).any():
                raise InputError('Survey tolerances must be nonnegative millimetres.')
        elif ((witness[:,-1]<0)|(witness[:,-1]>15)).any():
            raise InputError(f'{name} has invalid witness error declarations.')


def validate_header(header,arrays,raw):
    header=mapping(header,'Native acquisition header')
    info={k:string(header.get(k),k.replace('_',' ').title(),500 if k=='source_note' else 140)
          for k in ('title','visit','phantom','experiment','provenance','source_note')}
    if info['provenance'] not in ('Procedural phantom acquisition','Instrument phantom acquisition'):
        raise InputError('Label the observation as a procedural or instrument phantom acquisition.')
    if type(header.get('calibrations_independent',False)) is not bool:
        raise InputError('The independent calibration declaration must be true or false.')
    _paired_arrays(arrays)
    echoes,coils,height,width=_validate_cartesian(arrays)
    labels=series(header.get('coil_labels'),'Recorded receiver coil IDs',coils,coils)
    names=tuple(unique([key(item,'Receiver coil ID') for item in labels],'Receiver coil IDs'))
    prescription=Prescription.read(header.get('encoding'))
    if prescription.velocity_encoding_m_s is not None:
        a,b=prescription.reference_echo_pair
        if a==b or max(a,b)>=echoes:
            raise InputError('A measured velocity encoding requires two different acquired echoes.')
    if prescription.phase_order=='alternating-readout' and 'navigator' not in arrays:
        raise InputError('Alternating readouts require the actual navigator and row directions.')
    _validate_calibration(arrays,coils,height,width)
    _validate_witness(arrays,height,width)
    for element in arrays.values():
        element.flags.writeable=False
    return Capture(header|info,arrays,digest(raw),prescription,names)


def make_capture(header,fields):
    if set(fields)-ARRAYS.keys():
        raise InputError('A native observation uses the declared MR acquisition members.')
    members={}
    records={}
    for label,item in fields.items():
        member='original/'+label+'.npy'
        payload=npy_bytes(item)
        members[member]=payload
        records[label]={'sha256':digest(payload),'bytes':len(payload)}
    return package({'acquisition.json':stable_json(header|{'format':SCHEMA,'arrays':records}),**members})


def _read_zip(raw):
    with ZipFile(BytesIO(raw)) as archive:
        files=archive.infolist()
        names=[item.filename for item in files]
        if len(names)!=len(set(names)) or len(names)>len(ARRAYS)+1:
            raise InputError('The MR original ZIP contains repeated or surplus members.')
        if 'acquisition.json' not in names or sum(item.file_size for item in files)>MAX_EXPANDED:
            raise InputError('The MR original ZIP lacks its header or exceeds its expanded size.')
        if any(item.is_dir() or item.flag_bits&1 for item in files):
            raise InputError('Directory and encrypted entries are not allowed in an MR observation.')
        if archive.getinfo('acquisition.json').file_size>160000:
            raise InputError('The MR original metadata exceeds the header limit.')
        header=mapping(read_json(archive.read('acquisition.json'),'Native MR acquisition'),'Native MR acquisition')
        if header.get('format')!=SCHEMA:
            raise InputError('Upload a spinraster-cartesian/1 source ZIP.')
        declarations=mapping(header.get('arrays'),'Named original arrays')
        if set(declarations)-ARRAYS.keys() or REQUIRED-set(declarations):
            raise InputError('The native source omits required arrays or declares unrecognized members.')
        if set(names)!={'acquisition.json',*(f'original/{label}.npy' for label in declarations)}:
            raise InputError('The native ZIP members differ from the exact manifest.')
        arrays={}
        for label,record in declarations.items():
            payload=archive.read(f'original/{label}.npy')
            expected={'bytes':len(payload),'sha256':digest(payload)}
            if mapping(record,'Array checksum')!=expected:
                raise InputError(f'The independent original {label} disagrees with its checksum or byte count.')
            arrays[label]=array_from_bytes(payload,label,ARRAYS[label])
    return validate_header(header,arrays,raw)


def parse_capture(raw):
    if not isinstance(raw,bytes) or not 0<len(raw)<=MAX_UPLOAD:
        raise InputError('A complete native MR source must be no larger than 30 MiB.')
    try:
        return _read_zip(raw)
    except (BadZipFile,KeyError,RuntimeError) as exc:
        raise InputError('The uploaded local MR ZIP could not be decoded.') from exc
