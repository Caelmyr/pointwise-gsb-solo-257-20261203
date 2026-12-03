"""Deterministic readouts for labelled inert teaching phantoms."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.ndimage import map_coordinates

from .fourier import forward
from .native import make_capture
from .values import InputError


N=64
Y,X=np.indices((N,N),dtype=float)
NOISE_MIX=np.array([[1.,.32,.03,.08],[.32,1.,.19,.14],[.03,.19,1.,.21],[.08,.14,.21,1.]])


@dataclass(frozen=True)
class Scene:
    name: str
    title: str
    experiment: str
    seed: int
    read_bandwidth: float=180.
    phase_sign: int=1
    changed: bool=False
    venc: float|None=None


SCENES={one.name:one for one in (
    Scene('geometry-narrow','Resolution phantom · 60 Hz/pixel','bandwidth',31,60.),
    Scene('geometry-wide','Resolution phantom · 180 Hz/pixel','bandwidth',33),
    Scene('geometry-narrow-return','Resolution phantom · independent narrow return','bandwidth',38,60.),
    Scene('geometry-wide-return','Resolution phantom · independent wide return','bandwidth',41),
    Scene('parallel-coils','Four-coil phantom · every second phase row','parallel',46),
    Scene('parallel-change','Four-coil phantom · independent loaded array','parallel',51,changed=True),
    Scene('navigator-drift','Alternating readouts · drifting row phase','navigator',57),
    Scene('navigator-revisit','Alternating readouts · independent drift','navigator',63,changed=True),
    Scene('field-plus','Distortion phantom · positive phase encode','distortion',69),
    Scene('field-minus','Distortion phantom · reversed phase encode','distortion',74,phase_sign=-1),
    Scene('material-echoes','Two sealed reservoirs · five complex echoes','material',79),
    Scene('material-return','Two sealed reservoirs · independent echo train','material',82,changed=True),
    Scene('partial-sweep','Phase reference phantom · partial slow axis','partial',86),
    Scene('partial-full','Phase reference phantom · independent full matrix','partial',89,changed=True),
    Scene('edge-qa','Uniform phantom · independent slanted edge','resolution',91),
    Scene('slow-encoding','Motion cartridge · 0.12 m/s encoding','motion',88,venc=.12),
    Scene('fast-encoding','Motion cartridge · 0.50 m/s encoding','motion',93,venc=.50),
    Scene('slow-return','Motion cartridge · independent short range','motion',97,venc=.12),
    Scene('fast-return','Motion cartridge · independent long range','motion',101,venc=.50),
)}


def public():
    return [{'id':s.name,'title':s.title,'experiment':s.experiment,
             'description':'Procedural inert phantom acquisition with original receiver support.'} for s in SCENES.values()]


def _complex(rng,shape,sigma):
    return sigma*(rng.normal(size=shape)+1j*rng.normal(size=shape))


def _point(col,row,spread):
    return np.exp(-((X-col)**2+(Y-row)**2)/(2*spread**2))


def _vessel():
    return .27*np.exp(-(((X-32)/21.)**6+((Y-33)/19.)**6))


def _base():
    return _vessel()+.59*_point(24,20,2.1)+.47*_point(31,45,2.9)


def _coils(count,loaded):
    if count==1:
        return np.ones((1,N,N),dtype=complex)
    sources=((11,11),(52,13),(12,52),(51,49))
    images=[]
    for index,(here,there) in enumerate(sources):
        if loaded and index>=2:
            there=19.
        shift=.025*index if loaded else 0.
        bias=.31+.76*np.exp(-((X-here)/22.)**2-((Y-there)/27.)**2)
        phase=.018*X*index-.011*Y*index+shift
        images.append(bias*np.exp(1j*phase))
    return np.stack(images)


def _clock(rng,echoes,shot_order):
    interval=.0095
    physical=shot_order*interval+.010
    return np.asarray([physical+index*.87+rng.uniform(-.001,.001,N) for index in range(echoes)],dtype=np.float64)


def _receive(rng,images,noise):
    raw=forward(images)
    measured=raw+_complex(rng,raw.shape,noise)
    return measured.astype(np.complex64)


def _voltage_noise(rng,coils,noise,loaded=False):
    mix=NOISE_MIX.copy()[:coils,:coils]
    if loaded and coils>1:
        mix[0,1]=mix[1,0]=.53
    return (np.linalg.cholesky(mix)@_complex(rng,(coils,1536),noise)).astype(np.complex64)


def _field_echo(rng,field_hz,mask,reverse):
    echo=np.array([.0024,.0052 if reverse else .0043])
    ref=np.where(mask,.73,.10)
    phases=[.07+2*np.pi*field_hz*t for t in echo]
    echo_planes=np.stack([ref*np.exp(1j*phase) for phase in phases])
    evidence=echo_planes+_complex(rng,echo_planes.shape,.0018)
    valid=np.broadcast_to(mask,evidence.shape).copy()
    return {'field_echo':evidence.astype(np.complex64),'field_echo_support':valid,'field_echo_seconds':echo}


def _read_shift(image,columns):
    spatial=np.fft.fftfreq(N)[None,:]
    return np.fft.ifft(np.fft.fft(image,axis=1)*np.exp(-2j*np.pi*spatial*columns),axis=1)


def _geometry(scene,rng):
    data=_vessel()+.024*((Y-36)**2+(X-33)**2<=11)
    markers=((27.5,19.),(32.5,19.))
    spectral=(150.,-150.)
    scale=scene.read_bandwidth
    data=data+_read_shift(_point(*markers[0],.77),spectral[0]/scale)
    data=data+.82*_read_shift(_point(*markers[1],.77),spectral[1]/scale)
    raw=_receive(rng,data[None,None],.0095*np.sqrt(scale/60.))
    witness=np.array([[19.,27.5,27.5+rng.normal(0,.012),19.+rng.normal(0,.012),.12],
                      [19.,32.5,32.5+rng.normal(0,.012),19.+rng.normal(0,.012),.12]])
    return raw,{'survey':witness},np.array([.0042])


def _parallel(scene,rng):
    sensitivity=_coils(4,scene.changed)
    image=_base()*np.exp(.12j+.028j*(Y-32))
    signal=sensitivity*image
    native=_receive(rng,signal[None],.008)
    covered=np.ones(native.shape,dtype=bool)
    covered[:,:,1::2]=False
    # Receiver values outside the recorded support are placeholders. Only the mask qualifies them.
    native[~covered]=0.
    # A separate homogeneous calibration object provides a fully sampled complex coil survey.
    uniform=np.exp(-(((X-32)/31.)**8+((Y-33)/31.)**8))
    calibration=_receive(rng,sensitivity*uniform,.003)
    ref_support=np.ones(calibration.shape,dtype=bool)
    if scene.changed:
        ref_support[0,6,13]=False
    fields={'receive_support':covered,'coil_reference':calibration,
            'coil_reference_support':ref_support}
    return native,fields,np.array([.0065])


def _navigator(scene,rng):
    image=_base()+.28*_point(39,27,1.3)
    raw=_receive(rng,image[None,None],.0035)
    samples=np.linspace(-1,1,N,endpoint=False)
    phase=.67+.42*samples[None,:]+.24*((np.arange(N)[:,None]-32)/32.)**2
    if scene.changed:
        phase=phase+.18+.11*samples**2
    direction=np.where(np.arange(N)%2==0,1,-1).astype(np.int8)
    backward=direction<0
    raw[:,:,backward]*=np.exp(1j*phase[backward])
    raw[:,:,backward]=raw[:,:,backward,::-1]
    rows=np.array([6,17,27,40,52,59],dtype=np.int32)
    # The simulator acquires each navigator on its own receiver with a common
    # spatial reference but different read direction and independent sample noise.
    base=(.70+.24*np.hanning(N))[None,:]*np.exp(.20j*samples[None,:])
    first=np.broadcast_to(base,(len(rows),N))
    second=first*np.exp(1j*phase[rows])
    both=np.stack((first,second),axis=1)
    both=both+_complex(rng,both.shape,.011)
    support=np.ones(both.shape,dtype=bool)
    support[1,1,5:10]=False
    if scene.changed:
        support[4,0,39:45]=False
    fields={'navigator':both.astype(np.complex64),'navigator_support':support,
            'navigator_rows':rows,'readout_direction':direction}
    return raw,fields,np.array([.0092])


def _phase_deformed(image,field,bw,sign):
    # Solve the monotone teaching warp for the physical coordinate of each
    # observed pixel, preserving periodic Cartesian phase encoding along Y.
    source=Y.copy()
    for _ in range(11):
        sampled=map_coordinates(field,np.stack((source,X)),order=1,mode='wrap')
        source=Y-sign*sampled/bw
    return map_coordinates(image,np.stack((source,X)),order=1,mode='wrap')


def _distortion(scene,rng):
    centres=((21.,18.),(40.,21.),(32.,45.),(24.,38.))
    substance=_vessel()
    for idx,pair in enumerate(centres):
        substance=substance+(.72+.04*idx)*_point(*pair,1.15)
    field=44.+28*np.sin((Y-28)/18)+16*np.sin((X-20)/14)
    bw=20.
    shifted=_phase_deformed(substance,field,bw,scene.phase_sign)
    raw=_receive(rng,shifted[None,None],.005)
    visible=np.ones((N,N),bool)
    visible[:5]=False
    visible[-5:]=False
    visible[:,55:59]=False
    fields=_field_echo(rng,field,visible,scene.phase_sign<0)
    surveys=[]
    for col,row in centres:
        apparent=row+scene.phase_sign*field[int(row),int(col)]/bw
        surveys.append([apparent,col,col+rng.normal(0,.032),row+rng.normal(0,.032),.40])
    fields['survey']=np.array(surveys,dtype=float)
    return raw,fields,np.array([.0135])


def _material(scene,rng):
    echo=np.array([.0021,.0043,.0065,.0091,.0122])
    x0=38. if not scene.changed else 40.
    background=.23
    composition=np.where((Y-32)**2+(X-x0)**2<82,.51,background)
    field=37.+.86*(X-32)
    base=_base()
    late=[]
    for time in echo:
        mixing=(1-composition)+composition*np.exp(2j*np.pi*(-217)*time)
        complex=base*mixing*np.exp((2j*np.pi*field-18.)*time)
        late.append(complex)
    receive=_receive(rng,np.stack(late)[:,None],.006)
    fields={'material_witness':np.array([[32.,x0,.51+rng.normal(0,.002),18.+rng.normal(0,.08),.02],
                       [33.,20.,background+rng.normal(0,.002),18.+rng.normal(0,.08),.02]])}
    return receive,fields,echo


def _motion(scene,rng):
    echo=np.array([.0047,.0082])
    slow=(X-19)**2+(Y-31)**2<23
    fast=(X-44)**2+(Y-31)**2<27
    speeds=np.where(slow,.010,np.where(fast,.310,0.))
    amplitude=np.where(slow|fast,.20,.33)
    phase=.14+.003*Y+rng.normal(0,.006,(N,N))
    balanced=amplitude*np.exp(1j*phase)
    encoded=amplitude*np.exp(1j*(phase+np.pi*speeds/scene.venc))
    native=_receive(rng,np.stack((balanced,encoded))[:,None],.028)
    witness=np.array([[31.,19.,.010+rng.normal(0,.0006),1.13,.0014],
                      [31.,44.,.310+rng.normal(0,.001),1.13,.0022]])
    return native,{'motion_witness':witness},echo


def _asymmetric(scene,rng):
    contrast=_base()+.35*_point(39,27,1.1)
    phase=.15*np.sin(Y/13)+.12*np.cos(X/11)+.024*(Y-32)
    raw=_receive(rng,(contrast*np.exp(1j*phase))[None,None],.003)
    original=np.ones(raw.shape,dtype=bool)
    if not scene.changed:
        original[:,:,:15]=False
        raw[~original]=0.
    return raw,{'receive_support':original},np.array([.006])

def _tilted_edge(scene,rng):
    boundary=23.0+(Y-16)*.126
    soften=.65
    amplitude=.26+.48*(.5+.5*np.tanh((X-boundary)/soften))
    aperture=1/(1.+np.exp((abs(Y-32)-26)/1.1))
    receive=_receive(rng,(amplitude*aperture)[None,None],.0075)
    return receive,{},np.array([.0045])


BUILDERS={'bandwidth':_geometry,'parallel':_parallel,'navigator':_navigator,'distortion':_distortion,
          'material':_material,'motion':_motion,'partial':_asymmetric,'resolution':_tilted_edge}


@lru_cache(maxsize=3)
def capture_bytes(name):
    if name not in SCENES:
        raise InputError('Choose one of the listed procedural phantom acquisitions.')
    scene=SCENES[name]
    rng=np.random.default_rng(scene.seed)
    raw,extra,echo=BUILDERS[scene.experiment](scene,rng)
    _,coils,rows,_=raw.shape
    schedule=np.argsort(np.abs(np.arange(rows)-rows//2)) if scene.experiment=='parallel' else np.arange(rows)
    relative=np.empty_like(schedule)
    relative[schedule]=np.arange(rows)
    noise_scale={'motion':.028,'bandwidth':.0095*np.sqrt(scene.read_bandwidth/60.)}.get(scene.experiment,.008)
    noise=_voltage_noise(rng,coils,noise_scale,scene.changed)
    noise_support=np.ones(noise.shape,dtype=bool)
    noise_support[:,307:310]=False
    fields={'receive':raw,'receive_support':np.ones(raw.shape,dtype=bool),
            'shot_seconds':_clock(rng,len(echo),relative),'echo_seconds':echo,'noise':noise,
            'noise_support':noise_support,**extra}
    header={'title':scene.title,'visit':name,'phantom':f'sealed-inert-{scene.experiment}',
            'experiment':scene.experiment,'provenance':'Procedural phantom acquisition',
            'source_note':'Complex Cartesian readouts, measured timing records, original missing sample rules and separate simulated instrument calibrations. The inserts represent inert teaching materials.',
            'calibrations_independent':True,'coil_labels':[f'RX-{q+1}' for q in range(coils)],
            'encoding':{'fov_mm':[64,64],'origin_mm':[0,0],'bandwidth_hz_per_pixel':scene.read_bandwidth,
                        'phase_blip_hz_per_pixel':20.,'phase_encode_sign':scene.phase_sign,'venc_m_s':scene.venc,
                        'phase_row_order':'alternating-readout' if scene.experiment=='navigator' else 'canonical',
                        'material_offset_hz':-217. if scene.experiment=='material' else None,'noise_density':noise_scale}}
    return make_capture(header,fields)
