"""Build and verify lossless findings for offline handover between project volumes."""

from dataclasses import dataclass
from io import BytesIO
from zipfile import BadZipFile, ZipFile

from .layers import check_member_name, render_members
from .native import digest, package, parse_capture, read_json, stable_json
from .results import calculate, normalize, reproduce
from .storage import capture_id
from .values import Conflict, InputError, hash_value, mapping, series, string


EXCHANGE='spinraster-finding-exchange/1'
MAX_TRANSFER=70*1024**2
MAX_UNPACKED=200*1024**2


def evidence_bundle(library,saved):
    stored=saved['measurement']
    measured=reproduce(library,stored)
    need=[key for key in (measured.request['source_id'],measured.request['return_id']) if key is not None]
    members=render_members(measured.view.layers)
    members['measurement.json']=stable_json({'request':measured.request,'result':measured.result,
                                               'fingerprint':measured.fingerprint,'id':measured.identifier})
    items=[]
    for identity in need:
        payload,filename=library.source_bytes(identity)
        path=f'originals/{identity}.zip'
        members[path]=payload
        source_record={'id':identity,'filename':filename,'sha256':digest(payload),'member':path,'bytes':len(payload)}
        items.append(source_record)
    marker={'schema':EXCHANGE,'finding':{key:saved[key] for key in ('id','title','note','created_at')},
            'originals':items,'member_sha256':{path:digest(data) for path,data in members.items()},
            'original_payloads_are_unmodified':True,'physical_axes_and_native_support_included':True}
    archive=package({'exchange.json':stable_json(marker),**members})
    if len(archive)>MAX_TRANSFER:
        raise InputError('This saved observation exceeds the 70 MiB exchange size. Download its layers and individual originals.')
    return archive


@dataclass(frozen=True)
class InspectExchange:
    originals: tuple
    measurement: object
    naming: dict
    id: str
    evidence_member_count: int

    def report(self):
        return {'archive_fingerprint':self.id,'finding':self.naming,'originals':[item[0].public() for item in self.originals],
                'measurement_fingerprint':self.measurement.fingerprint,
                'independent_member_digest_verifications':self.evidence_member_count,'locally_reproduced':True}


def _bundle_content(raw):
    if not 0<len(raw)<=MAX_TRANSFER:
        raise InputError('An evidence exchange archive may use up to 70 MiB.')
    try:
        with ZipFile(BytesIO(raw)) as zip_file:
            entries=zip_file.infolist()
            names=[check_member_name(row.filename) for row in entries]
            if len(names)!=len(set(names)) or len(names)>120 or sum(row.file_size for row in entries)>MAX_UNPACKED:
                raise InputError('The evidence archive has duplicate members or exceeds decoded resource limits.')
            if 'exchange.json' not in names or 'measurement.json' not in names:
                raise InputError('The file does not include exchange.json and measurement.json.')
            manifest=mapping(read_json(zip_file.read('exchange.json'),'Evidence exchange manifest'),'Evidence exchange manifest')
            if manifest.get('schema')!=EXCHANGE:
                raise InputError('This evidence exchange format is not supported.')
            hashes=mapping(manifest.get('member_sha256'),'Digest of every attached evidence file')
            if set(names)-{'exchange.json'}!=set(hashes):
                raise InputError('The archive contents differ from the evidence file list.')
            contents={}
            for name,checksum in hashes.items():
                if not name.startswith(('layers/','originals/')) and name!='measurement.json':
                    raise InputError('The exchange includes an unrelated attachment path.')
                payload=zip_file.read(name)
                if digest(payload)!=hash_value(checksum):
                    raise Conflict(f'The saved evidence has a different digest for {name}.')
                contents[name]=payload
            return manifest,contents
    except (BadZipFile,RuntimeError,KeyError) as exc:
        if isinstance(exc,Conflict):
            raise
        raise InputError('The evidence attachment archive could not be opened and verified.') from exc


def inspect_exchange(raw):
    manifest,members=_bundle_content(raw)
    saved=mapping(read_json(members['measurement.json'],'Measurement record',5_000_000),'Measurement record')
    intent=normalize(saved.get('request'))
    renamed=mapping(manifest.get('finding'),'Finding name')
    details={'title':string(renamed.get('title'),'Finding title',120),
             'note':string(renamed['note'],'Finding note',1200) if renamed.get('note') else ''}
    sources={}
    for entry in series(manifest.get('originals'),'Exact original attachments',1,2):
        row=mapping(entry,'Original attachment')
        id=capture_id(row.get('id'))
        path=f'originals/{id}.zip'
        if row.get('member')!=path or path not in members or id in sources:
            raise Conflict('The exact original path or identity is inconsistent.')
        native=members[path]
        if row.get('bytes')!=len(native) or hash_value(row.get('sha256'))!=digest(native):
            raise Conflict('The saved original size or digest no longer matches this exchange.')
        capture=parse_capture(native)
        if capture.id!=id:
            raise Conflict('The original capture ID does not match its native bytes.')
        sources[id]=(capture,native,string(row.get('filename'),'Original filename',140))
    need={v for v in (intent['source_id'],intent['return_id']) if v is not None}
    if set(sources)!=need:
        raise Conflict('The required original observations do not match the evidence archive.')
    fresh=calculate(intent,sources[intent['source_id']][0],
                    sources[intent['return_id']][0] if intent['return_id'] else None)
    if fresh.fingerprint!=saved.get('fingerprint') or fresh.identifier!=saved.get('id') or fresh.result!=saved.get('result'):
        raise Conflict('Recomputed results disagree with the measurement saved in the exchange.')
    regenerated=render_members(fresh.view.layers)
    saved_artifacts={name:value for name,value in members.items() if name.startswith('layers/')}
    if regenerated!=saved_artifacts:
        raise Conflict('The exported raster or numerical layers do not match a new calculation with these originals.')
    return InspectExchange(tuple(sources.values()),fresh,details,digest(raw),len(members))


def restore_exchange(library,raw):
    unpacked=inspect_exchange(raw)
    m=unpacked.measurement
    saved=library.restore([(native,filename) for capture,native,filename in unpacked.originals],m.request,
                        m.result,m.fingerprint,unpacked.naming)
    return saved,unpacked.report()
