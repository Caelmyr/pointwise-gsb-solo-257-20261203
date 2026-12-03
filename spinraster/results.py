"""Bind every view to its normal algorithm, source hashes and exact numerical layers."""

from dataclasses import dataclass
from functools import lru_cache

from . import __version__
from .layers import layer_fingerprints
from .native import digest, parse_capture, read_json, stable_json
from .operations import OPERATIONS
from .storage import capture_id
from .values import Conflict, InputError, key, mapping


@dataclass(frozen=True)
class Measurement:
    view: object
    request: dict
    result: dict
    fingerprint: str

    @property
    def identifier(self):
        return 'run-'+self.fingerprint[:28]


def normalize(raw):
    raw=mapping(raw,'Measurement intent')
    operation=key(raw.get('operation'),'Measurement method')
    known=OPERATIONS.get(operation)
    if known is None:
        raise InputError('Choose an available normal measurement from the workbench.')
    source=capture_id(raw.get('source_id'))
    other=raw.get('return_id')
    if known.comparison:
        other=capture_id(other)
        if other==source:
            raise InputError('The independent return must be a different capture.')
    elif other is not None:
        raise InputError('This method uses one native observation.')
    options=mapping(raw.get('options',{}),'Measurement options')
    if len(options)>60 or len(stable_json(options))>10000:
        raise InputError('The measurement settings exceed the normal input length.')
    return {'operation':operation,'source_id':source,'return_id':other,'options':options,'algorithm_release':__version__}


def calculate(request,original,other=None):
    plan=normalize(request)
    if plan['source_id']!=original.id or (None if other is None else other.id)!=plan['return_id']:
        raise Conflict('The original identities do not match this measurement request.')
    action=OPERATIONS[plan['operation']]
    display=action.handler(original,plan['options'],other)
    public=display.public()|{'operation':action.as_dict(),'source_hash':original.sha256,
                 'return_hash':None if other is None else other.sha256,'algorithm_release':__version__,
                 'result_layer_digests':layer_fingerprints(display.layers)}
    stamp=digest(stable_json({'request':plan,'result':public}))
    return Measurement(display,plan,public,stamp)


@lru_cache(maxsize=5)
def _cached(plan_bytes,source,returned):
    intent=read_json(plan_bytes,'Measurement request')
    main=parse_capture(source)
    other=parse_capture(returned) if returned is not None else None
    return calculate(intent,main,other)


def execute(library,request):
    intent=normalize(request)
    a,_=library.source_bytes(intent['source_id'])
    b=None
    if intent['return_id'] is not None:
        b,_=library.source_bytes(intent['return_id'])
    return _cached(stable_json(intent),a,b)


def reproduce(library,stored):
    request=stored['request']
    if request.get('algorithm_release')!=__version__:
        raise Conflict('This finding was saved with a different numerical method release.')
    fresh=execute(library,request)
    result=stored['result']
    if fresh.fingerprint!=stored['fingerprint'] or fresh.identifier!=stored['id'] or digest(stable_json(result))!=digest(stable_json(fresh.result)):
        raise Conflict('Reproduction changed a stored result or layer fingerprint.')
    return fresh
