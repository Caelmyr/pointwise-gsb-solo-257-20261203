"""Serve the offline workbench, original files and quantitative measurement receipts."""

from io import BytesIO
from pathlib import Path
import os

from flask import Flask, Response, jsonify, request, send_file

from . import teaching as phantom_examples

from . import __version__
from .bundle import MAX_TRANSFER, evidence_bundle, inspect_exchange, restore_exchange
from .layers import chart_png, layer_archive, mask_png, numerics_csv, raster_png
from .native import MAX_UPLOAD, read_json, stable_json
from .native_cutout import inspect_window
from .operations import OPERATIONS
from .results import execute, reproduce
from .storage import Library, run_id
from .values import Conflict, InputError, MissingRecord, integer, key, mapping, string


RESOURCE_ROOT=Path(__file__).resolve().parents[1]


def _json(limit=120000):
    if request.mimetype!='application/json':
        raise InputError('Use a JSON object for this workbench command.')
    return mapping(read_json(request.get_data(cache=False),'Workbench request',limit),'Workbench request')


def _upload(field,limit):
    if request.files.get(field) is None:
        raise InputError('Choose a local native ZIP file first.')
    wrapper=request.files[field]
    raw=wrapper.stream.read(limit+1)
    if not 0<len(raw)<=limit:
        raise InputError(f'Choose a nonempty ZIP no larger than {limit//1024**2} MiB.')
    return raw,wrapper.filename


def _download(raw,name,mime,*,inline=False):
    return send_file(BytesIO(raw),mimetype=mime,as_attachment=not inline,download_name=name,max_age=0)


def _queryint(name,default,lo,hi):
    item=request.args.get(name)
    if item is None:
        return default
    try:
        value=int(item,10)
    except ValueError as exc:
        raise InputError(f'{name} requires an integer.') from exc
    return integer(value,name,lo,hi)


def _result_metadata(stored):
    return stored | {'layers_base_url':f'/api/results/{stored["id"]}/layers'}


def create_app(data_root=None):
    app=Flask(__name__,static_folder=str(RESOURCE_ROOT/'static'),static_url_path='/static')
    app.config['MAX_CONTENT_LENGTH']=MAX_TRANSFER+1024**2
    app.config['MAX_FORM_MEMORY_SIZE']=256*1024
    app.config['MAX_FORM_PARTS']=12
    library=Library(data_root or os.environ.get('SPINRASTER_DATA','./.data'))
    app.extensions['spinraster_library']=library

    @app.after_request
    def headers(response):
        response.headers['X-Content-Type-Options']='nosniff'
        response.headers['Referrer-Policy']='no-referrer'
        response.headers['X-Frame-Options']='DENY'
        if request.path.startswith('/api/'):
            response.headers['Cache-Control']='no-store'
        return response

    @app.errorhandler(InputError)
    def bad_input(error):
        return jsonify(error=str(error),kind='input'),400

    @app.errorhandler(MissingRecord)
    def missing(error):
        return jsonify(error=str(error),kind='missing'),404

    @app.errorhandler(Conflict)
    def conflict(error):
        return jsonify(error=str(error),kind='conflict'),409

    @app.errorhandler(413)
    def too_large(error):
        return jsonify(error='The original or exchange exceeds the local upload size.',kind='input'),413

    @app.get('/')
    def page():
        return app.send_static_file('index.html')

    @app.get('/health')
    def health():
        return jsonify(ready=True,method_release=__version__,**library.health())

    @app.get('/api/methods')
    def methods():
        return jsonify(methods=[one.as_dict() for one in OPERATIONS.values()],release=__version__)

    @app.get('/api/teaching')
    def teaching():
        return jsonify(observations=phantom_examples.public())

    @app.post('/api/teaching/<scene>')
    def teaching_import(scene):
        scene=key(scene,'Synthetic source')
        raw=phantom_examples.capture_bytes(scene)
        added=library.add_source(raw,scene+'.zip')
        return jsonify(source=added),201 if added['newly_stored'] else 200

    @app.get('/api/captures')
    def originals():
        maximum=_queryint('limit',80,1,150)
        offset=_queryint('offset',0,0,10000)
        return jsonify(sources=library.sources(maximum,offset,related_to=request.args.get('with_phantom_of')))

    @app.post('/api/captures')
    def import_original():
        raw,filename=_upload('file',MAX_UPLOAD)
        found=library.add_source(raw,filename)
        return jsonify(source=found),201 if found['newly_stored'] else 200

    @app.get('/api/captures/<identity>')
    def original_detail(identity):
        return jsonify(source=library.source_detail(identity))

    @app.get('/api/captures/<identity>/original')
    def original_data(identity):
        raw,filename=library.source_bytes(identity)
        return _download(raw,filename,'application/zip')

    def _window_read(identity):
        capture=library.capture(identity)
        rows,cols=capture.shape
        settings={
            'echo':_queryint('echo',0,0,capture.echoes-1),
            'coil':_queryint('coil',0,0,capture.coils-1),
            'center_row':_queryint('row',rows//2,0,rows-1),
            'center_channel':_queryint('channel',cols//2,0,cols-1),
            'half_rows':_queryint('half_rows',8,0,80),
            'half_channels':_queryint('half_channels',8,0,80),
        }
        return inspect_window(capture,settings)

    @app.get('/api/captures/<identity>/native-window')
    def original_window(identity):
        _,report=_window_read(identity)
        return jsonify(cutout=report)

    @app.get('/api/captures/<identity>/native-window.zip')
    def download_original_window(identity):
        crop,_=_window_read(identity)
        return _download(crop.archive_bytes(),identity+'-original-window.zip','application/zip')

    @app.get('/api/captures/<identity>/native-point')
    def point(identity):
        capture=library.capture(identity)
        row=_queryint('row',0,0,capture.shape[0]-1)
        col=_queryint('channel',0,0,capture.shape[1]-1)
        echo=_queryint('echo',0,0,capture.echoes-1)
        coil=_queryint('coil',0,0,capture.coils-1)
        return jsonify(point=capture.point(echo,coil,row,col))

    @app.post('/api/measure')
    def measure():
        payload=_json()
        measured=execute(library,payload)
        identity=library.store_run(measured.request,measured.result,measured.fingerprint)
        metadata=_result_metadata(library.result(identity))
        return jsonify(measurement=metadata),201

    @app.get('/api/results/<identity>')
    def result(identity):
        return jsonify(measurement=_result_metadata(library.result(identity)))

    def _layer(identity,layer):
        stored=library.result(identity)
        actual=reproduce(library,stored)
        return actual.view.layer(key(layer,'Numerical result layer'))

    @app.get('/api/results/<identity>/layers/<layer>/preview.png')
    def render(identity,layer):
        item=_layer(identity,layer)
        return _download(raster_png(item),item.id+'.png','image/png',inline=True)

    @app.get('/api/results/<identity>/layers/<layer>/support.png')
    def render_support(identity,layer):
        item=_layer(identity,layer)
        return _download(mask_png(item),item.id+'-support.png','image/png',inline=True)

    @app.get('/api/results/<identity>/layers/<layer>/chart.png')
    def annotated_render(identity,layer):
        settings={'width':_queryint('width',1024,640,1800),'height':_queryint('height',640,400,1200)}
        item=_layer(identity,layer)
        return _download(chart_png(item,settings),item.id+'-chart.png','image/png')

    @app.get('/api/results/<identity>/layers/<layer>/numeric.zip')
    def layer_numeric(identity,layer):
        item=_layer(identity,layer)
        return _download(layer_archive(item),item.id+'-numeric.zip','application/zip')

    @app.get('/api/results/<identity>/layers/<layer>/numeric.csv')
    def layer_csv(identity,layer):
        item=_layer(identity,layer)
        rectangle=request.args.get('window')
        numbers=None
        if rectangle is not None:
            try:
                numbers=[int(v) for v in rectangle.split(',')]
            except ValueError as exc:
                raise InputError('CSV window values must be comma-separated integer indices.') from exc
        return _download(numerics_csv(item,numbers),item.id+'.csv','text/csv')

    @app.get('/api/results/<identity>/layers/<layer>/point')
    def layer_point(identity,layer):
        item=_layer(identity,layer)
        row=_queryint('row',0,0,item.value.shape[0]-1)
        col=_queryint('column',0,0,item.value.shape[1]-1)
        return jsonify(point=item.point(row,col))

    @app.get('/api/results/<identity>/report.json')
    def report(identity):
        report=library.result(identity)
        return _download(stable_json(report),report['id']+'-report.json','application/json')

    @app.get('/api/findings')
    def findings():
        limit=_queryint('limit',50,1,100)
        offset=_queryint('offset',0,0,10000)
        return jsonify(findings=library.findings(limit,offset))

    @app.post('/api/findings')
    def save():
        details=_json()
        saved=library.save_finding(details.get('result_id'),details.get('title'),details.get('note',''))
        saved['measurement']=_result_metadata(saved['measurement'])
        return jsonify(finding=saved),201

    @app.get('/api/findings/<identity>')
    def finding(identity):
        item=library.finding(identity)
        item['measurement']=_result_metadata(item['measurement'])
        return jsonify(finding=item)

    @app.post('/api/findings/<identity>/reproduce')
    def rerun(identity):
        item=library.finding(identity)
        measured=reproduce(library,item['measurement'])
        item['measurement']=_result_metadata(item['measurement'])
        return jsonify(finding=item,verified=True,fingerprint=measured.fingerprint)

    @app.get('/api/findings/<identity>/evidence.zip')
    def evidence(identity):
        item=library.finding(identity)
        return _download(evidence_bundle(library,item),item['id']+'-evidence.zip','application/zip')

    @app.post('/api/exchange/check')
    def exchange_check():
        raw,_=_upload('file',MAX_TRANSFER)
        checked=inspect_exchange(raw)
        return jsonify(exchange=checked.report())

    @app.post('/api/exchange/restore')
    def exchange_restore():
        raw,_=_upload('file',MAX_TRANSFER)
        saved,verified=restore_exchange(library,raw)
        saved['measurement']=_result_metadata(saved['measurement'])
        return jsonify(finding=saved,exchange=verified),201

    @app.get('/api/library/integrity')
    def inventory():
        return jsonify(verification=library.verify_inventory())

    return app


def main():
    app=create_app()
    host=os.environ.get('SPINRASTER_HOST','0.0.0.0')
    port=int(os.environ.get('SPINRASTER_PORT','8080'))
    app.run(host=host,port=port,threaded=True)


if __name__=='__main__':
    main()
