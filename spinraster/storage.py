"""Preserve exact original and reproducible local findings across container replacement."""

from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import re
import sqlite3

from .native import digest, parse_capture, read_json, stable_json
from .values import Conflict, InputError, MissingRecord, integer, mapping, string


CAPTURE_ID=re.compile(r'scan-[a-f0-9]{28}\Z')
FINDING_ID=re.compile(r'finding-[a-f0-9]{28}\Z')
RESULT_ID=re.compile(r'run-[a-f0-9]{28}\Z')
SCHEMA_VERSION=1


def capture_id(value):
    if not isinstance(value,str) or not CAPTURE_ID.fullmatch(value):
        raise InputError('Choose a valid saved original capture ID.')
    return value


def finding_id(value):
    if not isinstance(value,str) or not FINDING_ID.fullmatch(value):
        raise InputError('Choose a valid saved finding ID.')
    return value


def run_id(value):
    if not isinstance(value,str) or not RESULT_ID.fullmatch(value):
        raise InputError('Choose a valid measurement result ID.')
    return value


def _timestamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


SCHEMA='''
CREATE TABLE IF NOT EXISTS sources (
    id TEXT PRIMARY KEY,
    sha TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    experiment TEXT NOT NULL,
    phantom TEXT NOT NULL,
    orientation TEXT NOT NULL,
    imported_at TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    payload_len INTEGER NOT NULL,
    payload BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS source_recent ON sources(imported_at DESC,id);
CREATE INDEX IF NOT EXISTS source_compatibility ON sources(phantom,experiment,orientation);
CREATE TABLE IF NOT EXISTS measurements (
    id TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL UNIQUE,
    operation TEXT NOT NULL,
    source_id TEXT NOT NULL REFERENCES sources(id),
    return_id TEXT REFERENCES sources(id),
    request BLOB NOT NULL,
    result BLOB NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS measurements_by_source ON measurements(source_id);
CREATE TABLE IF NOT EXISTS findings (
    id TEXT PRIMARY KEY,
    naming_hash TEXT NOT NULL UNIQUE,
    run_id TEXT NOT NULL REFERENCES measurements(id),
    title TEXT NOT NULL,
    note TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS finding_recent ON findings(created_at DESC,id);
'''


@lru_cache(maxsize=8)
def _parsed(raw):
    return parse_capture(raw)


class Library:
    def __init__(self,path):
        self.directory=Path(path).resolve()
        self.directory.mkdir(parents=True,exist_ok=True)
        self.database=self.directory/'workbench.sqlite3'
        with self.connection() as con:
            current=con.execute('pragma user_version').fetchone()[0]
            if current not in (0,SCHEMA_VERSION):
                raise Conflict(f'Library schema version {current} is not supported by this application.')
            con.executescript(SCHEMA)
            con.execute(f'pragma user_version={SCHEMA_VERSION}')

    @contextmanager
    def connection(self,*,write=False):
        con=sqlite3.connect(self.database,timeout=15.,isolation_level=None)
        con.row_factory=sqlite3.Row
        try:
            con.execute('pragma foreign_keys=on')
            con.execute('pragma journal_mode=wal')
            if write:
                con.execute('begin immediate')
            yield con
            if write:
                con.commit()
        except BaseException:
            if write:
                con.rollback()
            raise
        finally:
            con.close()

    def _filename(self,filename):
        raw=Path(filename).name if isinstance(filename,str) else 'observation.zip'
        raw=raw.replace('\\','_').strip() or 'observation.zip'
        return string(raw,'Original filename',140)

    def _same_source(self,con,parsed,raw,filename):
        found=con.execute('select sha,payload_len,original_filename from sources where id=?',(parsed.id,)).fetchone()
        if found:
            if found['sha']!=parsed.sha256 or found['payload_len']!=len(raw):
                raise Conflict('A saved capture identity disagrees with these original bytes.')
            return False,found['original_filename']
        con.execute('insert into sources values (?,?,?,?,?,?,?,?,?,?)',
                    (parsed.id,parsed.sha256,parsed.title,parsed.experiment,parsed.phantom,parsed.native_orientation,
                     _timestamp(),filename,len(raw),raw))
        return True,filename

    def add_source(self,raw,filename):
        parsed=_parsed(bytes(raw))
        shown=self._filename(filename)
        with self.connection(write=True) as con:
            inserted,actual=self._same_source(con,parsed,raw,shown)
        return parsed.public()|{'original_filename':actual,'original_bytes':len(raw),'newly_stored':inserted}

    def source_row(self,identity):
        identity=capture_id(identity)
        with self.connection() as con:
            row=con.execute('select * from sources where id=?',(identity,)).fetchone()
        if row is None:
            raise MissingRecord('That original is absent from this local library.')
        return row

    def source_bytes(self,identity):
        row=self.source_row(identity)
        raw=row['payload']
        if len(raw)!=row['payload_len'] or digest(raw)!=row['sha']:
            raise Conflict('The saved original no longer has its recorded SHA-256.')
        return raw,row['original_filename']

    def capture(self,identity):
        raw,_=self.source_bytes(identity)
        return _parsed(raw)

    def source_detail(self,identity):
        row=self.source_row(identity)
        raw=row['payload']
        if len(raw)!=row['payload_len'] or digest(raw)!=row['sha']:
            raise Conflict('The saved original no longer has its recorded SHA-256.')
        return _parsed(raw).public()|{'original_filename':row['original_filename'],'original_bytes':len(raw),'imported_at':row['imported_at']}

    def sources(self,limit=80,offset=0,*,related_to=None):
        maximum=integer(limit,'Maximum listed originals',1,150)
        start=integer(offset,'Original list cursor',0,10000)
        with self.connection() as con:
            if related_to is None:
                rows=con.execute('select %s from sources order by imported_at desc,id limit ? offset ?'%SOURCE_FIELDS,
                                 (maximum,start)).fetchall()
            else:
                target=self.source_row(related_to)
                rows=con.execute('select %s from sources where phantom=? and experiment=? and id<>? order by imported_at desc,id limit ? offset ?'%SOURCE_FIELDS,
                                 (target['phantom'],target['experiment'],target['id'],maximum,start)).fetchall()
        return [dict(row) for row in rows]

    def _store_run(self,con,request,result,fingerprint):
        identity='run-'+fingerprint[:28]
        old=con.execute('select fingerprint,request,result from measurements where id=?',(identity,)).fetchone()
        if old:
            if old['fingerprint']!=fingerprint or old['request']!=stable_json(request) or old['result']!=stable_json(result):
                raise Conflict('The saved result identity no longer matches the exact measurement input and output.')
            return identity
        con.execute('insert into measurements values (?,?,?,?,?,?,?,?)',
                    (identity,fingerprint,request['operation'],request['source_id'],request.get('return_id'),
                     stable_json(request),stable_json(result),_timestamp()))
        return identity

    def store_run(self,request,result,fingerprint):
        with self.connection(write=True) as con:
            return self._store_run(con,request,result,fingerprint)

    def result(self,identity):
        identity=run_id(identity)
        with self.connection() as con:
            row=con.execute('select * from measurements where id=?',(identity,)).fetchone()
        if row is None:
            raise MissingRecord('That measurement is absent from this local library.')
        return {'id':row['id'],'fingerprint':row['fingerprint'],'created_at':row['created_at'],
                'request':read_json(row['request'],'Saved measurement request',648000),
                'result':read_json(row['result'],'Saved measurement result',4_500_000)}

    def _store_finding(self,con,identity,title,note,*,created_at=None):
        moment=created_at or _timestamp()
        marker={'result_id':identity,'title':title,'note':note}
        fingerprint=digest(stable_json(marker))
        fid='finding-'+fingerprint[:28]
        prior=con.execute('select * from findings where id=?',(fid,)).fetchone()
        if prior:
            if (prior['naming_hash'],prior['run_id'],prior['title'],prior['note'])!=(fingerprint,identity,title,note):
                raise Conflict('A saved finding name disagrees with its local record.')
            return fid
        exists=con.execute('select 1 from measurements where id=?',(identity,)).fetchone()
        if not exists:
            raise MissingRecord('Run the requested measurement before saving it as a finding.')
        con.execute('insert into findings values (?,?,?,?,?,?)',(fid,fingerprint,identity,title,note,moment))
        return fid

    def save_finding(self,identity,title,note=''):
        identity=run_id(identity)
        title=string(title,'Finding title',120)
        note=string(note,'Operators note',1200) if note else ''
        with self.connection(write=True) as con:
            point=self._store_finding(con,identity,title,note)
        return self.finding(point)

    def finding(self,identity):
        identity=finding_id(identity)
        with self.connection() as con:
            row=con.execute('select * from findings where id=?',(identity,)).fetchone()
        if row is None:
            raise MissingRecord('That saved finding is absent from this local library.')
        result=self.result(row['run_id'])
        return {'id':row['id'],'title':row['title'],'note':row['note'],'created_at':row['created_at'],
                'measurement':result}

    def findings(self,limit=50,offset=0):
        maximum=integer(limit,'Maximum listed findings',1,100)
        start=integer(offset,'Finding list cursor',0,10000)
        query=('select f.id, f.title, f.note, f.created_at, m.operation, m.fingerprint, m.source_id, m.return_id, '
               'f.run_id, s.title as capture_title from findings f join measurements m on m.id=f.run_id join sources s on s.id=m.source_id '
               'order by f.created_at desc,f.id limit ? offset ?')
        with self.connection() as con:
            rows=con.execute(query,(maximum,start)).fetchall()
        return [dict(row) for row in rows]

    def verify_inventory(self):
        with self.connection() as con:
            rows=con.execute('select id,sha,payload_len,payload from sources order by id').fetchall()
            unbound=con.execute('pragma foreign_key_check').fetchall()
        problems=[row['id'] for row in rows if len(row['payload'])!=row['payload_len'] or digest(row['payload'])!=row['sha']]
        return {'examined_sources':len(rows),'damaged_original_identities':problems,
                'invalid_database_relationships':len(unbound),'preservation_confirmed':not problems and not unbound}

    def health(self):
        with self.connection() as con:
            status=con.execute('pragma user_version').fetchone()[0]
            total=con.execute('select count(*) from sources').fetchone()[0]
            written=con.execute('select count(*) from findings').fetchone()[0]
        return {'library_schema_version':int(status),'local_source_count':int(total),'saved_finding_count':int(written)}

    def restore(self,sources,request,result,fingerprint,name):
        if not 1<=len(sources)<=2:
            raise InputError('A restored finding uses one or two exact originals.')
        incoming=[(_parsed(bytes(raw)),raw,self._filename(filepath)) for raw,filepath in sources]
        offered={item[0].id for item in incoming}
        expected={v for v in (request['source_id'],request.get('return_id')) if v is not None}
        if offered!=expected:
            raise Conflict('Restored source identities disagree with the measured findings.')
        caption=string(name.get('title'),'Imported finding title',120)
        memo=name.get('note','')
        memo=string(memo,'Imported finding note',1200) if memo else ''
        with self.connection(write=True) as con:
            for record,raw,filename in incoming:
                self._same_source(con,record,raw,filename)
            identity=self._store_run(con,request,result,fingerprint)
            marker=self._store_finding(con,identity,caption,memo)
        return self.finding(marker)


SOURCE_FIELDS='id,sha as sha256,title,phantom,experiment,orientation,imported_at,original_filename,payload_len as original_bytes'
