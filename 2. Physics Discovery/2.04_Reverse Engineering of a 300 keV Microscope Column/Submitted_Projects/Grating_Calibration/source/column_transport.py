"""Audited official ColumnClient facade: documented metadata, no truth/private API.

The inherited official acquire() decodes images. Unauthenticated requests use
the official call() implementation unchanged. Authenticated calls use the same
published JSON envelope and inherited image decoder, adding one supplied header.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.parse
import urllib.request

ALLOWED=frozenset({'info','elements','nominal','state','hidden_parameters','set_lens','set_deflector',
                   'set_specimen','set_ht_offset','reset','acquire'})

def import_official(edmore_root,wrapper_root=None):
    root=Path(edmore_root).resolve()
    module=root/'vendor/talos-twin/tem_twin3/column_oracle/client.py'
    if not module.is_file():raise FileNotFoundError('Official vendored ColumnClient not found under supplied EDMORE root')
    sys.path.insert(0,str(root/'vendor/talos-twin'))
    if wrapper_root:
        wrapper=Path(wrapper_root).resolve()
        if not (wrapper/'mlm3/column_oracle/client.py').is_file():raise FileNotFoundError('Official MLM3 wrapper not found')
        os.environ['EDMORE']=str(root)
        sys.path.insert(0,str(wrapper))
        from mlm3.column_oracle.client import ColumnClient
    else:
        from tem_twin3.column_oracle.client import ColumnClient
    return ColumnClient

@dataclass(frozen=True)
class Endpoint:
    url: str
    auth_env: str|None=None
    auth_header: str='Authorization'
    auth_prefix: str='Bearer '
    timeout_s: float=180.
    wrapper_root: str|None=None

    def validate(self):
        u=urllib.parse.urlsplit(self.url)
        if u.scheme not in ('http','https') or not u.hostname:raise ValueError('Expected an HTTP(S) endpoint URL')
        if u.username or u.password:raise ValueError('Put credentials in the named environment variable, not in URL')
        if '\r' in self.auth_header or '\n' in self.auth_header:raise ValueError('Invalid header name')
        if self.auth_env and not os.environ.get(self.auth_env):raise ValueError('Authentication environment variable is unset')

def make_client(edmore_root,endpoint:Endpoint):
    endpoint.validate();Official=import_official(edmore_root,endpoint.wrapper_root)
    class RestrictedOfficialClient(Official):
        def call(self,method,**args):
            if method not in ALLOWED:raise ValueError('Method not permitted by candidate facade')
            if not endpoint.auth_env:
                result=super().call(method,**args)
                return {k:v for k,v in result.items() if k in {'level','seed','budget','acquisitions','camera'}} if method=='info' else result
            # Do not store credentials in logs or configuration artifacts.
            header=endpoint.auth_prefix+os.environ[endpoint.auth_env]
            req=urllib.request.Request(self.url,data=json.dumps({'method':method,'args':args}).encode(),
                headers={'Content-Type':'application/json',endpoint.auth_header:header})
            with urllib.request.urlopen(req,timeout=self.timeout) as response:out=json.loads(response.read())
            if not out.get('ok'):raise RuntimeError(out.get('error','Oracle call failed'))
            result=out['result']
            return {k:v for k,v in result.items() if k in {'level','seed','budget','acquisitions','camera'}} if method=='info' else result
    client=RestrictedOfficialClient(timeout=endpoint.timeout_s)
    client.url=endpoint.url
    return client

class AcquisitionSession:
    """Counts ALL acquisitions, including holdouts and failed/uncertain attempts.

    On an acquisition exception, no retry is performed. The public state counter
    is queried to distinguish an executed request from a transport failure.
    """
    def __init__(self,client,output_dir,max_acquisitions):
        self.client=client;self.output=Path(output_dir);self.output.mkdir(parents=True,exist_ok=True)
        self.limit=int(max_acquisitions);self.start_count=int(client.state()['acquisitions'])
        self.records=[];self.failures=[]

    def call(self,method,**args):
        if method not in ALLOWED or method=='acquire':raise ValueError('Use acquire() for counted camera requests')
        return self.client.call(method,**args)

    def acquire(self,label,*,exposure_s=.01,binning=2,split='train',setting=None):
        import numpy as np
        before=int(self.client.state()['acquisitions'])
        if before-self.start_count>=self.limit:raise RuntimeError('Local acquisition budget exhausted')
        if any(r['label']==label for r in self.records):raise ValueError('Duplicate acquisition label')
        tick=time.perf_counter()
        try:shot=self.client.acquire(exposure_s=exposure_s,binning=binning)
        except Exception as exc:
            try:after=int(self.client.state()['acquisitions'])
            except Exception:after=None
            self.failures.append(dict(label=label,before=before,after=after,error_type=type(exc).__name__,
                outcome='executed' if after is not None and after>before else 'not_executed' if after==before else 'uncertain'))
            self.save_audit();raise
        after=int(self.client.state()['acquisitions'])
        if after!=before+1:raise RuntimeError('Unexpected public acquisition-counter change')
        index=after-self.start_count;frame=self.output/f'frame_{index:04d}.npz'
        if frame.exists():raise FileExistsError('Refusing to overwrite existing camera data')
        np.savez_compressed(frame,image=shot['image'],pixel_size_m=shot['pixel_size_m'])
        self.records.append(dict(label=label,split=split,setting=setting or {},index=index,
            public_acquisitions_after=after,elapsed_s=time.perf_counter()-tick,frame=frame.name,
            sha256=hashlib.sha256(frame.read_bytes()).hexdigest(),shape=list(shot['image'].shape),
            exposure_s=exposure_s,binning=binning,pixel_size_m=float(shot['pixel_size_m'])))
        self.save_audit();return shot

    @property
    def acquisitions(self):return int(self.client.state()['acquisitions'])-self.start_count

    def save_audit(self):
        result=dict(start_public_count=self.start_count,current_acquisitions=self.acquisitions,
            maximum_acquisitions=self.limit,all_records=self.records,failures=self.failures,
            counts_include_holdout=True,prohibited_methods_forwarded=False)
        (self.output/'acquisitions.json').write_text(json.dumps(result,indent=2)+'\n')
