"""Exercise the official client; optional documented info, never forwarded truth."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from column_transport import Endpoint,make_client,AcquisitionSession

def main():
    p=argparse.ArgumentParser();p.add_argument('--edmore-root',required=True);p.add_argument('--url',required=True)
    p.add_argument('--auth-env');p.add_argument('--auth-header',default='Authorization');p.add_argument('--auth-prefix',default='Bearer ')
    p.add_argument('--output',required=True);p.add_argument('--wrapper-root');p.add_argument('--probe-info',action='store_true');a=p.parse_args()
    start=time.perf_counter();client=make_client(a.edmore_root,Endpoint(a.url,a.auth_env,a.auth_header,a.auth_prefix,wrapper_root=a.wrapper_root))
    session=AcquisitionSession(client,a.output,max_acquisitions=2)
    names=session.call('hidden_parameters');nominal=session.call('nominal')
    metadata=client.info() if a.probe_info else None
    if metadata is not None:assert set(metadata)<=set(('level','seed','budget','acquisitions','camera'))
    for method in ('truth','_maps','private_fields'):
        try:session.call(method)
        except ValueError:pass
        else:raise RuntimeError('Facade accepted a prohibited method')
    session.call('reset');session.call('set_lens',name='c3_lens',excitation=.5)
    shot=session.acquire('grating-train',split='train',setting={'c3_lens':.5})
    session.call('set_specimen',inserted=False)
    holdout=session.acquire('beam-holdout',split='holdout',setting={'c3_lens':.5,'specimen':False})
    try:session.acquire('over-budget')
    except RuntimeError as exc:
        if str(exc)!='Local acquisition budget exhausted':raise
    else:raise RuntimeError('Budget guard did not reject a third acquisition')
    assert session.acquisitions==2
    assert shot['image'].dtype==np.uint32 and shot['image'].shape==(2048,2048)
    result=dict(entry_point='official ColumnClient.acquire via inherited official decoder',
        public_parameter_names_count=sum(map(len,names.values())),nominal_elements=len(nominal),
        elapsed_s=time.perf_counter()-start,acquisitions=session.acquisitions,train=1,holdout=1,
        shape=list(shot['image'].shape),dtype=str(shot['image'].dtype),forbidden_calls_blocked_locally=True,
        budget_guard_passed=True,auth_header_tested=bool(a.auth_env),private_values_read=False,
        mlm3_wrapper_used=bool(a.wrapper_root),documented_info=metadata)
    (Path(a.output)/'smoke_result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    session.call('reset')

if __name__=='__main__':main()
