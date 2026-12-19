"""Run local focus checks and exercise the P5 solver on synthetic data only."""
import argparse
from pathlib import Path
import sys
import tempfile
sys.path.insert(0, str(Path(__file__).resolve().parent / 'tests'))
import fake_specimen
import P5_track_short_v2 as v2

def main():
    for curve,expected in [(lambda x: 50-(x+4)**2, 'argmax'),
                           (lambda x: 50-x, 'edge'), (lambda x: 1, 'flat')]:
        r=v2.peak_search('focus',0,1,lambda k,x:x,lambda k,x:curve(x))
        assert r['status']==expected, r
        print('Focus test passed',expected)
    with tempfile.TemporaryDirectory() as directory:
        client=fake_specimen.make_client('track-short',seed=0)
        log=v2.HC.RunLog('offline',root=directory)
        session=v2.HC.open_practice(client,v2.PID,log,allow_submit=True)
        args=v2.AN.add_common_args(argparse.ArgumentParser()).parse_args(['--layer-order','hi'])
        args.resume_here=False
        hunt=v2.ShortV2(session,v2.HC.Scope(session,log),log,args,v2.PID)
        hunt.run(submit=True)
        print('Synthetic verdict only',hunt.S.get('verdict',hunt.S['result']))
if __name__=='__main__':
    main()
