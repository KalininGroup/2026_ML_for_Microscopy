"""Run a new development experiment without touching the frozen release."""
import argparse,tempfile,shutil
from pathlib import Path
import synthesize,build_full,twin_repair,adaptive
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--generate',action='store_true',help='Use the billable Claude API for new numerical functions')
    p.add_argument('--repair',action='store_true',help='Request bounded parameter updates if twin checks fail')
    p.add_argument('--first-seed',type=int,default=1)
    p.add_argument('--seeds',type=int,default=3)
    args=p.parse_args()
    if not 1<=args.first_seed<=args.first_seed+args.seeds-1<=60:p.error('development seeds only')
    out=Path(tempfile.mkdtemp(prefix='new-',dir='experiments'))
    print(out,flush=True)
    if args.generate:
        synthesize.ROOT=build_full.ROOT=out
        focus=out/'focus'
        focus.mkdir()
        adaptive.experiment(focus)
        if not (focus/'export').exists():raise SystemExit('No focus planner beat the reference. See attempt logs.')
        build_full.build()
        shutil.copy(focus/'export/tem_autofocus.py',out/'merged')
    else:
        shutil.copytree(synthesize.ROOT/'merged',out/'merged')
    tasks=['tem_autofocus','eucentric_height','center_c2_aperture','find_particles','raster_count']
    if args.repair:
        twin_repair.optimize(out/'merged',out/'optimization',args.first_seed,args.seeds,tasks)
    else:
        result=twin_repair.trial(out/'merged',out/'initial.log',args.first_seed,args.seeds,tasks)
        print(result['score'])
if __name__=='__main__':main()
