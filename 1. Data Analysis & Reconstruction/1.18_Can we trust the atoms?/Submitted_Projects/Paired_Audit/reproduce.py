"""Reproduce the 1.18 study. Francisco Angulo de Lafuente, MIT."""
import argparse
import bootstrap_paths
from pathlib import Path
import json

def main():
    parser=argparse.ArgumentParser(description='Can we trust the atoms? • CPU study 1.18')
    sub=parser.add_subparsers(dest='task',required=True)
    for task in ('prepare','check','pairs','pilot','test','experimental','wei','export'):
        p=sub.add_parser(task)
        if task!='export':
            p.add_argument('--data',type=Path,default=Path('data'))
        if task=='prepare':
            p.add_argument('kind',choices=('experimental','ladder','wei'))
            p.add_argument('--source',type=Path,help='Optional local file. Required for Wei.')
        elif task=='export':
            p.add_argument('folder',type=Path)
            p.add_argument('arm',choices=('confidence','stability','confidence_fit','patch','pixelflow'))
            p.add_argument('csv',type=Path)
        elif task!='check':
            p.add_argument('--out',type=Path,default=Path('out'))
    args=parser.parse_args()
    if args.task=='prepare':
        if args.kind=='wei':
            from atoms_challenge.prepare import wei, WEI_AUDITED_SHA256
            if args.source is None:
                parser.error('Download the audited MDF file first and specify --source.')
            wei(args.source,args.data/'wei',WEI_AUDITED_SHA256)
        else:
            from tools.prepare_data import prepare
            prepare(args.kind,args.data,args.source)
    elif args.task=='check':
        from study.pipeline import audit_source, check_data, runtime
        print(json.dumps(dict(source=audit_source(),data=check_data(args.data/'ladder'),env=runtime()),indent=2))
    elif args.task=='pairs':
        from study.paired import compare
        compare(args.data/'experimental',args.out/'pairs')
    elif args.task=='export':
        from study.pipeline import reexport
        reexport(args.folder,args.arm,args.csv)
    else:
        from study.pipeline import run_stage
        run_stage(args.task,args.data,args.out)

if __name__=='__main__':
    main()

