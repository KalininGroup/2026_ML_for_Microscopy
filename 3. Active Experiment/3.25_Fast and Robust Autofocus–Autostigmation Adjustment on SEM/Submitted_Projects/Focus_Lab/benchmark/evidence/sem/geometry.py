"""Descriptive sensitivity calculation after the review. No new fields or model calls."""
import csv, json
from pathlib import Path
from statistics import mean
P=Path(__file__).resolve().parent
def calculate():
    with (P/'results/contrasts.csv').open() as fp:
        rows={(r['volume'],r['contrast']):r for r in csv.DictReader(fp)}
    result={}
    for width in (7,9):
        n=width**3
        group=[v for v,k in rows if k=='primary' and int(rows[v,k]['n'])==n]
        assert len(group)==4
        def delta(k):
            d=[rows[v,k] for v in group]
            return mean(100*(int(x['gained'])-int(x['lost']))/int(x['n']) for x in d)
        p=1-(width-2)**3/n
        raw=delta('primary')
        edge=delta('edge')
        inside=delta('interior')
        assert abs(raw-(p*edge+(1-p)*inside))<1e-10
        result[str(width)]=dict(volumes=group,fraction_edge=p,actual_pp=raw,edge_pp=edge,inside_pp=inside,half_edge_pp=(edge+inside)/2)
    raw=result['7']['actual_pp']-result['9']['actual_pp']
    result['difference_in_effects_pp']=raw
    result['half_edge_difference_pp']=result['7']['half_edge_pp']-result['9']['half_edge_pp']
    return result
if __name__=='__main__':
    data=calculate()
    print(data)
    (P/'results/geometry.json').write_text(json.dumps(data,indent=2))
