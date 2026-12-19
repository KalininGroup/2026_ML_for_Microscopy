"""Post-lock comparison. Only this separate program reads the metadata."""
from response import data_dir, Path, json, hashfile, write, argparse

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--forecast',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    assert hashfile(a.forecast)=='354ec4d03e4372b599102adf2c2759950d9b309c3ec73dc7b6eb68eb81b9025f'
    d=json.loads(a.forecast.read_text())
    m=json.loads((data_dir()/'experiment/zhang2026/meta.json').read_text())
    label=m['panels']['fig2c_mu']['twist_angle_deg']
    pred=d['prediction']['theta']
    ref=1.05
    report=dict(doi=m['doi'],observable='fig2c_mu',forecast_sha256=hashfile(a.forecast),theta=pred,
                reference=label,abs_error=abs(pred-label),constant=ref,constant_error=abs(ref-label),
                wins_angle=abs(pred-label)<abs(ref-label),wins_blocked=d['blocked']['passes'],
                calibration_half_width=.02,caption_1b=1.08)
    write(a.out,report)
    print(report)
