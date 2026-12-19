"""Recompute supplementary comparisons from compact, unmodified prediction tables."""
from pathlib import Path
import json,shutil,gzip,tempfile,sys,subprocess
ROOT=Path(__file__).resolve().parents[1]
def run(*a):
    subprocess.run([sys.executable,*map(str,a)],check=True,cwd=ROOT)
def main():
    run('verify.py')
    run('audit/margin_coverage.py','margins','audit/margin_coverage.json','--verify')
    if (ROOT/'results/bias/generalization.json').exists():
        run('holdout/bias_stats.py','results/bias','--table','real_predictions.csv','--choi','results/choi/locked.json','--verify')
    if (ROOT/'results/rescue/summary.json').is_file():
        run('risk/rescue_stats.py','results/rescue','--verify')
    if (ROOT/'results/panel_scores/summary.json').is_file():
        run('robust/panel_stats.py','results/panel_scores','results/bias','--verify')
    if (ROOT/'results/local/summary.json').is_file():
        run('pathways/basin_report.py','results/local')
    run('replicate/register.py')
    if (ROOT/'results/warnings/summary.json').is_file():run('study/margin_stats.py','results/warnings','--verify')
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        f=ROOT/'results/families'
        for i in [0,3]:
            filename='angles_fov%d.csv'%i
            with gzip.open(f/(filename+'.gz'),'rb') as src,(tmp/filename).open('wb') as dst:
                shutil.copyfileobj(src,dst)
        run('families/statistics_family.py',tmp)
        for fname in ('primary.json','analysis_fov0.json','analysis_fov3.json'):
            if json.loads((tmp/fname).read_text())!=json.loads((f/fname).read_text()):
                raise ValueError('Mismatch in '+fname)
        run('replicate/window_map.py','results/pairs/windows.json',tmp/'windows.svg')
        if (tmp/'windows.svg').read_bytes()!=(ROOT/'visuals/windows.svg').read_bytes():
            raise ValueError('Crop figure mismatch')
    if (ROOT/'results/third/summary.json').exists():
        run('risk/unseen_stats.py','results/rescue','results/rescue/locked.json','--old')
        run('risk/unseen_stats.py','results/third','results/rescue/locked.json','--verify')
    if (ROOT/'results/selector/summary.json').is_file():
        run('risk/routing_stats.py','results/selector','results/third','--verify')
    if (ROOT/'results/paired_fine/summary.json').is_file():
        run('pathways/paired_stats.py','results/paired_fine','--verify')
    if (ROOT/'results/path_effect/summary.json').is_file():
        run('risk/path_effect_stats.py','results/path_effect','--verify')
    if (ROOT/'safeguard/results.json').is_file():
        run('safeguard/safeguard.py','--paths','results/path_effect','--third','results/third','--out','safeguard/results.json','--verify')
        run('replicate/rate_certificate.py','results/path_effect','results/third','safeguard/results.json','safeguard/rate_certificate.json','--verify')
    if (ROOT/'results/specialists/summary.json').is_file():
        run('risk/choose_stats.py','results/specialists','--verify')
    if (ROOT/'results/binary/summary.json').is_file():
        run('risk/binary_stats.py','results/binary','--verify')
    if (ROOT/'duo/results.json').is_file():
        run('duo/duo.py','--paths','results/path_effect','--safeguard','safeguard/results.json','--out','duo/results.json','--verify')
        with tempfile.TemporaryDirectory() as tmp:
            filename=Path(tmp)/'duo.json'
            run('duo/posthoc.py','--paths','results/path_effect','--out',filename)
            assert json.loads(filename.read_text())==json.loads((ROOT/'duo/posthoc.json').read_text())
    if (ROOT/'results/noise/summary.json').is_file():
        run('risk/noise_cut.py','results/binary','results/noise/locked.json','--verify')
        run('risk/noise_stats.py','results/noise','--verify')
    run('limit/policy.py','results/binary','limit','--dev','results/noise/summary.json','--verify')
    run('risk/limit_stats.py','results/limit','limit','results/noise/locked.json','--verify')
    run('replicate/audit_limit.py')
    with tempfile.TemporaryDirectory() as tmp:
        fn=Path(tmp)/'cost.json'
        run('limit/addendum.py','results/binary','results/noise/summary.json',fn)
        assert json.loads(fn.read_text())==json.loads((ROOT/'limit/addendum.json').read_text())
    if (ROOT/'results/noise_repeat/summary.json').is_file():
        run('risk/noise_stats.py','results/noise_repeat','--verify')
    if (ROOT/'results/binary/hardware.json').is_file():
        run('replicate/recheck_choice.py','results/binary','results/binary/repeated.npz','results/binary/hardware.json','--verify')
    if (ROOT/'results/mixpath/summary.json').is_file():
        run('risk/path_stats.py','results/mixpath','--verify')
    if (ROOT/'results/triad/summary.json').is_file():
        run('risk/triad_stats.py','results/triad','--verify')
    if (ROOT/'results/screening/summary.json').is_file():
        run('portability/screen_stats.py','results/screening','--verify')
    if (ROOT/'results/portability/review.json').is_file():
        run('portability/review.py','results/portability','--verify')
    run('study/trust.py','results/warnings','results/tiles','--verify')
    run('study/tile_score.py','results/tiles','--verify')
    run('study/recount.py','results/pairs','--verify')
    if (ROOT/'results/repeat/test/summary.json').exists():
        run('risk/repeat_cut.py','results/risk','results/repeat/locked.json')
        run('risk/repeat_stats.py','results/repeat/test','--verify')
    run('specificity/stats_origin.py','results/specificity/test','--verify')
    run('specificity/stats_mixed.py','results/simultaneous/test','--verify')
    run('specificity/support_check.py','--single','results/specificity/test','--mixed','results/simultaneous/test','--output','results/common_sets.json','--verify')
    if (ROOT/'results/domains/summary.json').is_file():
        run('risk/domain_stats.py','results/domains','results/risk/locked.json','--verify')
    run('evidence/allocation.py','results/allocation','--verify')
    run('risk/calibrate.py','--stats','results/simultaneous','--out','results/risk/locked.json')
    if (ROOT/'results/risk/test/summary.json').exists():
        run('risk/stats.py','results/risk/test','results/risk/locked.json','--verify')
        run('risk/support.py','results/risk','--verify')
    if (ROOT/'results/stripes/summary.json').exists():
        run('evidence/stripe_stats.py','results/stripes','--verify')
    if (ROOT/'results/device_transfer/summary.json').exists():
        run('holdout/dilation_stats.py','results/device_transfer','--verify')
    if (ROOT/'results/direction/summary.json').exists():
        run('pathways/summarize.py','results/direction','--verify')
    if (ROOT/'results/reflection/summary.json').exists():
        run('reflection/contrast_reflection.py','results/reflection','--verify')
    if (ROOT/'results/thermodynamics/comparison.json').exists():
        import hashlib
        path=ROOT/'results/thermodynamics'
        digest=hashlib.sha256((path/'forecast.json').read_bytes()).hexdigest()
        if digest!=(path/'forecast.sha256').read_text().split()[0] or digest!=json.loads((path/'comparison.json').read_text())['forecast']:
            raise ValueError('Forecast digest mismatch')
    print('All supplementary score replays agree.')
if __name__=='__main__':main()
