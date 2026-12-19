from pathlib import Path
import csv,json,math
p=Path(__file__).parent/'results'
with open(p/'submission_scorecard.csv') as f: rows={(r['track'],r['policy']):r for r in csv.DictReader(f)}
r=rows['extended','adaptive_bridge'];s=rows['standard','adaptive_bridge']
assert math.isclose(float(r['all_mae_pp']),1.6973139,abs_tol=1e-6)
assert math.isclose(float(r['cost_saving_vs_all']),.9679487179,abs_tol=1e-8)
assert float(r['total_accepted_count'])==12 and float(r['total_wrong_count'])==0
assert float(s['total_accepted_count'])==11 and float(s['total_wrong_count'])==0
with open(p/'traces.json') as f: traces=[t for t in json.load(f) if t['track']=='extended' and t['policy']=='adaptive_bridge']
assert len(traces)==12
assert sorted(len(t['steps']) for t in traces)==[1]*4+[2]*8
assert all(t['decision']=='accept' and all('high' not in x['view'] for x in t['steps']) for t in traces)
print('PASS: V10 recorded scores, coverage, wrong stops and acquisition counts verified.')
