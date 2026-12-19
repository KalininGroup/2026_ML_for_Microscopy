"""Make the README figure from the reported volume-fold rates, standard library only."""
import csv
from pathlib import Path
here=Path(__file__).resolve().parent
with (here.parent/'studies'/'Robustness 325'/'stop.csv').open()as stream:
    results={(r['cap'],r['arm']):r for r in csv.DictReader(stream)if r['split']=='volume'}
svg=['''<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="355" viewBox="0 0 1000 355" role="img" aria-labelledby="title description">
<title id="title">Reaching the expert setting and stopping there</title>
<desc id="description">At 20 images the visit rates are nearly identical. Agreement stops correctly in 74.72 percent of runs and PPO in 48.49 percent.</desc>
<rect width="1000" height="355" rx="14" fill="#f3f6fa"/>
<g font-family="Segoe UI,Arial,sans-serif" fill="#172740">
<text x="32" y="40" font-weight="600" font-size="24">Who stops at the expert setting?</text>
<text x="32" y="68" fill="#52647a" font-size="16">40 recorded volumes  /  Author folds  /  Each bar spans 0 to 100%</text>
<rect x="630" y="32" width="17" height="17" rx="3" fill="#2157d5"/><text x="655" y="46" font-size="16">Exact stop</text>
<rect x="765" y="32" width="17" height="17" rx="3" fill="#ecb45c"/><text x="790" y="46" font-size="16">Visited, then missed</text>''']
for i,(x,name) in enumerate([(32,'Image cap'),(158,'Controller'),(814,'Visited'),(903,'Exact')]):
    svg.append(f'<text x="{x}" y="108" font-size="15" font-weight="600">{name}</text>')
for i,(cap,key,name) in enumerate([('20','agreement','Agreement'),('20','ppo','PPO'),('25','agreement','Agreement'),('25','ppo','PPO')]):
    r=results[cap,key];y=130+44*i+int(i>=2)*24
    exact,seen=map(float,(r['exact'],r['seen']))
    if i%2==0:svg.append(f'<text x="32" y="{y+17}" font-size="17" font-weight="600">{cap}</text>')
    if i==2:svg.append('<path d="M32 217H967" stroke="#cfd9e7"/>')
    svg.append(f'<text x="158" y="{y+17}" font-size="17">{name}</text>')
    for v,color in [(1,'#e1e7f0'),(seen,'#ecb45c'),(exact,'#2157d5')]:
        svg.append(f'<rect x="275" y="{y}" width="{v*515:.3f}" height="22" fill="{color}"/>')
    svg.append(f'<text x="814" y="{y+17}" font-size="17">{seen:.2%}</text><text x="903" y="{y+17}" font-size="17" font-weight="600">{exact:.2%}</text>')
svg.append('<text x="32" y="338" font-size="15" fill="#52647a">A visit counts once. An exact stop requires the expert focus and both stigmator settings at the end.</text></g></svg>')
(here/'stops.svg').write_bytes('\n'.join(svg).encode())

