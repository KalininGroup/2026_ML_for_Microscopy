"""Static summary. Never embeds a user's image, path or group name."""
def num(value):
    return '—' if value is None else f'{value:.4f}'

def render(config,summary,paired):
    case='Generated illustration' if config["synthetic_fixture"] else 'User-supplied fields'
    method='Physical deficit'
    prep=config.get('preparation')
    provenance=('Historical image IDs only. Sequence and crop relationships are unverified.'
                if prep and prep['group_basis']=='historical_ids' else
                'Related sources grouped by supplied declarations. Independence is unverified.'
                if prep else 'Only the supplied grouping is checked. Source independence is unverified.')
    if prep:
        case='EMSeek WSe₂ v1 · reused assessment fields'
        provenance+=' These simulated fields cannot establish independent transfer.'
    if config['synthetic_fixture']:provenance='One generated source. No population or experimental inference.'
    scope=("Both paths use fixed, simulation-calibrated Continuous decision thresholds."
           if config['algorithm']=='continuous' else "Internal numerical test of the fixed illustrative threshold.")
    limits=config['reader'].get('list_limits',{})
    blocked=[f"{f}% {a}" for f,arms in limits.items() for a,gate in arms.items()
             if not gate['rank1_endpoint_possible']]
    warning=('<p><strong>One-site lists are impossible for '+', '.join(blocked)+'</strong>. '
             'The rank-one statistic cannot exceed 128, and these thresholds require a strict increase. '
             'A longer list can include the first candidate. Review the gate before interpreting a blank list. '
             'See run.json for all thresholds.</p>') if blocked else ''
    drawing=('<figure style="margin:20px 0"><img src="overview.png" style="width:100%;height:auto" '
             'alt="Illustration comparing a sparse packet, completion and generated reference. A circle marks a drawn target and a cross marks a direct candidate."></figure>'
             if config['synthetic_fixture'] else '')
    lines=[]
    for s,title in [('pooled','Pooled views'),('clean','Native intensities'),('read_noise','Added read noise')]:
        body=[]
        for r in summary:
            if r['rule']!='cutoff' or r['stress']!=s:continue
            body.append(f"""<tr><th>{r['fraction']}%</th><td>{r['arm'].title()}</td>
<td>{r['hits']:,}</td><td>{r['false_calls']:,}</td><td>{r['misses']:,}</td>
<td>{num(r['precision'])}</td><td>{num(r['recall'])}</td><td>{num(r['f1'])}</td>
<td>{num(r['mean_error_px'])}</td><td>{r['withheld']}</td>
<td>{r['median_compute_ms']:.1f}</td><td>{r['mean_priced_ms']:.1f}</td></tr>""")
        lines.append(f"""<h2>{title}</h2><div class="scroll"><table><thead><tr>
<th>Mask</th><th>Path</th><th>Hits</th><th>False</th><th>Misses</th><th>Precision</th>
<th>Recall</th><th>F1</th><th>Error, px</th><th>Withheld</th><th>Median ms</th>
<th>Priced ms¹</th></tr></thead><tbody>{''.join(body)}</tbody></table></div>""")
    diffs=[]
    for q in paired:
        if q['stress']!='pooled' or q['rule']!='cutoff':continue
        interval='Unavailable' if q['f1_low'] is None else f"{num(q['f1_low'])} to {num(q['f1_high'])}"
        diffs.append(f"""<tr><th>{q['fraction']}%</th><td>{q['calls']:+}</td><td>{q['hits']:+}</td>
<td>{num(q['f1'])}</td><td>{interval}</td><td>{q['mean_compute_ms']:+.1f}</td>
<td>{q['mean_priced_ms']:+.1f}</td></tr>""")
    p=config['prices_ms']
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src 'self'">
<title>Grouped sparse STEM comparison</title><style>
body{{font:16px/1.5 system-ui;background:#fcfcf8;color:#173842;margin:35px auto;max-width:1200px;padding:0 4%}}
h1{{font:normal 40px/1.1 Georgia,serif}}h2{{font-size:22px;margin:24px 0 8px}}
header{{color:#006258;font-size:14px;font-weight:700;letter-spacing:.06em;border-bottom:2px solid;padding-bottom:12px}}
p{{max-width:92ch}}a{{color:#006258}}.scroll{{overflow:auto}}table{{border-collapse:collapse;font-size:14px;width:100%;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;white-space:nowrap;padding:8px 6px}}th:first-child,td:nth-child(2){{text-align:left}}
thead{{background:#174854;color:white}}tbody tr:nth-child(odd){{background:#e7f0ec}}
</style><header>1.25 · {case} · {method}</header>
<h1>Same measurements, two readouts</h1>
<p><strong>{scope}</strong> {provenance}</p>
{drawing}
{warning}
<p>{config['evaluation_fields']} original fields in {config['groups']} groups. Both readers receive identical sampled values. Pooled views count each reference twice. Each mask is a separate retrospective comparison on a previously acquired full raster.</p>
<p>Inspecting a fixed number of sites asks how well a reader ranks its suggestions. The unthresholded 40 and 150 comparisons in the full table force calls even on an intact field when the reader succeeds.</p>
<p>These are offline diagnostics. A withheld field is unresolved. Misses include every unreported reference on withheld fields. Dashes denote undefined quantities. Hit error averages matched locations only.</p>
{''.join(lines)}
<h2>Direct minus completed · pooled views</h2>
<div class="scroll"><table><thead><tr><th>Mask</th><th>Δ reviews</th><th>Δ hits</th><th>Δ F1</th>
<th>Paired 95% range</th><th>Δ mean ms</th><th>Δ mean priced ms¹</th></tr></thead>
<tbody>{''.join(diffs)}</tbody></table></div>
<p>F1 ranges resample whole groups. They require at least two groups and defined scores in every draw. Small samples and correlated fields limit generalization.</p>
<p>¹ Mean illustrative cost per view adds {p['review']:g} ms per review, {p['false']:g} extra per false inspection, {p['miss']:g} per missed reference and {p['withdraw']:g} per withheld comparison to software time. No automatic recommendation follows. Median compute includes mask generation and packet assembly. Hardware, startup and file handling are outside that clock.</p>
<p><a href="summary.csv">Full table and fixed 40/150-review sensitivities</a> · <a href="paired.csv">Paired differences</a> · <a href="views.csv">Each view</a> · <a href="run.json">Configuration</a> · <a href="costs.json">Batch timing</a></p>
</html>"""
