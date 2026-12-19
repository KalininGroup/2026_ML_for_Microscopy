"""Fast synthetic tests for scripts/build_column_2_4_dashboard.py (no oracle, no real seeds, no files outside tmp)."""
from __future__ import annotations

import copy
import html
import importlib.util
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('build_column_2_4_dashboard',
                                               ROOT / 'scripts' / 'build_column_2_4_dashboard.py')
dash = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dash)

L1_ELEMENTS = ('diffraction_lens', 'intermediate_lens', 'projector_lens_1', 'projector_lens_2',
               'image_deflector_upper', 'image_deflector_lower')
# Assemble synthetic redaction inputs so the source itself passes the export audit.
BOB_HOME = '/home/' + 'bob'
PRIVATE_STRINGS = ('/home/' + 'alice/secret_runs/results.json', '/mnt/' + 'Public/private_share/x.json')
XSS = '<script>alert("x")</script><img src=x onerror=alert(1)>'


def _per_parameter(errors: dict[str, float], sigma: float = 0.3, extra: dict | None = None) -> dict:
    per = {}
    for el in L1_ELEMENTS:
        per[f'{el}.z_mm'] = dict(abs_error=errors.get(el, 0.1), sigma_raw=sigma, scale=2.0, covered_2sigma=True)
        per[f'{el}.gain' if 'lens' in el else f'{el}.rotation_deg'] = dict(abs_error=0.001, sigma_raw=0.002)
    for key, val in (extra or {}).items():
        per[key].update(val)
    return per


def _run(seed: int, arm: str, errors: dict, *, chi2=0.8, extra=None, acq=112, status='completed', error=None):
    labels = {f'{el}.z_mm': ('coarse' if el.startswith('image') else 'well') for el in L1_ELEMENTS}
    return dict(
        pair_id=f'pair_{seed - 10:02d}', seed=seed, arm=arm, slot_label=None, status=status, error=error,
        acquisitions=acq, gate_g1_verified=True, oracle_cold_cache_verified=True, policy_sha256='ab' * 32,
        score=dict(total=0.8, accuracy=0.82, interval=0.78),
        metrics=dict(axial_z_mae_mm=0.5, coverage_2sigma=0.9, per_parameter=_per_parameter(errors, extra=extra)),
        policy_report=dict(arm=arm, n_valid=270, n_possible=280, n_clipped_frames=0, n_low_count_frames=1,
                           chi2_per_valid=chi2, ref_identifiability=labels))


@pytest.fixture()
def results() -> dict:
    runs = []
    for seed in (10, 11):
        runs.append(_run(seed, 'nominal_design', {}, chi2=None, acq=0))
        if seed == 10:   # Seed-10-style caustic outlier: |err| = 1.5 > 2 * 0.3 and chi2_block/dof = 4.0 > 3
            runs.append(_run(seed, 'gauss_newton_fixed_sweep', {'diffraction_lens': 1.5, 'intermediate_lens': 0.2},
                             extra={'diffraction_lens.z_mm': dict(chi2_block=40.0, dof=10)}))
        else:
            runs.append(_run(seed, 'gauss_newton_fixed_sweep', {'diffraction_lens': 0.2, 'intermediate_lens': 0.25}))
        runs.append(_run(seed, 'gauss_newton_active_d_optimal', {'diffraction_lens': 0.3}))
    return dict(
        schema=1, commit='0123456789abcdef0123456789abcdef01234567', level='L1', split='design_dev',
        backend='pinned_oracle', manifest_sha256='cd' * 32, policy_sha256='ab' * 32, exposure_s=0.01,
        disclosure=dash.DEFAULT_DISCLOSURE, must_report=list(dash.REQUIRED_MUST_REPORT),
        shm_shared_host_active=False, shm_clean_after=True, shm_leaked_after=[],
        invariance_control=dict(control_name='same_method_arm_order_invariance', blocks=True, n_pairs=2,
                                passed=True, false_alarm_observed=0.0, max_paired_axial_mae_diff_mm=0.0),
        p2_identity_scan=dict(passed=True, n_rows=40, tol=1e-9),
        arm_aggregates={'nominal_design': dict(n_runs=2, n_completed=2, n_converged=0, mean_total=0.43,
                                               mean_axial_z_mae_mm=1.4, mean_coverage_2sigma=0.97,
                                               worst_column_coverage_2sigma=0.94, mean_chi2_per_valid=None),
                        'gauss_newton_fixed_sweep': dict(n_runs=2, n_completed=2, n_converged=2, mean_total=0.85,
                                                         mean_accuracy=0.86, mean_interval=0.83,
                                                         mean_axial_z_mae_mm=0.75, mean_coverage_2sigma=0.72,
                                                         worst_column_coverage_2sigma=0.5,
                                                         mean_chi2_per_valid=0.55)},
        paired_vs_fixed_sweep={'gauss_newton_active_d_optimal': dict(
            n_pairs=2, mean_axial_mae_reduction_mm=-0.1, rel_axial_mae_reduction_pct=-12.0,
            axial_mae_reduction_ci95_mm=[-0.3, 0.1], axial_wins=1, axial_ties=0, axial_losses=1,
            mean_total_gain=-0.02, total_gain_ci95=[-0.05, 0.01], mean_coverage_gain=0.0)},
        runs=runs)


@pytest.fixture()
def sub_l1() -> dict:
    est = {el: {'z_mm': [100.0 + i, 0.4]} for i, el in enumerate(L1_ELEMENTS)}
    ident = {f'{el}.z_mm': 'well' for el in L1_ELEMENTS}
    return dict(team='synthetic-team', level='L1', seed=10, acquisitions=112, estimates=est, identifiability=ident)


@pytest.fixture()
def sub_l3() -> dict:
    est = {'c1_lens': {'z_mm': [537.8, 2.0]}, 'c2_lens': {'z_mm': [634.5, 1.8]},
           'c2_aperture': {'z_mm': [656.9, 1.5]}, 'objective_lens': {'z_mm': [900.0, 0.1]}}
    ident = {'c2_lens.gain': 'coarse', 'c1_lens.hysteresis': 'well', 'c2_lens.hysteresis': 'well',
             'c2_lens.z_mm': 'not', 'c2_aperture.z_mm': 'not', 'objective_lens.z_mm': 'well'}
    return dict(team='synthetic-team', level='L3', seed=210, acquisitions=640, estimates=est, identifiability=ident)


def _render(results, subs=(), **kw) -> str:
    return dash.render_dashboard(results, list(subs), **kw)


def test_builds_valid_html_with_all_five_panels(results, sub_l1, sub_l3):
    page = _render(results, [sub_l1, sub_l3])
    assert page.startswith('<!DOCTYPE html>') and page.rstrip().endswith('</html>')
    for pid in ('p1', 'p2', 'p3', 'p4', 'p5'):
        assert f'<section id="{pid}" class="panel">' in page
    assert page.count('<section') == page.count('</section>') == 5
    assert page.count('<svg') == page.count('</svg>') and page.count('<svg') >= 6
    # Arms in canonical order, with the paired comparison and budget cap.
    assert page.index('Nominal design prior') < page.index('Fixed-order sweep') < page.index('Closed-loop active D-optimal')
    assert '3,000' in page and 'Wins / ties / losses' in page
    # Self-contained: no external URL in src/href/import, no external fonts.
    assert not re.search(r'''(?:src|href)\s*=\s*["']?(?:https?:|//)''', page, re.I)
    assert '@import' not in page and '@font-face' not in page
    # Readable without JS: the seed filter starts hidden and every per-seed figure is in the markup.
    assert 'id="seed-filter" hidden' in page
    assert page.count('<figure data-seed="10">') == 1 and page.count('<figure data-seed="11">') == 1


def test_fractional_budget_and_svg_namespace(results):
    results['binning'] = 8
    page = _render(results)
    assert '39.60 / 3,000 (1.32%)' in page and '112 bin-8 frames' in page
    assert dash.meter_svg(112 / math.sqrt(8), 3000) in page
    assert page.count('xmlns="http://www.w3.org/2000/svg"') == page.count('<svg')
    assert not dash.html_findings(page)


def test_legacy_binning_requires_verified_policy(results):
    for run in results['runs']:
        run['policy_sha256'] = dash.BIN8_POLICY_SHA256
    assert '39.60 / 3,000 (1.32%)' in _render(results)
    results['runs'][1]['policy_sha256'] = 'ab' * 32
    assert '112 raw frames' in _render(results)


def test_budget_converts_each_policy_report_before_averaging(results):
    del results['exposure_s']
    results['runs'][1]['policy_report'].update(binning=4, exposure_s=10)
    results['runs'][4]['policy_report'].update(binning=1, exposure_s=15)
    page = _render(results)
    assert '224.00 / 3,000 (7.47%)' in page
    assert 'bin-4 frames' not in page


def test_charged_budget_precedes_frame_conversion(results):
    results['binning'] = 8
    results['runs'][1]['acquisitions_charged'] = 0
    results['runs'][4]['acquisitions_charged'] = 120
    assert '60.00 / 3,000 (2.00%)' in _render(results)
    results['arm_aggregates']['gauss_newton_fixed_sweep']['mean_acquisitions_charged'] = 90
    assert '90.00 / 3,000 (3.00%)' in _render(results)


@pytest.mark.parametrize('settings', [{}, {'binning': 0, 'exposure_s': 1}, {'binning': 8, 'exposure_s': math.inf}])
def test_raw_frames_without_valid_cost_metadata(results, settings):
    del results['exposure_s']
    results.update(settings)
    page = _render(results)
    assert '<td class="acq">112 raw frames</td>' in page
    assert '<svg class="meter"' not in page


def test_disclosures_use_reader_facing_language(results):
    page = _render(results)
    assert html.escape(dash.DEFAULT_DISCLOSURE, quote=True) in page
    for line in dash.REPORT_TEXT.values():
        assert html.escape(line, quote=True) in page
    # Missing in results.json -> still shown, from the protocol, and marked as such.
    bare = copy.deepcopy(results)
    bare.pop('must_report')
    bare.pop('disclosure')
    page2 = _render(bare)
    for line in dash.REPORT_TEXT.values():
        assert html.escape(line, quote=True) in page2
    assert 'absent from results.json' in page2
    assert 'P-4' not in page and 'P-7' not in page
    extra = dict(results, must_report=['[P-4] Additional caveat (B-8) about gauss_newton_fixed_sweep'])
    assert 'Additional caveat' in _render(extra) and 'B-8' not in _render(extra)
    assert html.escape(dash.DEFAULT_DISCLOSURE, quote=True) in page2
    assert 'Development split' in page and '0123456789ab' in page and '0123456789abcdef0123' not in page


def test_flags_seed10_style_caustic_outlier(results):
    outliers = dash.find_outliers(results, 'gauss_newton_fixed_sweep')
    hit = [o for o in outliers if o['seed'] == 10 and o['element'] == 'diffraction_lens']
    assert len(hit) == 1
    assert any('2σ' in r for r in hit[0]['reasons']) and any('χ²_block/dof' in r for r in hit[0]['reasons'])
    assert math.isclose(hit[0]['chi2_dof'], 4.0)
    # Nothing else in that arm is flagged (0.2 and 0.25 < 2 * 0.3; chi2/valid 0.8 < 3).
    assert len(outliers) == 1
    # A run whose overall chi2/valid exceeds 3 is flagged as a whole-run misfit.
    hot = copy.deepcopy(results)
    hot['runs'][4]['policy_report']['chi2_per_valid'] = 3.5
    assert any(o['element'] == '(whole run)' and o['seed'] == 11
               for o in dash.find_outliers(hot, 'gauss_newton_fixed_sweep'))
    page = _render(results)
    assert 'High-leverage caustic / calibration outliers (1)' in page
    assert 'id="outliers"' in page and 'class="pt bad"' in page


def test_dominant_mode_is_collective_for_common_axial_shift():
    elements = ['a', 'b', 'c']
    recs = [dict(cells={e: dict(err=s * w, signed=True) for e, w in zip(elements, (1.0, 1.1, 0.9))})
            for s in (0.5, -1.0, 2.0)]
    mode = dash.dominant_mode(elements, recs)
    assert mode['collective'] and mode['explained'] > 0.999 and mode['signed']
    assert all(v > 0 for v in mode['loadings'])


def test_missing_optional_fields_and_nan_metrics_do_not_crash(results):
    r = copy.deepcopy(results)
    r['paired_vs_fixed_sweep'] = None
    r['p2_identity_scan'] = None
    r['invariance_control'] = None
    r['gate_m1_timing_projection'] = None
    r['arm_aggregates']['gauss_newton_fixed_sweep']['mean_total'] = float('nan')
    r['arm_aggregates']['gauss_newton_fixed_sweep']['mean_chi2_per_valid'] = None
    r['runs'][1]['metrics']['per_parameter']['projector_lens_1.z_mm']['abs_error'] = float('nan')
    r['runs'][1]['metrics']['per_parameter']['projector_lens_2.z_mm']['sigma_raw'] = None
    r['runs'][2].pop('metrics')
    r['runs'][2].pop('policy_report')
    r['runs'][3]['score'] = None
    for k in ('commit', 'policy_sha256', 'manifest_sha256', 'shm_clean_after', 'shm_leaked_after'):
        r.pop(k)
    page = _render(r)
    assert 'NaN' not in page and 'nan<' not in page.lower() and 'inf<' not in page
    assert 'Paired comparison not available' in page
    assert 'data-check="Arm-order invariance control" data-state="unknown"' in page
    assert 'data-check="Feature-leakage scan" data-state="na"' in page
    hyb = copy.deepcopy(r)                                         # with a learned arm, a missing P-2 scan warns
    hyb['runs'].append(_run(10, 'hybrid_gn_ml_residual', {}))
    assert 'data-check="Feature-leakage scan" data-state="warn"' in _render(hyb)
    # A results file with no runs and no aggregates still renders all five panels.
    empty = _render(dict(level='L1', split='design_dev'))
    assert empty.count('class="panel"') == 5


def test_escapes_xss_and_scrubs_host_paths(results, sub_l3, tmp_path):
    r = copy.deepcopy(results)
    r['runs'][1]['status'] = 'failed'
    r['runs'][1]['error'] = f'Traceback in {PRIVATE_STRINGS[0]} {XSS}'
    r['disclosure'] = dash.DEFAULT_DISCLOSURE + ' see ' + PRIVATE_STRINGS[1]
    r['split'] = 'design_dev' + XSS
    r['must_report'] = list(dash.REQUIRED_MUST_REPORT) + [f'[X-1] log at {PRIVATE_STRINGS[0]}']
    sub = copy.deepcopy(sub_l3)
    sub['seed'] = XSS
    page = _render(r, [sub], title=f'Dashboard {XSS} {PRIVATE_STRINGS[1]}')
    assert '<script>alert' not in page and '<img src=x' not in page and 'onerror=alert(1)>' not in page
    assert '&lt;script&gt;' in page
    for s in PRIVATE_STRINGS + ('/home/', '/mnt/', 'alice', 'private_share', 'Public'):
        assert s not in page, s
    assert dash.PATH_PLACEHOLDER in page
    assert dash.html_findings(page) == []
    # Only the page's own trailing script tag exists.
    assert page.count('<script>') == 1
    # The CLI writes the same clean page.
    rp, sp, out = tmp_path / 'results.json', tmp_path / 'sub.json', tmp_path / 'dash.html'
    rp.write_text(json.dumps(r), encoding='utf-8')
    sp.write_text(json.dumps(sub), encoding='utf-8')
    assert dash.main(['--results', str(rp), '--submission', str(sp), '--out', str(out), '--title', 'T']) == 0
    text = out.read_text(encoding='utf-8')
    assert not any(s in text for s in PRIVATE_STRINGS) and str(tmp_path) not in text


def test_scrub_text_rules():
    assert dash.scrub_text(BOB_HOME + '/x.json') == dash.PATH_PLACEHOLDER
    assert dash.scrub_text('C:\\Users\\bob\\x') == dash.PATH_PLACEHOLDER
    assert dash.scrub_text('see /dev/shm hygiene') == 'see /dev/shm hygiene'          # bare concept kept
    assert dash.PATH_PLACEHOLDER in dash.scrub_text('leak /dev/shm/numba_abc')
    assert dash.scrub_text('https://example.org/docs/page') == 'https://example.org/docs/page'
    prefix = 'sk-' + 'ant-'
    assert prefix not in dash.scrub_text('key ' + prefix + 'abcdef0123456789')
    assert '@' not in dash.scrub_text('mail person@' + 'university.example.jp')


def test_identifiability_matrix_is_level_scoped(results, sub_l1, sub_l3):
    page = _render(results, [sub_l1, sub_l3])
    assert '<b class="refcounts">18 well / 0 coarse / 0 not</b>' in page
    assert '<b class="refcounts">37 well / 10 coarse / 5 not</b>' in page
    assert '31 well / 2 coarse' not in page                        # no L2 source -> no L2 block
    assert page.index('data-level="L1"') < page.index('data-level="L3"')
    # Self-reported L3 submission labels: no lift claim, no arrows, explicit "not claimed" note.
    assert 'id="l3-lift"' not in page and 'id="l3-no-claim"' in page
    l3 = page[page.index('<div class="level-block" data-level="L3">'):]
    l3 = l3[:l3.index('</div>') + 6]
    assert '↑' not in l3 and 'beam_current_A / hysteresis lever' in l3
    l1 = page[page.index('<div class="level-block" data-level="L1">'):page.index('<div class="level-block" data-level="L3">')]
    assert 'c2_lens' not in l1 and 'beam_current_A' not in l1
    post = dash.posterior_labels(results, 'gauss_newton_fixed_sweep')
    assert post['image_deflector_upper.z_mm']['label'] == 'coarse' and post['diffraction_lens.z_mm']['frac'] == 1.0
    assert dash.reference_label('L3', 'c2_lens.z_mm') == ('not', 0.869)
    assert dash.reference_label('L2', 'mini_condenser.gain') == ('well', None)


def test_public_export_audit_finds_nothing(results, sub_l1, sub_l3, tmp_path):
    pe = pytest.importorskip('mic_agent.public_export')
    r = copy.deepcopy(results)
    r['runs'][0]['error'] = PRIVATE_STRINGS[0]
    page = _render(r, [sub_l1, sub_l3]).encode('utf-8')
    rep = dict(findings=[])
    pe._scan_content('column_2_4_dashboard.html', page, rep)
    assert rep['findings'] == []
    _, _, problems, _ = pe.check_page(page)
    assert problems == {}


# ================================================================ Round 1 blind-review regressions (RT-12)
SECRET_ANT = 'sk-' + 'ant-' + 'api03-SECRETBODY0123456789'


def _state(page: str, check: str) -> str:
    m = re.search(r'data-check="' + re.escape(html.escape(check)) + r'" data-state="([a-z_]+)"', page)
    assert m, check
    return m.group(1)


def test_mf1_counts_are_strict_ints_never_raw(results):
    r = copy.deepcopy(results)
    r['arm_aggregates']['nominal_design']['n_completed'] = '<script>alert(1)</script>'
    r['arm_aggregates']['nominal_design']['n_converged'] = True
    r['arm_aggregates']['gauss_newton_fixed_sweep']['n_converged'] = '2'
    page = _render(r)
    assert '<script>alert(1)</script>' not in page and 'alert(1)' not in page
    rows = {row['arm']: row for row in dash.arm_rows(r)}
    assert rows['nominal_design']['n_completed'] is None and rows['nominal_design']['n_converged'] is None
    assert rows['gauss_newton_fixed_sweep']['n_converged'] is None
    assert [dash.as_count(v) for v in (3, 0, -1, True, False, '3', 3.0, None)] == [3, 0, None, None, None, None,
                                                                                    None, None]
    ok = _render(results)
    assert '<td>2/2</td>' in ok                                      # valid ints still render


def test_mf2_embedded_paths_and_whole_field_redaction(results):
    for raw, keep in (('log:/mnt/share/run.log', 'log:'), (f'uri=x{BOB_HOME}/a', 'uri=x'), ('see(/tmp/w/x.json)', 'see('),
                      ('cache=/dev/shm/numba_1', 'cache='), ('at C:\\Users\\bob\\x', 'at '),
                      ('https://example.org/home/' + 'u/page', 'https://example.org'), ('bare /mnt then', 'bare ')):
        out = dash.scrub_text(raw)
        assert out.startswith(keep) and dash.PATH_PLACEHOLDER in out, (raw, out)
        assert '/mnt' not in out and '/home' not in out and 'Users' not in out
    assert dash.scrub_text('/homework and /dev/shm hygiene') == '/homework and /dev/shm hygiene'
    for field in (f'token {SECRET_ANT} tail', 'Authorization: Bearer ' + 'abcdefghijklmnopqrstuv',
                  'OPENAI_' + 'API_KEY=abc123', 'host ' + 'gco-' + 'gateway' + ' down', 'mail a.person@' + 'uni.example.jp'):
        assert dash.scrub_text(field) == dash.FIELD_PLACEHOLDER, field
    assert dash.scrub_text('bot noreply@example.com') == 'bot noreply@example.com'
    r = copy.deepcopy(results)
    r['runs'][1].update(status='failed', error=f'log:/mnt/share/x {SECRET_ANT}')
    r['backend'] = 'log:/mnt/share'
    page = _render(r)
    assert '/mnt' not in page and 'SECRETBODY' not in page and 'api03' not in page and 'share/x' not in page


def test_mf2_fallback_rules_identical_to_public_export(results, monkeypatch):
    pe = pytest.importorskip('mic_agent.public_export')
    assert dash._FALLBACK_PRIVATE.pattern == pe.PRIVATE.pattern and dash._FALLBACK_PRIVATE.flags == pe.PRIVATE.flags
    assert [(n, rx.pattern, rx.flags) for n, rx in dash._FALLBACK_SECRETS] == \
        [(n, rx.pattern, rx.flags) for n, rx in pe.SECRETS]
    assert dash._FALLBACK_EMAIL.pattern == pe.EMAIL.pattern
    assert (dash._FALLBACK_EMAIL_OK.pattern, dash._FALLBACK_EMAIL_OK.flags) == (pe._EMAIL_OK.pattern,
                                                                                pe._EMAIL_OK.flags)
    with_pe = [dash.scrub_text(x) for x in ('log:/mnt/share', SECRET_ANT, 'ok text', 'x ' + 'LC' + 'MD y')]
    monkeypatch.setattr(dash, '_PE', None)                          # a checkout without public_export
    assert [dash.scrub_text(x) for x in ('log:/mnt/share', SECRET_ANT, 'ok text', 'x ' + 'LC' + 'MD y')] == with_pe
    page = _render(results)
    assert dash.html_findings(page) == []
    assert dash.html_findings(page.replace('</main>', 'x@' + 'person.org</main>'))   # fallback scanner still bites


def test_mf3_leading_mode_is_the_largest_eigenvalue():
    recs = [dict(cells={'a': dict(err=2.0, signed=True), 'b': dict(err=-2.0, signed=True)}),
            dict(cells={'a': dict(err=1.0, signed=True), 'b': dict(err=1.0, signed=True)})]
    mode = dash.dominant_mode(['a', 'b'], recs)                     # E^T E = [[5,-3],[-3,5]]: eigenvalues 8 and 2
    assert mode['kind'] == 'signed' and math.isclose(mode['explained'], 0.8, rel_tol=1e-12)
    assert math.isclose(mode['loadings'][0], 1 / math.sqrt(2)) and math.isclose(mode['loadings'][1], -1 / math.sqrt(2))
    assert mode['collective'] is False
    a = [[4.0, 1.0, -2.0], [1.0, 2.0, 0.5], [-2.0, 0.5, 3.0]]
    vals, vecs = dash.jacobi_eigh(a)
    for i, lam in enumerate(vals):
        v = [vecs[r][i] for r in range(3)]
        assert max(abs(sum(a[r][c] * v[c] for c in range(3)) - lam * v[r]) for r in range(3)) < 1e-10
    assert math.isclose(sum(vals), 9.0)


def test_mf3_unsigned_or_mixed_errors_make_no_directional_claim(results):
    mixed = [dict(cells={'a': dict(err=1.0, signed=True), 'b': dict(err=2.0, signed=False)}),
             dict(cells={'a': dict(err=-1.0, signed=True), 'b': dict(err=1.0, signed=False)})]
    mode = dash.dominant_mode(['a', 'b'], mixed)
    assert mode['kind'] == 'magnitude' and mode['explained'] is None and mode['collective'] is None
    assert mode['profile'] == [pytest.approx(2 / 3), 1.0]
    page = _render(results)                                         # fixture records abs_error only
    assert 'id="mode-magnitude"' in page and dash.MAGNITUDE_MODE_TITLE in page
    assert 'of Σerr²' not in page and 'id="mode-signed"' not in page
    r = copy.deepcopy(results)                                      # one signed cell among absolute ones: still unsigned
    r['runs'][1]['metrics']['per_parameter']['diffraction_lens.z_mm']['signed_error'] = -1.5
    assert 'id="mode-signed"' not in _render(r) and 'signed and absolute errors mixed' in _render(r)
    s = copy.deepcopy(results)                                      # all signed, common shift -> collective claim allowed
    for run in s['runs']:
        for key, e in run['metrics']['per_parameter'].items():
            if key.endswith('.z_mm'):
                e['signed_error'] = e['abs_error'] * (1.0 if run['seed'] == 10 else -1.0)
    assert 'id="mode-signed"' in _render(s)


def test_mf4_partial_coverage_suppresses_reference_delta(results):
    page = _render(results)
    assert 'partial coverage 6/18: no Δ vs full reference' in page   # 6 of 18 L1 labels in the fixture
    full = copy.deepcopy(results)
    for run in full['runs']:
        labels = run['policy_report']['ref_identifiability']
        for el in L1_ELEMENTS:
            for par in ('a', 'b'):
                labels[f'{el}.{par}'] = 'well'
    page = _render(full)
    assert 'partial coverage' not in page.split('id="p4"')[1].split('<table class="grid-t ident">')[0]
    assert '<td class="dwell">-2</td>' in page                      # 16 well of 18 vs reference 18


def test_mf4_l3_lift_only_from_l3_posterior(results, sub_l3):
    l3 = copy.deepcopy(results)
    l3.update(level='L3', split='design_dev')
    for run in l3['runs']:
        run['seed'] += 200
        run['policy_report']['ref_identifiability'] = {'c2_lens.gain': 'coarse', 'c2_lens.z_mm': 'not',
                                                       'objective_lens.z_mm': 'well'}
    page = _render(l3, [sub_l3])
    assert 'id="l3-lift"' in page and 'c2_lens.gain (not → coarse)' in page
    assert 'partial coverage 3/52' in page and 'data-level="L1"' not in page
    l2_sub = dict(level='L2', seed=112, estimates={}, identifiability={'beam_deflector_upper.z_mm': 'well'})
    mixed = _render(results, [l2_sub, sub_l3])                       # L1 results + L2 + L3 submissions
    blocks = re.findall(r'<div class="level-block" data-level="(L\d)">', mixed)
    assert blocks == ['L1', 'L2', 'L3'] and 'id="l3-lift"' not in mixed and 'partial coverage 1/33' in mixed


def test_mf5_split_labels_come_from_the_split_field(results, sub_l1, sub_l3):
    for split, must, must_not in (('internal_holdback', 'held-out practice columns', 'not a held-out result'),
                                  ('calibration_dev', 'calibration split', 'held-out practice columns'),
                                  ('fresh_2027', 'unregistered split', 'not a held-out result')):
        r = copy.deepcopy(results)
        r['split'] = split
        page = _render(r)
        assert must in page and must_not not in page and f'<b>{dash.split_label(split)}</b>' in page
    r = copy.deepcopy(results)
    r.pop('split')
    page = _render(r)
    assert '<b>unrecorded</b>' in page and 'status unknown' in page and 'design_dev' not in page.split('id="p2"')[0]
    assert dash.submission_split(dict(level='L1', seed=25)) == 'calibration_dev'
    assert dash.submission_split(dict(level='L3', seed=235)) == 'internal_holdback'
    assert dash.submission_split(dict(level='L2', seed=5)) == 'unregistered_seed'
    assert dash.submission_split(dict(level='L1', seed=12, split='internal_holdback')) == 'internal_holdback'
    hold = dict(sub_l1, seed=31)
    groups = dash.group_submissions([sub_l3, hold, sub_l1])
    assert list(groups) == [('L1', 'design_dev'), ('L1', 'internal_holdback'), ('L3', 'design_dev')]
    page = _render(results, [sub_l3, hold, sub_l1])
    heads = re.findall(r'class="subgroup" data-level="(L\d)" data-split="([^"]+)"', page)
    assert heads == [('L1', 'Development split'), ('L1', 'Unseen test split'), ('L3', 'Development split')]
    assert 'L1/Development split: 1; L1/Unseen test split: 1; L3/Development split: 1' in page


def test_mf6_governance_needs_literal_true(results):
    page = _render(results)
    assert _state(page, 'Arm-order invariance control') == 'pass' and _state(page, 'Feature-leakage scan') == 'pass'
    assert _state(page, 'Temporary memory cleanup') == 'pass' and _state(page, 'Sandbox isolation & cold cache') == 'pass'
    r = copy.deepcopy(results)
    r['invariance_control']['passed'] = 'false'
    r['p2_identity_scan']['passed'] = 'true'
    r['shm_clean_after'] = 'false'
    r['gate_m1_timing_projection'] = dict(passes_2worker_cap='true', passes_serial_cap=None)
    for run in r['runs']:
        run['gate_g1_verified'] = 'true'
    page = _render(r)
    for check in ('Arm-order invariance control', 'Feature-leakage scan', 'Temporary memory cleanup', 'Sandbox isolation & cold cache',
                  'Runtime budget check'):
        assert _state(page, check) == 'unknown', check
    assert 'UNKNOWN' in page and 'clean after run=unknown' in page
    f = copy.deepcopy(results)
    f['invariance_control']['passed'] = False
    f['shm_clean_after'] = True
    f['shm_leaked_after'] = None                                    # leak list missing -> not provably clean
    f['runs'][0]['gate_g1_verified'] = False
    f['runs'][1].pop('status')
    page = _render(f)
    assert _state(page, 'Arm-order invariance control') == 'fail' and _state(page, 'Temporary memory cleanup') == 'unknown'
    assert _state(page, 'Sandbox isolation & cold cache') == 'fail' and _state(page, 'Run status') == 'unknown'
    assert _state(_render(dict(level='L1')), 'Run status') == 'not_run'


def test_sf1_sparse_seeds_are_not_materialised(results):
    assert dash.seed_summary(list(range(10, 20))) == '10–19'
    assert dash.seed_summary([1, 10 ** 15]) == '1, 1000000000000000'
    assert dash.seed_summary(list(range(0, 400, 2))).endswith('… (200 seeds)')
    r = copy.deepcopy(results)
    r['runs'][0]['seed'] = 10 ** 15                                 # a dense range would be 10**15 integers
    assert '1000000000000000' in _render(r)


def test_sf2_thresholds_are_strict(results):
    r = copy.deepcopy(results)
    per = r['runs'][1]['metrics']['per_parameter']
    per['diffraction_lens.z_mm'].update(abs_error=0.6, chi2_block=30.0, dof=10)   # exactly 2σ and exactly 3.0
    r['runs'][1]['policy_report']['chi2_per_valid'] = 3.0
    assert dash.find_outliers(r, 'gauss_newton_fixed_sweep') == []
    per['diffraction_lens.z_mm'].update(abs_error=0.6000001)
    r['runs'][1]['policy_report']['chi2_per_valid'] = 3.0000001
    found = dash.find_outliers(r, 'gauss_newton_fixed_sweep')
    assert {o['element'] for o in found} == {'diffraction_lens', '(whole run)'}
    assert '&gt; 1.00 is outside' in _render(results)


def test_sf3_cli_errors_are_clean(results, tmp_path, capsys):
    good = tmp_path / 'results.json'
    good.write_text(json.dumps(results), encoding='utf-8')
    cases = {
        'missing': (['--results', str(tmp_path / 'nope.json')], 'file not found'),
        'malformed': (['--results', str(tmp_path / 'bad.json')], 'malformed JSON (line 1'),
        'toplevel': (['--results', str(tmp_path / 'list.json')], 'top level must be a JSON object'),
        'schema': (['--results', str(tmp_path / 'schema.json')], 'runs must be a list'),
        'directory': (['--results', str(tmp_path)], 'is a directory'),
        'badsub': (['--results', str(good), '--submission', str(tmp_path / 'sub.json')], 'level must be L1, L2 or L3'),
        'out': (['--results', str(good), '--out', str(tmp_path / 'no_dir' / 'x.html')], 'cannot write'),
    }
    (tmp_path / 'bad.json').write_text('{"runs": [', encoding='utf-8')
    (tmp_path / 'list.json').write_text('[1, 2]', encoding='utf-8')
    (tmp_path / 'schema.json').write_text(json.dumps(dict(results, runs={'a': 1})), encoding='utf-8')
    (tmp_path / 'sub.json').write_text(json.dumps(dict(level='L9', estimates={})), encoding='utf-8')
    for name, (argv, expect) in cases.items():
        assert dash.main(argv) == 2, name
        err = capsys.readouterr().err
        assert expect in err and str(tmp_path) not in err and 'Traceback' not in err, (name, err)
    assert dash.main(['--results', str(good), '--out', str(tmp_path / 'ok.html')]) == 0
    assert (tmp_path / 'ok.html').read_text(encoding='utf-8').startswith('<!DOCTYPE html>')


# ================================================================ Round 2 close-out regressions (RT-12)
def test_mf2a_embedded_temp_roots_are_scrubbed(results):
    for raw in ('prefix/tmp/example/log', 'prefix/dev/shm/example', 'x/var/lib/run.json', 'y/private/var/f',
                'z' + BOB_HOME, 'w/mnt/share', 'v/Users/bob'):
        out = dash.scrub_text(raw)
        assert dash.PATH_PLACEHOLDER in out and 'example' not in out and '/' not in out.replace(
            dash.PATH_PLACEHOLDER, ''), (raw, out)
    assert dash.scrub_text('/dev/shm hygiene and χ²/valid') == '/dev/shm hygiene and χ²/valid'
    r = copy.deepcopy(results)
    r['backend'] = 'prefix/tmp/example/log'
    r['split'] = 'prefix/dev/shm/example'
    r['runs'][0]['arm'] = 'arm prefix/tmp/example/x'
    page = _render(r)
    assert 'tmp/example' not in page and 'shm/example' not in page and 'example/x' not in page
    assert dash.html_findings(page) == []


def test_mf2b_short_sha_checks_full_string_before_truncating(results):
    token = 'ghp_' + 'Ab1' * 12                                      # synthetic GitHub-style token, 40 chars
    assert dash.short_sha(token) == dash.FIELD_PLACEHOLDER
    assert dash.short_sha(BOB_HOME + '/' + 'a' * 40) == dash.FIELD_PLACEHOLDER
    assert dash.short_sha('not-a-sha') == '[not a hex SHA]'
    assert dash.short_sha('0123456789abcdef0123456789abcdef01234567') == '0123456789ab'
    r = copy.deepcopy(results)
    r['commit'] = token
    r['policy_sha256'] = 'xyz ' + token
    page = _render(r)
    assert token[:12] not in page and 'ghp_' not in page and 'Ab1Ab1' not in page
    assert page.count(dash.FIELD_PLACEHOLDER) >= 2


@pytest.mark.parametrize('scale', [1e-6, 1e-4, 1.0, 1e3, 1e6])
def test_mf3_mode_is_scale_invariant(scale):
    recs = [dict(cells={'a': dict(err=2.0 * scale, signed=True), 'b': dict(err=-2.0 * scale, signed=True)}),
            dict(cells={'a': dict(err=1.0 * scale, signed=True), 'b': dict(err=1.0 * scale, signed=True)})]
    mode = dash.dominant_mode(['a', 'b'], recs)
    assert mode['kind'] == 'signed' and math.isclose(mode['explained'], 0.8, rel_tol=1e-9)
    assert mode['collective'] is False
    assert math.isclose(mode['loadings'][0], 1 / math.sqrt(2), rel_tol=1e-9)
    assert math.isclose(mode['loadings'][1], -1 / math.sqrt(2), rel_tol=1e-9)
    vals, _ = dash.jacobi_eigh([[5.0 * scale ** 2, -3.0 * scale ** 2], [-3.0 * scale ** 2, 5.0 * scale ** 2]])
    assert sorted(v / scale ** 2 for v in vals) == pytest.approx([2.0, 8.0], rel=1e-9)


def test_calibrated_holdback_scores_and_raw_diagnostics(results):
    arm = 'gauss_newton_fixed_sweep'
    results.update(split='internal_holdback', calibration_c_applied_by_arm={arm: 3.043584})
    results['arm_aggregates'][arm].update(
        mean_calibrated_total=0.883448, mean_calibrated_accuracy=0.89967,
        mean_calibrated_interval=0.85911, mean_calibrated_coverage_2sigma=0.94444,
        worst_column_calibrated_coverage_2sigma=0.22222,
        mean_calibrated_identifiability_counts={'well': 11.75, 'coarse': 3.85, 'not': 2.4},
        mean_raw_identifiability_counts={'well': 14.15, 'coarse': 3.85, 'not': 0})
    page = _render(results)
    assert 'Calibrated · c = 3.044</td><td>0.8834</td><td>0.8997</td><td>0.8591</td><td>94.4%' in page
    assert '(worst 22.2%)' in page and '(worst 50.0%)' in page
    assert 'Raw · c = 1.0</td><td>0.8500</td><td>0.8600</td><td>0.8300</td><td>72.0%' in page
    assert f'{dash.arm_label(arm)}: 0.8834 score' in page and 'Raw diagnostics (c = 1.0) · Paired' in page
    panel = page.split('id="p4"')[1].split('</section>')[0]
    assert panel.index('11.75 / 3.85 / 2.4') < panel.index('14.15 / 3.85 / 0.0')
    assert 'uninflated intervals are not yet calibrated' not in page
    assert f'{dash.arm_label(arm)} c = 3.044' in page and f'{dash.arm_label(arm)} (22%)' in page


def test_uncalibrated_dev_keeps_raw_scores_and_warning(results):
    results['arm_aggregates']['gauss_newton_fixed_sweep']['mean_calibrated_total'] = None
    page = _render(results)
    assert 'Fixed-order sweep: 0.850 score' in page
    assert 'uninflated intervals are not yet calibrated' in page
    assert 'Calibrated · c' not in page and 'Calibrated scale c' not in page


@pytest.mark.parametrize('mismatch', [None, 'level', 'policy_sha256'])
def test_cli_verification_receipts(results, tmp_path, mismatch):
    receipt = dict(level=results['level'], policy_sha256=results['policy_sha256'], split='design_dev',
                   invariance_control=results.pop('invariance_control'),
                   p2_identity_scan=dict(status='absent', identities_found=[], n_rows=280, n_columns=10))
    results.pop('p2_identity_scan')
    results['split'] = 'internal_holdback'
    if mismatch:
        receipt[mismatch] = 'L2' if mismatch == 'level' else 'cd' * 32
    main, checks, out = (tmp_path / name for name in ('main.json', 'checks.json', 'page.html'))
    main.write_text(json.dumps(results), encoding='utf-8')
    checks.write_text(json.dumps(receipt), encoding='utf-8')
    assert dash.main(['--results', str(main), '--out', str(out), '--invariance-results', str(checks),
                      '--p2-results', str(checks)]) == 0
    page = out.read_text(encoding='utf-8')
    for check in ('Arm-order invariance control', 'Feature-leakage scan'):
        assert _state(page, check) == ('unknown' if mismatch else 'pass')
    if mismatch:
        assert 'mismatch' in page and 'bit-exact' not in page and '280 rows' not in page
    else:
        assert '2/2 bit-exact pairs, 0.000000 mm' in page and 'verified on the development split' in page
        assert '0 algebraic identities across 280 rows (10 columns)' in page


def test_receipt_precedence_and_invalid_evidence(results):
    results['invariance_control']['passed'] = False
    results['p2_identity_scan'] = dict(status='absent', identities_found=['identity'])
    page = dash.build_html(results, invariance_results={'invariance_control': {'passed': True}},
                           p2_results={'p2_identity_scan': {'passed': True}})
    assert _state(page, 'Arm-order invariance control') == 'fail'
    assert _state(page, 'Feature-leakage scan') == 'fail'
    results.pop('invariance_control')
    results.pop('p2_identity_scan')
    page = _render(results, invariance_results={'invariance_control': True},
                   p2_results={'p2_identity_scan': {'status': 'absent', 'identities_found': [], 'level': 'L2'}})
    assert _state(page, 'Arm-order invariance control') == 'unknown'
    assert _state(page, 'Feature-leakage scan') == 'unknown'


@pytest.mark.parametrize('possible,clipped,low,valid,state', [
    (None, 310, 0, 25044, 'info'), (0, 310, 0, 25044, 'info'), (None, 310, 86, 25044, 'warn'),
    (280, 0, 0, 270, 'pass'), (280, 0, 0, 0, 'warn')])
def test_l2_reader_labels_and_frame_counts(results, possible, clipped, low, valid, state):
    arm = 'l2_rk4_static_fisher'
    run = _run(110, arm, {})
    report = dict(n_valid=valid, n_frames=5600, n_clipped_frames=clipped, n_low_count_frames=low)
    if possible is not None:
        report['n_possible'] = possible
    run['policy_report'] = report
    results.update(level='L2', split='internal_holdback', runs=[run], arm_aggregates={'l2_rk4_fixed_sweep': {}},
                   paired_vs_fixed_sweep={arm: {'n_pairs': 1}}, disclosure='Digital-twin disclosure (B-8)',
                   invariance_control=None, p2_identity_scan=None, gate_m1_timing_projection={'passes_serial_cap': True})
    page = _render(results, atlas_arm=arm)
    assert 'Open-loop Fisher (3D RK4)' in page and 'Fixed-order sweep (3D RK4)' in page
    assert 'Paired against Fixed-order sweep' in page and 'Unseen test split' in page
    assert _state(page, 'Feature-leakage scan') == 'na' and '>N/A<' in page
    assert _state(page, 'Frames') == state
    if state == 'info':
        assert '>INFO<' in page and '310 camera-edge clipped frames safely masked out' in page
    assert (f'{valid:,}/{possible:,}' if possible else f'{valid:,}') + ' valid observables' in page
    for token in ('gauss_newton_fixed_sweep', arm, 'l2_rk4_fixed_sweep', 'B-8', 'B-5', 'R-5', 'P-2', 'P-4', 'P-7',
                  'Gate G1', 'Gate M1', 'internal_holdback', 'NOT RUN', '/0'):
        assert token not in page


def test_l3_holdback_single_level_render():
    hb_path = ROOT / 'bench' / 'results' / '2026-12-17-column-2-4-l3-holdback' / 'results.json'
    if not hb_path.is_file():
        pytest.skip('Level 3 holdback archive absent in checkout')
    hb3 = json.loads(hb_path.read_text(encoding='utf-8'))
    page = dash.build_html(hb3)
    assert dash.html_findings(page) == []
    for needle in ('0.7817', '0.7973', '22.65', '19.05', '10.3', '53.03', '1.77%', '1.007',
                   'Fixed-order sweep (L3 3D RK4)', 'Open-loop Fisher (L3 3D RK4)'):
        assert needle in page, needle
    for banned in ('id="l3-no-claim"', 'L3 lift not claimed', 'l3_rk4_fixed_sweep', 'l3_rk4_static_fisher',
                   'internal_holdback', 'B-8', 'P-4', 'Gate G1'):
        assert banned not in page, banned


def test_unified_dashboard_includes_l3_v11():
    hb_l1 = ROOT / 'bench' / 'results' / '2026-12-16-column-2-4-l1-holdback' / 'results.json'
    hb_l2 = ROOT / 'bench' / 'results' / '2026-12-16-column-2-4-l2-holdback' / 'results.json'
    hb_l3 = ROOT / 'bench' / 'results' / '2026-12-17-column-2-4-l3-holdback' / 'results.json'
    if not (hb_l1.is_file() and hb_l2.is_file() and hb_l3.is_file()):
        pytest.skip('Full L1/L2/L3 holdback archives absent in checkout')
    page = dash.build_unified_html(ROOT)
    assert dash._unified_html_check(page) == []
    for needle in ('0.7817', '0.7973', '22.65 / 19.05 / 10.30', '60 / 60', '53.033', '1.77%',
                   '1.0067', 'v1.1.0', 'tab-level3', 'tbl-l3',
                   '0.229 mm axial error vs. 0.222 mm at 0.01 s',
                   '200 Unseen Isolated Runs', 'nearest-rank 95th-percentile',
                   'Comparator Time Limits', 'evaluator.py, episode.py, instrument.py, log.py, tasks.py, tools.py',
                   '201.4 s, 0.905', '230.9 s, 0.892', '280.2 s, 0.824'):
        assert needle in page, needle
    for banned in ('returns blueprint values', 'L3 lift not claimed', 'l3_rk4_fixed_sweep',
                   'l3_rk4_static_fisher', 'internal_holdback', 'calibration_dev', 'design_dev', 'Gate G1',
                   'Wave-1 Host Load', 'Zero-oracle', 'Resolved Failure Regimes', 'vs. 0.229 mm'):
        assert banned not in page, banned
    scripts = re.findall(r'<script>(.*?)</script>', page, re.S)
    assert len(scripts) == 1
    node = shutil.which('node')
    if node is not None:
        proc = subprocess.run([node, '--check'], input=scripts[0].encode('utf-8'), capture_output=True)
        assert proc.returncode == 0, proc.stderr.decode('utf-8', 'replace')
