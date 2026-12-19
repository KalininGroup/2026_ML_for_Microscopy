"""Build the self-contained page ../Kikuchi_alignment_studio.html from the sources in this folder.

    python gui/build.py                       build from the pipeline files named in gui/sources.json
    python gui/build.py --sources other.json  use another list of pipeline files
    python gui/build.py --check               also self-test the offline assistant (needs Chrome or Edge) and measure the
                                              accuracy on the test patterns (needs Node.js)

gui/sources.json names the pipeline files: the master patterns (.npz), the network weights (.pt), the test
patterns (.npz) and the default instrument settings. A master or network file whose contents differ from the
one already in the page is exported again (gui/net/export_master.py, gui/net/export_net.py); an unchanged one
is left as it is, so the same files always give the same page.

engine.js  Kikuchi engine (clean-up, dictionary search, fit, simulator, TIFF reader), from Kikuchi_tilt_assistant.html
data.js    master pattern and the seven measured examples
netw.js    weights of the notebook's neural network
nn.js      the neural network in the browser: input preparation and forward pass
axes_data.js  all-zone-axes model of Kikuchi_GaAs_all_zone_axes.ipynb: master pattern for all directions and its CNN
orient.js  all-zone-axes engine (clean-up, CNN, dictionary, fit, tilt plan, bands, digital twin); also run in a worker
axes_app.js   interface of the all-zone-axes model: analysis, drawing, orientation view, digital twin practice
manual.js  user manual and the accuracy benchmark; also the assistant's knowledge
app.js     interface: analysis, drawing, practice microscope, tilt series, settings, manual
assistant.js  offline assistant: commands, questions, out-of-scope topics, manual search
assistant_cases.js  self-test of the offline assistant: about 70 messages and where each should go
agent.js   Claude agent (optional, online): tools that operate the app, streaming tool loop
vendor/anthropic-sdk.js  the Anthropic TypeScript SDK as one browser script (cd agent && npm install && npm run build)
"""
import datetime, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..'))
OUT = os.path.join(ROOT, 'Kikuchi_alignment_studio.html')
sys.path.insert(0, os.path.join(HERE, 'net'))
import export_master, export_net, export_axes   # noqa: E402


def read(name):
    with open(os.path.join(HERE, name), encoding='utf-8') as f:
        return f.read()


def arg(name):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None


def load_sources(path):
    with open(path, encoding='utf-8') as f:
        src = json.load(f)
    for k in ('masters', 'network', 'test_patterns', 'axes_patches', 'axes_network', 'axes_test_patterns'):
        if not os.path.exists(os.path.join(ROOT, src[k])):
            raise SystemExit(f'{os.path.basename(path)}: "{k}" names {src[k]}, which is not in {ROOT}')
    return src


def update_master(src):
    path, key = os.path.join(ROOT, src['masters']), src.get('master_key', 'gaas')
    sha = export_net.sha256(path); D = export_master.read_data(); old = D.get('master_source', {})
    if old.get('sha256') == sha and old.get('key') == key:
        same = old.get('file') == src['masters']
        print(f'master pattern: {src["masters"]} [{key}] is already in the page' + ('' if same else f' (same contents as {old.get("file")})'))
        if same: return sha
    else:
        export_master.write(path, key); D = export_master.read_data()
    D['master_source'] = dict(file=src['masters'], key=key, sha256=sha)
    with open(export_master.DATA, 'w', encoding='utf-8', newline='\n') as f:
        f.write('const DATA=' + json.dumps(D, ensure_ascii=False) + ';\n')
    return sha


def update_network(src):
    path = os.path.join(ROOT, src['network']); sha = export_net.sha256(path)
    name, have = export_net.current(); new = os.path.basename(src['network'])
    if have == sha:
        print(f'network: {src["network"]} is already in the page' + ('' if name == new else f' (same contents as {name})'))
        if name != new:
            text = open(export_net.OUT, encoding='utf-8').read()
            with open(export_net.OUT, 'w', encoding='utf-8', newline='\n') as f:
                f.write(text.replace(f'"meta":{{"source":{json.dumps(name)}', f'"meta":{{"source":{json.dumps(new)}', 1))
    else:
        export_net.export(path)
    return sha


def update_axes(src):
    patches, net = os.path.join(ROOT, src['axes_patches']), os.path.join(ROOT, src['axes_network'])
    sp, sn = export_net.sha256(patches), export_net.sha256(net)
    if export_axes.current() == (sp, sn):
        print(f'all-zone-axes model: {src["axes_patches"]} and {src["axes_network"]} are already in the page')
    else:
        try:
            import scipy  # noqa: F401
        except ImportError:
            raise SystemExit('The all-zone-axes files changed. Building their master pattern needs scipy (pip install scipy), as the notebook does.')
        export_axes.write(patches, net)
    return sp, sn


def build(src, sha_m, sha_n, sha_a):
    info = dict(masters=src['masters'], master_key=src.get('master_key', 'gaas'), master_sha256=sha_m[:12],
                network=src['network'], network_sha256=sha_n[:12], test_patterns=src['test_patterns'],
                instrument={k: v for k, v in src['instrument'].items() if not k.startswith('_')},
                axes_patches=src['axes_patches'], axes_patches_sha256=sha_a[0][:12], axes_network=src['axes_network'], axes_network_sha256=sha_a[1][:12],
                axes_test_patterns=src['axes_test_patterns'],
                built=datetime.date.today().isoformat())
    page = read('shell.html')
    parts = {
        '/* @css */': read('styles.css'),
        '/* @engine */': read('engine.js'),
        '/* @data */': read('data.js'),
        '/* @axesdata */': read('axes_data.js'),
        '/* @orient */': read('orient.js'),
        '/* @orisrc */': '// the engine once more as text, for the worker that reads patterns in the background\nconst ORI_SRC=' + json.dumps(read('orient.js')) + ';',
        '/* @sources */': '// pipeline files this page was built from (gui/sources.json)\nconst SOURCES=' + json.dumps(info) + ';',
        '/* @manual */': read('manual.js'),
        '/* @netw */': read('netw.js'),
        '/* @nn */': read('nn.js'),
        '/* @sdk */': read('vendor/anthropic-sdk.js'),
        '/* @app */': read('app.js') + '\n' + read('axes_app.js') + '\n' + read('assistant.js') + '\n' + read('agent.js') + '\n' + read('assistant_cases.js'),
    }
    for marker, text in parts.items():
        assert page.count(marker) == 1, marker
        assert '</script' not in text.lower(), f'{marker} contains </script'
        page = page.replace(marker, text)
    with open(OUT, 'w', encoding='utf-8', newline='\n') as f:
        f.write(page)
    print(f'wrote {os.path.normpath(OUT)} ({len(page.encode("utf-8")) / 1e6:.2f} MB)')


BROWSERS = [r'C:\Program Files\Google\Chrome\Application\chrome.exe', r'C:\Program Files (x86)\Google\Chrome\Application\chrome.exe',
            r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe', r'C:\Program Files\Microsoft\Edge\Application\msedge.exe',
            '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', '/usr/bin/google-chrome', '/usr/bin/chromium', '/usr/bin/chromium-browser']


def assistant_selftest():
    """Open the built page with #test-assistant in headless Chrome or Edge; 0 if every message goes where it should."""
    import html, pathlib, re, shutil
    exe = next((b for b in BROWSERS if os.path.exists(b)), None) or shutil.which('chrome') or shutil.which('chromium') or shutil.which('msedge')
    if not exe:
        print('assistant self-test skipped: no Chrome or Edge found'); return 0
    url = pathlib.Path(OUT).as_uri() + '#test-assistant'
    try:
        dom = subprocess.run([exe, '--headless=new', '--disable-gpu', '--virtual-time-budget=3000', '--dump-dom', url],
                             capture_output=True, text=True, encoding='utf-8', timeout=180).stdout
    except subprocess.TimeoutExpired:
        print('assistant self-test: the browser did not finish'); return 1
    m = re.search(r'<pre id="assistant-selftest">(.*?)</pre>', dom, re.S)
    if not m:
        print('assistant self-test: no result in the page'); return 1
    text = html.unescape(m.group(1)); print(text)
    return 0 if ' FAIL ' not in ' ' + text and 'FAIL "' not in text else 1


if __name__ == '__main__':
    src = load_sources(arg('--sources') or os.path.join(HERE, 'sources.json'))
    sha_m, sha_n, sha_a = update_master(src), update_network(src), update_axes(src)
    build(src, sha_m, sha_n, sha_a)
    if '--check' in sys.argv:
        sys.stdout.flush()
        bad = assistant_selftest(); print(); sys.stdout.flush()
        code = subprocess.call([sys.executable, os.path.join(HERE, 'net', 'benchmark.py'), os.path.join(ROOT, src['test_patterns'])])
        sys.stdout.flush()
        print('\nall-zone-axes model (needs scipy):'); sys.stdout.flush()
        sys.exit(bad or code or subprocess.call([sys.executable, os.path.join(HERE, 'net', 'bench_axes.py'), os.path.join(ROOT, src['axes_test_patterns'])]))
