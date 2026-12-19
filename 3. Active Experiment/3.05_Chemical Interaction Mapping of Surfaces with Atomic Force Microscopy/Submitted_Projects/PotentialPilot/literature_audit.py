"""Valency MCP (https://mcp.valency.io/) literature grounding and physical-bounds audit."""
import json
import os
from pathlib import Path
import requests
import re
import argparse

URL = 'https://mcp.valency.io/'
PROTO = '2025-11-25'
OUT = Path('results')


def load_token():
    token = os.environ.get('VALENCY_API_TOKEN', '').strip()
    if token:
        return token
    env = Path('.env')
    if env.exists():
        for line in env.read_text(encoding='utf-8').splitlines():
            if line.strip().startswith('VALENCY_API_TOKEN='):
                return line.split('=', 1)[1].strip().strip('"').strip("'")
    raise SystemExit('Set VALENCY_API_TOKEN in environment or local .env (see .env.example).')


class ValencyMCP:
    """Minimal Streamable HTTP MCP JSON-RPC client for Valency Bond."""
    def __init__(self, token):
        self.session = requests.Session()
        self.headers = {
            'Authorization': f'Bearer {token}',
            'Content-Type': 'application/json',
            'Accept': 'application/json, text/event-stream',
        }
        self.req_id = 0
        self.session_id = None
        self.protocol = PROTO
        self._initialize()

    def _post(self, payload, expect_response=True):
        headers = dict(self.headers)
        if self.session_id:
            headers['Mcp-Session-Id'] = self.session_id
        if self.protocol:
            headers['MCP-Protocol-Version'] = self.protocol
        r = self.session.post(URL, headers=headers, json=payload, timeout=45)
        r.raise_for_status()
        if 'Mcp-Session-Id' in r.headers:
            self.session_id = r.headers['Mcp-Session-Id']
        if not expect_response or not r.text.strip():
            return None
        ctype = r.headers.get('Content-Type', '')
        if 'text/event-stream' in ctype:
            # Parse last JSON-RPC data line from SSE stream
            data_lines = [ln[5:].strip() for ln in r.text.splitlines() if ln.startswith('data:')]
            return json.loads(data_lines[-1])
        return r.json()

    def _initialize(self):
        self.req_id += 1
        res = self._post({
            'jsonrpc': '2.0',
            'id': self.req_id,
            'method': 'initialize',
            'params': {
                'protocolVersion': PROTO,
                'capabilities': {},
                'clientInfo': {'name': 'PotentialPilot', 'version': '2.0.0'},
            },
        })
        self.protocol = res['result'].get('protocolVersion', PROTO)
        self._post({'jsonrpc': '2.0', 'method': 'notifications/initialized'}, expect_response=False)

    def call(self, name, arguments=None):
        self.req_id += 1
        res = self._post({
            'jsonrpc': '2.0',
            'id': self.req_id,
            'method': 'tools/call',
            'params': {'name': name, 'arguments': arguments or {}},
        })
        if 'error' in res:
            raise RuntimeError(f"MCP error in {name}: {res['error']}")
        if res['result'].get('isError'):
            raise RuntimeError(f'MCP tool failed: {name}')
        return res['result']


def extract_text(result):
    parts = [c.get('text', '') for c in result.get('content', []) if c.get('type') == 'text']
    text = '\n'.join(parts)
    try:
        return json.loads(text)
    except Exception:
        return text


def main():
    OUT.mkdir(exist_ok=True)
    mcp = ValencyMCP(load_token())
    sources = extract_text(mcp.call('list_sources'))

    queries = {
        'fm_afm_transient_dynamics': 'steady-state and transient behavior in dynamic atomic force microscopy PLL cantilever response',
        'sader_jarvis_inversion': 'frequency modulation atomic force microscopy force inversion finite amplitude Sader Jarvis',
        'copc_au111_force_spectroscopy': 'cobalt phthalocyanine Au(111) atomic force microscopy force spectroscopy interaction potential',
        'drift_correction_spm': 'scanning probe microscopy thermal piezo drift estimation compensation 3D force spectroscopy',
    }
    findings = {}
    paper_ids = []
    for key, q in queries.items():
        res = extract_text(mcp.call('semantic_search_papers', {'query': q, 'limit': 5}))
        findings[key] = res
        items = res.get('papers', res) if isinstance(res, dict) else (res if isinstance(res, list) else [])
        for item in items:
            pid = item.get('paper_id') or item.get('id') or item.get('arxiv_id')
            if pid and pid not in paper_ids:
                paper_ids.append(pid)

    wagner = extract_text(mcp.call('get_paper_by_id', {'paper_id': '1810.04237'}))
    ids = list(dict.fromkeys(['1810.04237']+[p['base_id'] for q in findings.values() for p in q['papers']]))
    # Keep all four topics represented, including the two registration papers.
    ids = list(dict.fromkeys(['21721699','22938307'] + ids))[:13]
    bibtex = []
    for i in range(0,len(ids),8):
        res = extract_text(mcp.call('export_papers_bibtex', {'paper_ids': ids[i:i+8]}))
        bibtex.append(res['bibtex'] if isinstance(res,dict) else res)
    save(dict(server=URL,protocol=mcp.protocol,sources=sources,wagner_2018=wagner,
              queries=findings,paper_ids=ids), '\n'.join(bibtex))


def save(audit, bib):
    import h5py
    import numpy as np
    from policy import transition
    from plant import DATA
    records = {p['doi']:p for q in audit['queries'].values() for p in q['papers'] if p.get('doi')}
    for doi in ('10.1063/1.3600453','10.1063/1.4738646'):
        p = records[doi]
        if doi not in bib:
            year = p['dates']['first_available']['value'][:4]
            bib += ('\n@article{pmid'+p['base_id']+',\n  title = {'+p['title']+'},\n  author = {'+
                    ' and '.join(p['authors'])+'},\n  year = {'+year+'},\n  doi = {'+doi+'}\n}\n')
    core = ['10.1021/acsnano.3c11219','10.1063/1.5078954','10.1063/1.3608447',
            '10.3762/bjnano.3.27','10.1063/1.3600453','10.1063/1.4738646']
    if any(d not in bib or d not in records for d in core):
        raise ValueError('Missing core paper. Retaining the previous bibliography.')
    keys = re.findall(r'(?m)^@\w+\{([^,]+),',bib)
    if len(set(keys))!=len(keys) or len(keys)!=13:
        raise ValueError('Unexpected BibTeX export')
    abstract = records[core[0]]['abstract']
    limit = float(re.search(r'less than ([0-9.]+) meV',abstract)[1])
    assert 'Ag(111)' in abstract
    with h5py.File(DATA) as raw, h5py.File('runs/gate.h5') as ref:
        metrics = {}
        for site in ('Co','L0','L1','L2','L3'):
            mask = ref['mask_'+site][:]
            y,x = np.where(mask)
            region = np.s_[y.min():y.max()+1,x.min():x.max()+1]
            def curve(key):
                return ref[key][region][mask[region]].mean(axis=0,dtype=float)
            u,f = 1000*curve('U_eV'),curve('F_pN')
            metrics[site] = dict(peak_attraction_pN=float(f.min()),U_min_meV=float(u.min()),
                z_min_A=float(ref['z_A'][u.argmin()]),U0_meV=float(u[0]),
                W0_meV=float(u[0]-u[400]-4*f[400]*.624150907))
        audit.pop('potentialpilot_bounds_checked',None)
        audit['comparison'] = dict(source_doi=core[0],literature_system='CO tip on CoPc/Ag(111)',
            literature_peak_magnitude_below_meV=limit,study_system='CoPc/Au(111)',
            interpretation='Context only. Different substrate, tip and energy definition. Co is boundary limited.',
            sites=metrics,amplitude_pm=float(raw.attrs['oscillation_amplitude']),
            stiffness_N_m=float(raw.attrs['spring_constant']),
            phase_response_rad_per_Hz={str(t):float(transition(t/1000)[2]) for t in (12,16,25)})
    audit['bibtex_keys'] = keys
    (OUT/'valency_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    (OUT/'valency_references.bib').write_text(bib.strip()+'\n',encoding='utf8')
    print(audit['comparison'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--offline',action='store_true')
    if parser.parse_args().offline:
        archive=json.loads((OUT/'valency_audit.json').read_text(encoding='utf8'))
        archive.setdefault('supplemental_ids_from_cached_queries',['21721699','22938307'])
        save(archive,(OUT/'valency_references.bib').read_text(encoding='utf8'))
    else:
        main()
