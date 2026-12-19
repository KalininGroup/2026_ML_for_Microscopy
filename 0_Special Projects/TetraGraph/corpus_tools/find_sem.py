"""Find SEM figures, where they are referred to in the text, and sentences that state SEM imaging parameters.

No graph is built here; this only reads the downloaded XML files.

Usage (needs spaCy + en_core_web_sm; see corpus_tools/Dockerfile.spacy):
    python3 find_sem.py --corpus corpus --out corpus/_analysis

Outputs in --out:
    sem_figures.csv            one row per figure: is it SEM (yes / maybe / no), which imaging techniques the caption
                               names, how many paragraphs refer to it
    figure_mentions.jsonl      one line per (figure, paragraph that refers to it), with the section title
    sem_parameter_sentences.csv   sentences that mention SEM parameters: voltage (kV), working distance, magnification,
                               detector, beam current, microscope maker / model
    summary.txt                counts

How a figure is labelled
    yes   : the caption names SEM (e.g. "SEM", "scanning electron", "FESEM", "BSE", "secondary electron", "ECCI")
    maybe : the caption names no imaging technique but says micrograph / morphology / microstructure / image,
            and a paragraph that refers to the figure names SEM. Check these by looking at the image.
    unclear : image-like caption, but neither the caption nor the referring paragraphs name a technique.
            Needs a look at the image.
    no    : otherwise (graphs, schematics, or another technique such as TEM, optical, EBSD maps)
EBSD and EDS maps are acquired in an SEM but are separate image types; they are listed in `techniques` and
counted as SEM only if the caption also names SEM.
"""
import argparse, csv, glob, json, os, re, collections
import xml.etree.ElementTree as ET

import spacy

# --- patterns ---------------------------------------------------------------------------------------------------
SEM = re.compile(r'\b(SEM|FE-?SEM|FEG-?SEM|scanning electron|secondary[- ]electron|SE\s+(image|micrograph|mode)|'
                 r'BSE|BSED|back-?scatter(ed)?[- ]electron|backscatter(ed)?\s+(image|mode|micrograph)|ECCI|'
                 r'electron channell?ing contrast)\b', re.I)
TECH = {
    'SEM': SEM,
    'EBSD': re.compile(r'\b(EBSD|electron back-?scatter(ed)? diffraction|IPF|inverse pole figure|KAM|kernel average misorientation)\b', re.I),
    'EDS': re.compile(r'\b(EDS|EDX|EDXS|energy[- ]dispersive)\b', re.I),
    'TEM': re.compile(r'\b(TEM|STEM|HRTEM|HAADF|transmission electron|SAED|selected area (electron )?diffraction)\b', re.I),
    'OM': re.compile(r'\b(OM|optical micro(graph|scope|scopy)|light micro(graph|scope|scopy))\b', re.I),
    'APT': re.compile(r'\b(APT|atom probe)\b', re.I),
    'XRD': re.compile(r'(\bXRD\b|X-ray diffract|X-ray (source|tube)|K\s?α|Kalpha|\bdiffractometer)', re.I),
    'EPMA': re.compile(r'\b(EPMA|electron probe micro-?analy[sz]\w*)\b', re.I),
}
IMAGE_WORDS = re.compile(r'\b(micrograph|morpholog|microstructure|image|fractograph|fracture surface)', re.I)

KV = re.compile(r'(\d+(?:\.\d+)?)\s*(?:kV|kv|KV)\b')
WD = re.compile(r'(working distance|\bWD\b)[^.;]{0,40}?(\d+(?:\.\d+)?)\s*mm', re.I)
MAG = re.compile(r'(magnification[^.;]{0,30}?\d[\d,.]*\s*[x×]|\b\d[\d,.]*\s*[x×]\s*magnification|[x×]\s*\d[\d,]{2,})', re.I)
DETECTOR = re.compile(r'\b(in-?lens|InLens|ETD|Everhart[- ]Thornley|BSED?|SE2|SE detector|secondary electron detector|'
                      r'backscatter(ed)? electron detector|CBS|TLD|through[- ]the[- ]lens)\b', re.I)
CURRENT = re.compile(r'(\d+(?:\.\d+)?)\s*(nA|pA|µA|μA)\b')

MAKERS = ['Zeiss', 'Carl Zeiss', 'FEI', 'Thermo Fisher', 'ThermoFisher', 'Thermo Scientific', 'JEOL', 'Hitachi',
          'TESCAN', 'Tescan', 'Phenom', 'Nikon', 'Olympus', 'Leica', 'Philips', 'Oxford Instruments', 'EDAX', 'Bruker',
          'Gatan', 'Cameca', 'CAMECA', 'Shimadzu', 'COXEM', 'Keyence', 'KEYENCE', 'TSL']
MODELS = [r'JSM-?\s?\d+\w*', r'JIB-?\d+\w*', r'SU-?\s?\d{3,4}\w*', r'S-\d{4}\w*', r'Regulus\s?\d+\w*', r'Quanta\s?\d+\w*',
          r'Helios\s?(\d+\w*|G\d|NanoLab\w*)', r'Nova\s?Nano\s?SEM\s?\d*', r'Apreo\s?\w*', r'Verios\s?\w*', r'Scios\s?\d*',
          r'Inspect\s?[FS]\d+', r'Sigma\s?(\d{3}|VP|HD)', r'Merlin', r'Gemini\s?(SEM)?\s?\d+', r'Supra\s?\d+', r'Ultra\s?(\d+|Plus)',
          r'EVO\s?\d+\w*', r'Crossbeam\s?\d+', r'Auriga', r'MIRA\s?\d*\w*', r'VEGA\s?\d*\w*', r'LYRA\s?\d*\w*', r'CLARA', r'AMBER\s?X?',
          r'Talos\s?F\d+\w*', r'Tecnai\s?\w+', r'Titan\s?(G\d|\d+|Themis|Cubed)\w*', r'JEM-?\s?\d+\w*', r'JXA-?\s?\d+\w*']
MODEL_RE = re.compile(r'\b(' + '|'.join(MODELS) + r')(?![a-z])')  # case-sensitive


def build_nlp():
    nlp = spacy.load('en_core_web_sm')
    ruler = nlp.add_pipe('entity_ruler', before='ner', config={'overwrite_ents': True})
    pats = [{'label': 'MAKER', 'pattern': m} for m in MAKERS]
    pats += [{'label': 'MAKER', 'pattern': [{'LOWER': t.lower()} for t in m.split()]} for m in MAKERS if ' ' in m]
    pats += [{'label': 'MODEL', 'pattern': [{'TEXT': {'REGEX': r'^(' + p.replace(r'\s?', '').replace(r'\s', '') + r')$'}}]}
             for p in MODELS]
    ruler.add_patterns(pats)
    return nlp


# --- XML walking ------------------------------------------------------------------------------------------------
def local(el):
    return el.tag.rsplit('}', 1)[-1]


def text(el):
    return re.sub(r'\s+', ' ', ''.join(el.itertext())).strip()


def paragraphs(root):
    """Yield (section title path, paragraph element) for body paragraphs, tracking nested section titles."""
    def walk(el, path):
        for c in el:
            n = local(c)
            if n == 'section':
                title = next((text(t) for t in c if local(t) == 'section-title'), '')
                yield from walk(c, path + [title])
            elif n == 'para':
                yield ' > '.join(p for p in path if p), c
            elif n not in ('figure', 'table', 'caption', 'bibliography', 'floats'):
                yield from walk(c, path)
    body = next((e for e in root.iter() if local(e) == 'sections'), None)
    if body is not None:
        yield from walk(body, [])


def figures(root):
    for f in root.iter():
        if local(f) == 'figure' and f.get('id'):
            yield (f.get('id'), next((text(c) for c in f if local(c) == 'label'), ''),
                   next((text(c) for c in f if local(c) == 'caption'), ''))


def refs(para):
    ids = set()
    for r in para.iter():
        if local(r) in ('cross-ref', 'cross-refs', 'float-anchor'):
            ids.update((r.get('refid') or '').split())
    return ids


def context(sentence, paragraph):
    """'SEM' if the sentence names SEM; 'SEM (paragraph)' if the sentence names no technique but its paragraph names
    SEM; the other technique if the sentence names one (e.g. XRD, TEM); otherwise ''."""
    if SEM.search(sentence):
        return 'SEM'
    others = [k for k, rx in TECH.items() if k not in ('SEM', 'EBSD', 'EDS') and rx.search(sentence)]
    if others:
        return ' '.join(others)
    return 'SEM (paragraph)' if SEM.search(paragraph) else ''


# --- main -------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', default='corpus')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.corpus, '_analysis')
    os.makedirs(out, exist_ok=True)
    nlp = build_nlp()

    fig_rows, mention_lines, param_rows = [], [], []
    xmls = sorted(p for p in glob.glob(os.path.join(a.corpus, '*', '*', '*.xml'))
                  if os.path.basename(p)[:-4] == os.path.basename(os.path.dirname(p)))
    for xp in xmls:
        root = ET.parse(xp).getroot()
        pii = os.path.basename(xp)[:-4]
        journal = os.path.basename(os.path.dirname(os.path.dirname(xp)))
        paras = [(sec, p, text(p), refs(p)) for sec, p in paragraphs(root)]

        # figures and where they are referred to
        for fid, label, cap in figures(root):
            ment = [(sec, t) for sec, _, t, r in paras if fid in r]
            techs = [k for k, rx in TECH.items() if rx.search(cap)]
            if 'SEM' in techs:
                sem = 'yes'
            elif not set(techs) - {'EBSD', 'EDS'} and IMAGE_WORDS.search(cap) and any(SEM.search(t) for _, t in ment):
                sem = 'maybe'
            elif not techs and IMAGE_WORDS.search(cap):
                sem = 'unclear'
            else:
                sem = 'no'
            fig_rows.append(dict(journal=journal, pii=pii, fig_id=fid, label=label, sem=sem,
                                 techniques=' '.join(techs), n_mentions=len(ment), caption=cap))
            for sec, t in ment:
                mention_lines.append(dict(pii=pii, fig_id=fid, label=label, sem=sem, section=sec, paragraph=t))

        # sentences that state SEM parameters
        for sec, _, t, _ in paras:
            if not (KV.search(t) or MODEL_RE.search(t) or any(m in t for m in MAKERS) or WD.search(t)):
                continue  # cheap filter before running spaCy
            doc = nlp(t)
            for s in doc.sents:
                st = s.text
                ents = [(e.text, e.label_) for e in s.ents]
                found = {e for e, l in ents if l == 'MAKER'} | {m for m in MAKERS if re.search(rf'\b{re.escape(m)}\b', st)}
                makers = sorted({m.lower(): m for m in sorted(found)}.values())  # one entry per maker, ignoring case
                models = sorted({m.group(0).strip() for m in MODEL_RE.finditer(st)} | {e for e, l in ents if l == 'MODEL'})
                kv = [m.group(1) for m in KV.finditer(st)]
                wd = [m.group(2) for m in WD.finditer(st)]
                if not (kv or makers or models or wd):
                    continue
                param_rows.append(dict(
                    pii=pii, section=sec,
                    context=context(st, t),
                    other_technique=' '.join(k for k, rx in TECH.items() if k != 'SEM' and rx.search(st)),
                    kV=';'.join(kv), working_distance_mm=';'.join(wd),
                    magnification=';'.join(m.group(0) for m in MAG.finditer(st)),
                    detector=';'.join(sorted({m.group(0) for m in DETECTOR.finditer(st)})),
                    beam_current=';'.join(''.join(m.groups()) for m in CURRENT.finditer(st)),
                    maker=';'.join(makers), model=';'.join(models),
                    spacy_org_product=';'.join(e for e, l in ents if l in ('ORG', 'PRODUCT')),
                    sentence=st))

    def write_csv(name, rows):
        with open(os.path.join(out, name), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    write_csv('sem_figures.csv', fig_rows)
    write_csv('sem_parameter_sentences.csv', param_rows)
    with open(os.path.join(out, 'figure_mentions.jsonl'), 'w', encoding='utf-8') as f:
        for m in mention_lines:
            f.write(json.dumps(m, ensure_ascii=False) + '\n')

    c = collections.Counter(r['sem'] for r in fig_rows)
    papers_sem = {r['pii'] for r in fig_rows if r['sem'] == 'yes'}
    semctx = [r for r in param_rows if r['context'].startswith('SEM')]
    papers_param = {r['pii'] for r in semctx}
    semfig = [r for r in fig_rows if r['sem'] == 'yes']
    lines = [
        f'papers: {len(xmls)}',
        f'figures: {len(fig_rows)} (SEM yes {c["yes"]}, maybe {c["maybe"]}, unclear {c["unclear"]}, no {c["no"]})',
        f'papers with at least one SEM figure: {len(papers_sem)}',
        f'SEM figures referred to in the text: {sum(r["n_mentions"] > 0 for r in semfig)} of {len(semfig)}',
        f'parameter sentences: {len(param_rows)} (SEM context {len(semctx)}: sentence names SEM '
        f'{sum(r["context"] == "SEM" for r in semctx)}, only its paragraph does {sum(r["context"] == "SEM (paragraph)" for r in semctx)})',
        f'papers with an SEM parameter sentence: {len(papers_param)}',
        f'  ... stating kV: {len({r["pii"] for r in semctx if r["kV"]})}, '
        f'maker or model: {len({r["pii"] for r in semctx if r["maker"] or r["model"]})}, '
        f'working distance: {len({r["pii"] for r in semctx if r["working_distance_mm"]})}',
    ]
    open(os.path.join(out, 'summary.txt'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
