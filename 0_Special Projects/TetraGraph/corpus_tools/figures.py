"""Read figure information from a paper's Elsevier full-text XML, so captions never need to be stored elsewhere.

    from corpus_tools.figures import list_figures, get_caption, get_mentions, figure_path

    paper = 'corpus/Journal_of_Materials_Research_and_Technology/S2238785421015246'
    list_figures(paper)             # [{'fig_id': 'fig1', 'label': 'Fig. 1', 'caption': '...', 'high': path, 'low': path}, ...]
    get_caption(paper, 'fig2')      # caption text of one figure
    get_mentions(paper, 'fig2')     # paragraphs in the paper text that refer to the figure
    figure_path(paper, 'fig2', 'low')

`paper` is the paper folder (corpus/<Journal_Name>/<pii>). Command line:
    python3 figures.py <paper folder> [fig_id]
"""
import glob, os, re, sys
import xml.etree.ElementTree as ET


def _local(el):
    return el.tag.rsplit('}', 1)[-1]


def _text(el):
    """Readable text of an element: math and cross-references kept as their text, extra spaces removed."""
    return re.sub(r'\s+', ' ', ''.join(el.itertext())).strip()


_cache = {}


def _root(paper):
    pii = os.path.basename(os.path.normpath(paper))
    path = os.path.join(paper, pii + '.xml')
    if path not in _cache:
        _cache[path] = ET.parse(path).getroot()
    return _cache[path]


def figure_path(paper, fig_id, quality='high'):
    """Path of the saved image for a figure ('high' or 'low'), or None if it was not downloaded."""
    pattern = f'{fig_id}.*' if quality == 'high' else f'{fig_id}_low.*'
    hits = [p for p in glob.glob(os.path.join(paper, pattern)) if not p.endswith(('.xml', '.pdf', '.part'))]
    return hits[0] if hits else None


def list_figures(paper):
    out = []
    for fig in _root(paper).iter():
        if _local(fig) != 'figure':
            continue
        fid = fig.get('id')
        label = next((_text(c) for c in fig if _local(c) == 'label'), '')
        caption = next((_text(c) for c in fig if _local(c) == 'caption'), '')
        out.append(dict(fig_id=fid, label=label, caption=caption,
                        high=figure_path(paper, fid, 'high'), low=figure_path(paper, fid, 'low')))
    return out


def get_caption(paper, fig_id):
    for f in list_figures(paper):
        if f['fig_id'] == fig_id:
            return f['caption']
    raise KeyError(f'{fig_id} not found in {paper}')


def get_mentions(paper, fig_id):
    """Paragraphs (<ce:para>) of the paper that cite the figure via <ce:cross-ref> or <ce:cross-refs>."""
    out = []
    for para in _root(paper).iter():
        if _local(para) != 'para':
            continue
        for ref in para.iter():
            if _local(ref) in ('cross-ref', 'cross-refs', 'float-anchor') and fig_id in (ref.get('refid') or '').split():
                out.append(_text(para))
                break
    return out


if __name__ == '__main__':
    paper = sys.argv[1]
    if len(sys.argv) > 2:
        print(get_caption(paper, sys.argv[2]))
        for p in get_mentions(paper, sys.argv[2]):
            print('-', p[:300])
    else:
        for f in list_figures(paper):
            print(f['fig_id'], '|', f['label'], '|', f['caption'][:100], '|', bool(f['high']), bool(f['low']))
