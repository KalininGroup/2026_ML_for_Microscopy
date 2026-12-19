"""Download Elsevier papers (full-text XML) and their figures (high and low quality) into a corpus folder.

Layout (one folder per paper):
    corpus/<Journal_Name>/<pii>/<pii>.xml
    corpus/<Journal_Name>/<pii>/<fig_id>.jpg        high quality
    corpus/<Journal_Name>/<pii>/<fig_id>_low.jpg    low quality
<fig_id> is the id of the <ce:figure> element in the XML (e.g. "f0005" or "fig1").
Captions are not stored in file names; use corpus_tools/figures.py to read them from the XML.

Usage:
    python3 fetch_elsevier.py --dois dois.txt --out corpus --keys keys.txt [--pdf]
    ELSEVIER_API_KEY=... python3 fetch_elsevier.py --dois dois.txt --out corpus

--dois : text file, one DOI per line (lines not starting with "10." are ignored)
--keys : text file, one API key per line. The first key is used; the next one only if a key is refused
         (HTTP 401/403) or rate-limited (429). Without --keys, the ELSEVIER_API_KEY variable is used.
--pdf  : also save <pii>.pdf
Re-running is safe: files that already exist are skipped. A summary is written to <out>/manifest.csv.
Full text is only returned for open-access papers or journals your institution subscribes to.
"""
import argparse, csv, os, re, sys, time, urllib.error, urllib.request

API = 'https://api.elsevier.com/content'


class Client:
    def __init__(self, keys):
        self.keys, self.i = keys, 0

    def get(self, url, accept):
        """GET with the current key; switch key on 401/403/429. Returns bytes, or None if not available."""
        for attempt in range(6):
            req = urllib.request.Request(url, headers={'X-ELS-APIKey': self.keys[self.i], 'Accept': accept,
                                                       'User-Agent': 'corpus-tools/0.1'})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                time.sleep(0.15)  # stay well under the API rate limit
                return data
            except urllib.error.HTTPError as e:
                if e.code in (401, 403, 429) and self.i + 1 < len(self.keys):
                    log(f'  HTTP {e.code} with key #{self.i}; switching to key #{self.i + 1}')
                    self.i += 1
                    time.sleep(2 if e.code == 429 else 0.5)
                    continue
                if e.code in (401, 403, 404):
                    return None
                log(f'  HTTP {e.code}; retrying')
            except Exception as e:  # network errors
                log(f'  {e!r}; retrying')
            time.sleep(3 * (attempt + 1))
        return None


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def save(path, data):
    tmp = path + '.part'
    with open(tmp, 'wb') as f:
        f.write(data)
    os.replace(tmp, path)


def tag(x, name):
    m = re.search(rf'<{name}>\s*(.*?)\s*</{name}>', x, re.S)
    return re.sub(r'\s+', ' ', m.group(1)) if m else ''


def paper_info(x):
    """pii (letters and digits only), journal folder name and title from the full-text XML."""
    eid = tag(x, 'eid')
    pii = eid.replace('1-s2.0-', '') if eid else re.sub(r'[^A-Za-z0-9]', '', tag(x, 'pii'))
    journal = re.sub(r'[^A-Za-z0-9]+', '_', tag(x, 'prism:publicationName')).strip('_') or 'Unknown_Journal'
    return pii, journal, tag(x, 'dc:title')


def figure_files(x):
    """[(fig_id, quality, url)] for every <ce:figure>: 'high' = IMAGE-HIGH-RES, 'low' = IMAGE-DOWNSAMPLED."""
    objects = {}  # (locator, type) -> url
    for attrs, url in re.findall(r'<object ([^>]*)>([^<]+)</object>', x):
        ref, typ = re.search(r'ref="([^"]+)"', attrs), re.search(r'type="([^"]+)"', attrs)
        if ref and typ:
            objects[(ref.group(1), typ.group(1))] = url.replace('&amp;', '&')
    out = []
    for fig in re.finditer(r'<ce:figure\b([^>]*)>(.*?)</ce:figure>', x, re.S):
        fid = re.search(r'\bid="([^"]+)"', fig.group(1))
        if not fid:
            continue
        locators = re.findall(r'<ce:link\b[^>]*locator="([^"]+)"', fig.group(2))
        for j, loc in enumerate(locators):
            name = fid.group(1) if len(locators) == 1 else f'{fid.group(1)}_{loc}'
            for quality, typ in (('high', 'IMAGE-HIGH-RES'), ('low', 'IMAGE-DOWNSAMPLED')):
                if (loc, typ) in objects:
                    out.append((name, quality, objects[(loc, typ)]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dois', required=True)
    ap.add_argument('--out', default='corpus')
    ap.add_argument('--keys')
    ap.add_argument('--pdf', action='store_true')
    a = ap.parse_args()

    keys = [l.strip() for l in open(a.keys) if l.strip()] if a.keys else [os.environ.get('ELSEVIER_API_KEY', '')]
    if not keys or not keys[0]:
        sys.exit('No API key: pass --keys or set ELSEVIER_API_KEY')
    dois = [l.strip() for l in open(a.dois) if l.strip().startswith('10.')]
    client = Client(keys)
    os.makedirs(a.out, exist_ok=True)
    index_path = os.path.join(a.out, '.doi_index.csv')  # doi -> folder, so re-runs skip the XML request
    index = {r['doi']: r['folder'] for r in csv.DictReader(open(index_path))} if os.path.exists(index_path) else {}

    rows = []
    for n, doi in enumerate(dois, 1):
        row = dict(doi=doi, journal='', pii='', title='', fulltext='no', n_figures=0, high_saved=0, low_saved=0,
                   pdf='', note='')
        folder = index.get(doi)
        xml_path = None
        if folder:
            xml_path = os.path.join(a.out, folder, os.path.basename(folder) + '.xml')
        if not xml_path or not os.path.exists(xml_path):
            data = client.get(f'{API}/article/doi/{doi}?view=FULL', 'text/xml')
            if data is None:
                row['note'] = 'XML not available'
                rows.append(row); log(f'[{n}/{len(dois)}] {doi}: XML not available'); continue
            pii, journal, _ = paper_info(data.decode('utf-8', 'ignore'))
            folder = os.path.join(journal, pii)
            os.makedirs(os.path.join(a.out, folder), exist_ok=True)
            xml_path = os.path.join(a.out, folder, pii + '.xml')
            save(xml_path, data)
            index[doi] = folder
            with open(index_path, 'w', newline='') as f:
                w = csv.writer(f); w.writerow(['doi', 'folder']); w.writerows(index.items())
        x = open(xml_path, encoding='utf-8', errors='ignore').read()
        pii, journal, title = paper_info(x)
        d = os.path.dirname(xml_path)
        row.update(journal=journal, pii=pii, title=title,
                   fulltext='yes' if ('<ce:sections' in x or '<body' in x) else 'no (abstract only)')

        files = figure_files(x)
        row['n_figures'] = len({name for name, _, _ in files})
        for name, quality, url in files:
            ext = os.path.splitext(url.split('?')[0])[1] or '.jpg'
            path = os.path.join(d, name + ('' if quality == 'high' else '_low') + ext)
            if not os.path.exists(path):
                b = client.get(url, '*/*')
                if b:
                    save(path, b)
            if os.path.exists(path):
                row[f'{quality}_saved'] += 1

        if a.pdf:
            path = os.path.join(d, pii + '.pdf')
            if not os.path.exists(path):
                b = client.get(f'{API}/article/doi/{doi}', 'application/pdf')
                if b and b[:5] == b'%PDF-':
                    save(path, b)
            row['pdf'] = 'yes' if os.path.exists(path) else 'no'
        rows.append(row)
        log(f'[{n}/{len(dois)}] {doi} -> {journal}/{pii}: fulltext={row["fulltext"]} '
            f'figures high {row["high_saved"]}/{row["n_figures"]}, low {row["low_saved"]}/{row["n_figures"]}')

    with open(os.path.join(a.out, 'manifest.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    log('done:', sum(r['fulltext'] == 'yes' for r in rows), 'of', len(rows), 'papers with full text;',
        sum(r['high_saved'] for r in rows), 'high and', sum(r['low_saved'] for r in rows), 'low quality figures')


if __name__ == '__main__':
    main()
