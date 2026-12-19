"""Check the public checkout offline, including relative links and CLI imports."""
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from afmac.c5x.estimate import load_model

for p in [root / 'README.md', *(root / 'docs').glob('*.md'), *(root / 'results').glob('c*x/*.md')]:
    for link in re.findall(r'\]\(([^)]+)\)', p.read_text(encoding='utf8')):
        local = unquote(link.split('#')[0])
        if local and '://' not in local:
            target = (p.parent / local).resolve()
            if not target.is_relative_to(root) or not target.exists():
                raise FileNotFoundError(f'{p.name} -> {link}')
for i in range(1, 6):
    subprocess.run([sys.executable, '-m', f'afmac.c{i}x', '--help'], cwd=root,
                   check=True, stdout=subprocess.DEVNULL)
    book, = (root / 'notebooks').glob(f'C{i}_*.ipynb')
    for cell in json.loads(book.read_text(encoding='utf8'))['cells']:
        if cell['cell_type'] == 'code':
            compile(''.join(cell['source']), str(book), 'exec')
model, meta = load_model()
assert meta['method'] == 'B' and model.curves
print('Relative links, all five CLI imports, notebook syntax and C5 model passed.')
