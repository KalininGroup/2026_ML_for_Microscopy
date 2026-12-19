"""Verify the frozen scientific code offline, even from a downloaded ZIP.
Francisco Angulo de Lafuente / Agnuxo1Lab · MIT
"""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
HISTORY = [
    'a84017a044e4102ea8fc28505a77a67c5a0a32cd',
    'fec8df2c3335c2bb5d350973e2dcc5553aa1cc18',
    '85d317da2134f01e74f741b452d67c23f74287ee',
]
REDACTIONS = {'vendor/pixelflow/CITATION.cff', 'vendor/sources.json'}


def git_id(kind, data):
    return hashlib.sha1(kind.encode() + b' ' + str(len(data)).encode() + b'\0' + data).hexdigest()


def tree_id(files):
    """Object names follow Git's byte ordering, including the directory slash."""
    leaves, groups = [], {}
    for path, digest in files.items():
        name, sep, child = path.partition('/')
        if sep:
            groups.setdefault(name, {})[child] = digest
        else:
            leaves.append((name.encode(), b'100644 ' + name.encode() + b'\0' + bytes.fromhex(digest)))
    for name, members in groups.items():
        leaves.append((name.encode() + b'/', b'40000 ' + name.encode() + b'\0' + bytes.fromhex(tree_id(members))))
    return git_id('tree', b''.join(data for _, data in sorted(leaves)))


def check(test, why):
    if not test:
        raise ValueError(why)


def verify():
    manifest = json.loads((DOCS / 'snapshots.json').read_text(encoding='utf-8'))
    check([s['original'] for s in manifest['history']] == HISTORY, 'Original commit list')
    with tempfile.TemporaryDirectory() as tmp:
        def git(*args):
            return subprocess.check_output(['git', '-C', tmp, *map(str, args)], stderr=subprocess.PIPE)
        git('init', '--bare', '--quiet')
        for label in ('study.bundle', 'supplement.bundle'):
            bundle = DOCS / label
            check(hashlib.sha256(bundle.read_bytes()).hexdigest() == manifest['bundles'][label], label)
            git('bundle', 'unbundle', bundle)
        for index, row in enumerate(manifest['history']):
            public = row['public']
            check(len(public)==40 and all(c in '0123456789abcdef' for c in public), 'Public object id')
            listing = git('ls-tree', '-r', '-z', public)
            tree = {}
            for entry in listing.split(b'\0'):
                if not entry:
                    continue
                metadata, path = entry.split(b'\t', 1)
                mode, kind, oid = metadata.split()
                check((mode,kind)==(b'100644', b'blob'), 'Unexpected entry type')
                decoded = path.decode()
                check((ROOT / decoded).resolve().is_relative_to(ROOT), 'Expected project-relative paths')
                tree[decoded] = oid.decode()
            check(len(tree)==row['files'], 'File count')
            check(tree_id(tree)==git('rev-parse', public+'^{tree}').decode().strip(), 'Public tree')
            check(set(row['replaced'])==REDACTIONS, 'Only the two contact metadata files can differ')
            historical = tree | row['replaced']
            commit = row['original_commit'].encode()
            check(commit.startswith(b'tree '+tree_id(historical).encode()+b'\n'), 'Recovered historical tree')
            check(git_id('commit', commit)==row['original'], 'Historical commit identity')
            if index:
                check(b'\nparent '+HISTORY[index-1].encode()+b'\n' in commit, 'Historical parent')
            print(row['original'], 'verified against', public, 'files', len(tree))
        # Verify the currently shipped implementation, including the fast exporter.
        for path, expected in tree.items():
            if path.endswith('.py') or path.startswith('vendor/') or path in {
                'docs/groups.json', 'docs/protocol.md', 'supplement/contrast.md', 'requirements.txt', 'LICENSE'
            }:
                check(git_id('blob', (ROOT/path).read_bytes()) == expected, 'Changed released input: '+path)
        print('Source, frozen protocol, metadata and dependencies verified.')
        print('The omitted contact field and wall clock are not independently validated by this proof.')


if __name__ == '__main__':
    verify()
