import json,sys,zipfile,os
from pathlib import Path
if __name__=='__main__':
    with zipfile.ZipFile(sys.argv[1]) as z:
        import hashlib
        expected={'tem.pt': 'bed6dc54450973e5187d1e321983adb41db44ebb9167520bdb0e2bbff8acffb6', 'config.json': '68776d0527ffec36f24b3c0809474588856569ef3bcb24895d5fc3ca281046e2', 'S3_decoder.pt': '107e04f49ca620bbf8cc1ff74db71755f342e3e6095825bc749d275cdba320ec'}
        legacy='SEM_pipeline/models/config.json' in z.namelist()
        prefix='SEM_pipeline/models/' if legacy else ''
        cfg=json.loads(z.read(prefix+'config.json'))
        if not legacy and cfg['source']!='TEM E4 Fold 0 final':raise ValueError('Expected E4 fold 0')
        folder=Path('models')/('E1_S3_legacy' if legacy else ('E4_SEM' if 'S3_decoder.pt' in z.namelist() else 'E4_TEM'))
        folder.mkdir(parents=True,exist_ok=True)
        for name in ['config.json','tem.pt','S3_decoder.pt']:
            if name=='S3_decoder.pt' and not legacy and prefix+name not in z.namelist():continue
            b=z.read(prefix+name)
            if legacy and hashlib.sha256(b).hexdigest()!=expected[name]:raise ValueError('Wrong legacy bundle')
            path=folder/name
            if path.exists() and path.read_bytes()!=b:raise FileExistsError(path)
            if not path.exists():path.write_bytes(b)
        Path('models/tmp').write_text(folder.name)
        os.replace('models/tmp','models/active')
        print('Ready',folder)
