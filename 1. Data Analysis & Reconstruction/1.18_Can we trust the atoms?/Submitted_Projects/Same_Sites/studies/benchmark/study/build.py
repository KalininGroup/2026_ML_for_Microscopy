from pathlib import Path
import json
root=Path(__file__).parent.resolve()
body=(root/'template.html').read_text(encoding='utf8')
for slot,name in [('HEAD','intro.txt'),('REPORT','findings.html'),('DATA','frames-view.json')]:
 body=body.replace('@@'+slot+'@@',(root/name).read_text(encoding='utf8'))
import base64
body=body.replace('@@CURVE@@','data:image/png;base64,'+base64.b64encode((root/'coverage.png').read_bytes()).decode())
assert '@@'not in body
(root/'Open.html').write_text(body,encoding='utf8')
