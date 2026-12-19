"""Offline check for the stored notebook and its embedded aggregate figures. No kernel required."""
import base64,hashlib,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def digest(b):return hashlib.sha256(b).hexdigest()

def main():
    if not __debug__:raise RuntimeError('Keep assertions enabled.')
    record=json.loads((ROOT/'tests/notebook.json').read_bytes())['kernel_result']
    notebook=(ROOT/'geometry.ipynb').read_bytes()
    assert digest(notebook)==record['executed_hash'],'Use the original saved notebook for this test.'
    doc=json.loads(notebook)
    count=0;items=0;pngs=[];text=[]
    for cell in doc['cells']:
        if cell['cell_type']!='code':continue
        count+=1
        compile(''.join(cell['source']),cell['id'],'exec')
        assert cell['execution_count']==count and cell['outputs']
        for o in cell['outputs']:
            items+=1
            assert o['output_type'] in ('stream','display_data')
            if 'image/png' in o.get('data',{}):pngs.append(digest(base64.b64decode(o['data']['image/png'])))
            if o['output_type']=='stream':
                assert o['name']=='stdout'
                text.append(''.join(o['text']))
        cell.update(outputs=[],execution_count=None)
    inputs=(json.dumps(doc,ensure_ascii=False,indent=1)+'\n').encode()
    assert digest(inputs)==record['input_hash'],'Changed contents beyond the execution outputs.'
    assert count==record['executed_cells'] and items==record['output_records']
    assert pngs==[digest((ROOT/'science'/'figures'/p).read_bytes()) for p in ('paired63.png','reliability63.png')]
    visible='\n'.join(text)
    for token in ['0.964122','0.963982','22,886','1,891','26 / 63','0.979419','0.962669',
                  'covers False','within 10 µm False','conditional_bound']:
        assert token in visible,'Missing result '+token
    dry=subprocess.run([sys.executable,'-IBS',str(ROOT/'run_notebook.py')],capture_output=True,text=True,timeout=20)
    assert dry.returncode==2 and 'requirements-notebook.txt' in dry.stderr and 'Traceback' not in dry.stderr
    print('A missing notebook runtime gives an actionable refusal.')
    print('Verified the saved source, nine cell executions, two figure identities and failure examples.')

if __name__=='__main__':main()
