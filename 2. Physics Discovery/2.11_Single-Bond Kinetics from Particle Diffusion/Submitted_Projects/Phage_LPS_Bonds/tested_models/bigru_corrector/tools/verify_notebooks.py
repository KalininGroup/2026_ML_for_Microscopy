"""Ejecuta notebook local real y notebooks Colab con un fixture CPU diminuto.

La adaptación sustituye exclusivamente Drive/GPU y las llamadas por sus modos
técnicos; nunca se presentan sus resultados como entrenamiento real.
"""
from pathlib import Path
import os
import sys
import nbformat
from nbclient import NotebookClient
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from comun import ROOT,write

def execute(doc,path,cwd):
    client=NotebookClient(doc,timeout=300,kernel_name='python3',resources={'metadata':{'path':str(cwd)}})
    client.execute();nbformat.write(doc,path)
    return dict(file=str(path.relative_to(ROOT)),code_cells=sum(c.cell_type=='code' for c in doc.cells),errors=sum(o.output_type=='error' for c in doc.cells if c.cell_type=='code' for o in c.get('outputs',[])))

def verify():
    report=ROOT/'reports/technical';report.mkdir(parents=True,exist_ok=True);results=[]
    local=ROOT/'notebooks/00_control_y_preparacion_local.ipynb'
    results.append(execute(nbformat.read(local,as_version=4),local,ROOT))
    setup=f'''from pathlib import Path
import sys,json,torch
torch.set_num_threads(1)
EXPERIMENT=Path({str(ROOT)!r});sys.path.insert(0,str(EXPERIMENT));sys.path.insert(0,str(EXPERIMENT/'tests'))
from test_experiment import make_fixture
BASE=EXPERIMENT/'reports/technical/fixture'
BASE.mkdir(parents=True,exist_ok=True)
CFG,PREPARED,EVALUATION=make_fixture(BASE)
RUN_DIR=BASE/'run'
from comun import read,fingerprint
import pipeline
original_read=pipeline.read
pipeline.read=lambda p: dict(protocol_sha256=fingerprint(CFG),commit='TECHNICAL_FIXTURE') if Path(p).name=='preregistration.json' else original_read(p)
print('PRUEBA TECNICA: CPU, datos diminutos sintéticos. No es entrenamiento real.')
'''
    for name in ['01_entrenamiento_sintetico_colab.ipynb','02_evaluacion_y_modelo_final_colab.ipynb']:
        doc=nbformat.read(ROOT/'notebooks'/name,as_version=4)
        code_cells=[c for c in doc.cells if c.cell_type=='code'];code_cells[0].source=setup
        for c in code_cells[1:]:
            if 'assert torch.cuda.is_available()' in c.source:c.source="from pipeline import guard\nguard(PREPARED,CFG,RUN_DIR,technical=True)\nprint('GPU omitida solo en fixture técnico')"
            if 'EVALUATION_ZIP=' in c.source:c.source="assert (RUN_DIR/'predictions_frozen.json').exists()\nprint('Evaluación de fixture separada:',EVALUATION)"
            c.source=c.source.replace('run_comparison(PREPARED,CFG,RUN_DIR)','run_comparison(PREPARED,CFG,RUN_DIR,technical=True)').replace('train_final(PREPARED,CFG,RUN_DIR)','train_final(PREPARED,CFG,RUN_DIR,technical=True)')
        doc.cells.insert(0,nbformat.v4.new_markdown_cell('**PRUEBA TÉCNICA CPU CON FIXTURE. No representa resultados reales del experimento.**'))
        results.append(execute(doc,report/name,ROOT))
    write(ROOT/'reports/notebooks_verified.json',dict(results=results,gpu_training_executed=False))
    return results

if __name__=='__main__':print(verify())
