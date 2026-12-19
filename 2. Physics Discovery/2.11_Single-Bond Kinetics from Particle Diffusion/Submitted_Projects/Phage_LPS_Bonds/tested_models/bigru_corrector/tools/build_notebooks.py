from pathlib import Path
import sys
import nbformat as nbf
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from comun import ROOT

def notebook(name,cells):
    doc=nbf.v4.new_notebook(cells=[nbf.v4.new_markdown_cell(s) if kind=='md' else nbf.v4.new_code_cell(s) for kind,s in cells],metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3')))
    dest=ROOT/'notebooks'/name;dest.parent.mkdir(exist_ok=True);nbf.validate(doc);nbf.write(doc,dest)

def build():
    notebook('00_control_y_preparacion_local.ipynb',[
      ('md','# Experimento 03: control v5 y corpus listo\nEste notebook muestra la preparación CPU ya ejecutada. No entrena ni abre los archivos de etiquetas reales. El control se evaluó en una rama separada de preparación. Las etiquetas reales no entran al paquete de entrenamiento.'),
      ('code',"from pathlib import Path\nimport json, pandas as pd, numpy as np\nROOT = Path.cwd()\nif not (ROOT/'reports').exists(): ROOT = ROOT.parent\nassert (ROOT/'reports/control_v5.json').exists(), 'Abre desde v6_corrector/notebooks o v6_corrector'\ncontrol=json.loads((ROOT/'reports/control_v5.json').read_text())\npreparation=json.loads((ROOT/'reports/preparation.json').read_text())\ndisplay(pd.DataFrame([{k:v for k,v in s.items() if not isinstance(v,(list,dict))} | {'movie_id':mid} for mid,s in control['movies'].items()]))\nprint('Control:',control['accuracy'],control['mae'])\nprint('Referencia reproducida:',control['reference_reproduced_within_tolerance'])"),
      ('md','## Estado de los datos\nLos dominios de validación tienen semillas distintas y no comparten trayectorias con entrenamiento. Las simulaciones incluyen un grupo compatible con v5 y otro con movimiento integrado y ruido. Son una aproximación, no el simulador oficial.'),
      ('code',"display(pd.DataFrame([preparation]))\ndomains=pd.read_csv(ROOT/'reports/synthetic_domains.csv')\ndisplay(domains.groupby('converged').agg(domains=('positions','size'),positions=('positions','sum')))\nprint('Objetivos reales dentro de prepared/real:',list((ROOT/'prepared/real').rglob('y*')))"),
      ('code',"import matplotlib.pyplot as plt\nfig,ax=plt.subplots(figsize=(8,4))\nfor mid,s in control['movies'].items(): ax.plot(range(1,7),s['recall'],'o-',label=mid)\nax.set(xlabel='Enlaces reales',ylabel='Recall',ylim=(0,1),title='Control v5 reconstruido: desempeño por estado');ax.legend();plt.show()"),
      ('code',"from IPython.display import Image,display\ndisplay(Image(filename=str(ROOT/'reports/exploracion.png')))\ndisplay(pd.read_csv(ROOT/'reports/synthetic_metrics.csv').groupby(['split','matched']).agg(domains=('domain','size'),mean_control_accuracy=('accuracy_v5_synthetic','mean'),positions=('positions','sum')))\nprint('Estas métricas son sintéticas; todavía no se entrenó la red para resultados reales.')"),
      ('md','## Siguiente paso\nSube `artifacts/v6_training_bundle.zip` a Drive y abre el notebook 01 en Colab con GPU. El notebook 02 abrirá el paquete separado `v6_evaluation_only.zip` después de congelar predicciones. No cambies umbrales según los resultados. El README registra las diferencias frente a la propuesta supervisada original.')
    ])
    setup="""from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
import zipfile,sys,hashlib,json,subprocess
BUNDLE=Path('/content/drive/MyDrive/hackaton_v6/v6_training_bundle.zip')
RUN_ID='exp03_v6_synthetic_v1'
assert BUNDLE.exists(), f'Sube el paquete a {BUNDLE}'
h=hashlib.sha256()
with BUNDLE.open('rb') as f:
    for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
LOCAL=Path('/content')/('phage_v6_'+h.hexdigest()[:12])
if not (LOCAL/'manifest.json').exists():
    with zipfile.ZipFile(BUNDLE) as z:
        for item in z.infolist():
            assert (LOCAL/item.filename).resolve().is_relative_to(LOCAL.resolve())
            assert ((item.external_attr>>16)&0o170000)!=0o120000
        z.extractall(LOCAL)
EXPERIMENT=LOCAL/'experiment';PREPARED=LOCAL/'prepared'
subprocess.check_call([sys.executable,'-m','pip','install','-q','numpy>=1.26,<3','pandas>=2.2,<4','scipy>=1.12,<2','numba>=0.61','pyarrow>=15','matplotlib>=3.8'])
sys.path.insert(0,str(EXPERIMENT))
from comun import read,verify_manifest
verify_manifest(LOCAL)
CFG=read(EXPERIMENT/'configs/protocolo.json')
RUN_DIR=Path('/content/drive/MyDrive/hackaton_v6/runs')/RUN_ID
print('Preparado:',PREPARED,'Resultados persistentes:',RUN_DIR)
"""
    notebook('01_entrenamiento_sintetico_colab.ipynb',[
      ('md','# Experimento 03: 27 entrenamientos BiGRU con objetivos sintéticos\nActiva **Entorno de ejecución → Cambiar tipo → T4 GPU**. Solo necesitas el ZIP de entrenamiento. Todos los checkpoints se guardan en Drive por época. Si se desconecta, vuelve a ejecutar con el mismo paquete, entorno y RUN_ID. Código/configuración/datos distintos requieren otro RUN_ID. No se cargan bonds reales.'),
      ('code',setup),
      ('code',"import torch\nassert torch.cuda.is_available(), 'Activa la GPU T4'\nprint(torch.__version__,torch.cuda.get_device_name(0))\nfrom pipeline import guard\nguard(PREPARED,CFG,RUN_DIR)\nprint('Protocolo registrado:',read(EXPERIMENT/'reports/preregistration.json')['commit'])"),
      ('md','## Comparación congelada\n3 variantes × 3 folds sintéticos × 3 semillas. La parada usa accuracy en dominios sintéticos de validación; la evaluación de las películas reales se reserva para el notebook 02. A3 puede conservar la época cero, que reproduce v5. Se informa la mediana del ensemble de probabilidades.'),
      ('code',"from pipeline import run_comparison\ntraining_table=run_comparison(PREPARED,CFG,RUN_DIR)\ndisplay(training_table)\nprint('Predicciones congeladas:',read(RUN_DIR/'predictions_frozen.json')['signature'])"),
      ('code',"from pipeline import package_review\nprint('Paquete de revisión:',package_review(RUN_DIR))\nprint('Continúa con 02_evaluacion_y_modelo_final_colab.ipynb, mismo RUN_ID.')")
    ])
    notebook('02_evaluacion_y_modelo_final_colab.ipynb',[
      ('md','# Evaluación real y decisión predefinida\nEjecuta después del notebook 01. Aquí se abren por primera vez los bonds reales del paquete de evaluación para medir el corrector; no se usan para elegir épocas ni hiperparámetros. Los ejemplos ya influyeron históricamente en el diseño v5: sigue siendo desarrollo.'),
      ('code',setup),
      ('code',"assert (RUN_DIR/'predictions_frozen.json').exists(), 'Primero termina el notebook 01'\nEVALUATION_ZIP=Path('/content/drive/MyDrive/hackaton_v6/v6_evaluation_only.zip')\nassert EVALUATION_ZIP.exists(), 'Sube el ZIP separado de evaluación'\nfrom comun import safe_extract\nEVALUATION=LOCAL/'evaluation_only'\nsafe_extract(EVALUATION_ZIP,EVALUATION)"),
      ('md','## Métricas y C1–C5\nSe compara con score.py oficial, bootstrap emparejado por trayectorias y recall de seis enlaces en cada película. No se cambian umbrales después de verlos.'),
      ('code',"from evaluar import evaluate_run\ndecision,metrics=evaluate_run(RUN_DIR,EVALUATION,CFG)\ndisplay(metrics)\nprint(json.dumps(decision,indent=2,ensure_ascii=False))"),
      ('code',"from IPython.display import Image,display\ndisplay(Image(filename=str(RUN_DIR/'evaluation/comparison.png')))\ndisplay(__import__('pandas').read_csv(RUN_DIR/'evaluation/bootstrap.csv'))\ndisplay(__import__('pandas').read_csv(RUN_DIR/'evaluation/by_state.csv'))"),
      ('md','## Modelos finales solo si se acepta\nLas épocas proceden exclusivamente de las mejores épocas sintéticas. Tres semillas y datos sintéticos combinados. Si se rechaza, no se entrena ni se sustituye v5. El modelo final no tiene prueba independiente.'),
      ('code',"from pipeline import train_final,package_review\nmodels=train_final(PREPARED,CFG,RUN_DIR)\nprint('Modelos finales:',models)\nprint('Descarga para revisar:',package_review(RUN_DIR))"),
      ('md','## Entrega\nLas constantes se conservan byte a byte. Para corregir películas de entrega, sigue `docs/INFERENCIA_Y_ENTREGA.md`: requiere posteriores y JSON completos de parámetros de v5. Test con ruido desconocido queda en v5 mientras no exista una probabilidad de elegibilidad válida ≥0,9. No hay sustitución automática de los ZIP existentes.')
    ])

if __name__=='__main__':build()
