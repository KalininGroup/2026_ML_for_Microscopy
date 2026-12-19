from pathlib import Path
import cascade_hunters as ch
from cascade_hunters.baseline import Baseline
import csv,sys
def main(output):
 model=Baseline()
 ids=ch.pseudo_ids('audit')
 assert len(ids)==1032
 with Path(output).open('w',newline='') as f:
  writer=csv.writer(f);writer.writerow(['id','theta','eps','w0w1'])
  for item in ids:
   x=ch.load_pseudo(item,'audit')
   pred=model.predict(x['didv'],x['gate'])
   writer.writerow([item,*(pred[k] for k in ['theta','eps','w0w1'])])
if __name__=='__main__':main(sys.argv[1])
