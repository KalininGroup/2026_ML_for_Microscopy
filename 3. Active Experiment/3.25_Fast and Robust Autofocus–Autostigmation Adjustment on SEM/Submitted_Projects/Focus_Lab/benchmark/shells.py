"""Evaluate the start-shell explanation on completed traces. Descriptive only."""
from pathlib import Path
import csv
from collections import Counter
p=Path(__file__).resolve().parent
def read(f):
 with f.open(newline='',encoding='utf-8-sig') as file:return list(csv.DictReader(file))
def generate():
 records=[]
 allrows=read(p/'checks/sem_starts.csv')
 for name in ['all']+sorted(set(t['field'] for t in allrows)):
  for k in ['inside','shell']:
   rows=[t for t in allrows if (name=='all' or t['field']==name) and (max(abs(int(y)) for y in t['start'].split())==3)==(k=='shell')]
   assert len(rows)==(8 if name=='all' else 1)*(218 if k=='shell' else 125)
   fields={q:sum(int(r[q]) for r in rows) for q in ['gap','block3','block4','correct3','correct4','wrong3','wrong4','rev3','rev4']}
   records.append(dict(field=name,start=k,n=len(rows),gap_pp=fields['gap']*100/len(rows),**fields))
 assert sum(r['gap'] for r in records[:2])==205
 with (p/'checks/shell.csv').open('w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
 print(records[:2])
if __name__=='__main__':generate()
