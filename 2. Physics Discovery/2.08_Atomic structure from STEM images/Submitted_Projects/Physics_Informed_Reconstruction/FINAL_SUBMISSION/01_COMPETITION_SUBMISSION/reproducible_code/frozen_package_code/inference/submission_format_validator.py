"""Validate a public AtomBench benchmark file or provisional predictions-only adapter."""
from pymatgen.core import Structure,Element
import numpy as np,csv,io,zipfile,sys
def encode(s):
 return s.to(fmt='poscar').strip().replace('\n',r'\n')
def decode(x):
 text=x.replace(r'\n','\n')
 s=Structure.from_str(text,fmt='cif' if text.lstrip().startswith('data_') else 'poscar')
 assert len(s) and s.is_ordered and all(isinstance(i.specie,Element) for i in s)
 assert np.isfinite(s.lattice.matrix).all() and np.linalg.det(s.lattice.matrix)>1e-8
 assert np.isfinite(s.frac_coords).all() and np.all((s.frac_coords>=0)&(s.frac_coords<1))
 assert all(0<j<180 for j in s.lattice.angles)
 return s
def validate(file,expected=None):
 if str(file).endswith('.zip'):
  with zipfile.ZipFile(file) as z:
   assert len(z.namelist())==1 and z.namelist()[0].endswith('.csv')
   data=z.read(z.namelist()[0]).decode('utf-8-sig')
 else:data=open(file,encoding='utf-8-sig').read()
 r=csv.DictReader(io.StringIO(data));assert r.fieldnames in [['id','prediction'],['id','target','prediction']]
 ids=set()
 for row in r:
  assert None not in row and row['id'].strip() and row['id'] not in ids;ids.add(row['id'])
  for name in r.fieldnames[1:]:decode(row[name])
 assert ids and (expected is None or ids==set(expected));return len(ids)
if __name__=='__main__':print(validate(sys.argv[1]))
