"""Optional table regeneration using NumPy and h5py. No vendor or new measurements."""
import sys,tempfile
from pathlib import Path
from judge import ROOT,SLOTS,header,read
from tables import write_table

if __name__=='__main__':
    folder=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT/'records'
    lock,model=header()
    with tempfile.TemporaryDirectory() as tmp:
        fields={s:write_table(Path(tmp)/(s+'.h5'),model[s]) for s in SLOTS}
    assert fields==read(folder/'inputs.json')
    print('All five table digests, knot, slope and range checks agree.')
