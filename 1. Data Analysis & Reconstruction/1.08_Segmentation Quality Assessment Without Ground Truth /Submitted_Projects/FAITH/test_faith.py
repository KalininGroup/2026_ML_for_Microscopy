import csv,json,tempfile,unittest,subprocess,sys
from pathlib import Path
import numpy as np

class FaithTest(unittest.TestCase):
    def test_unseen_names_and_abstention(self):
        for ndim in (2,3):
            with self.subTest(ndim=ndim), tempfile.TemporaryDirectory() as d:
                d=Path(d)
                shape=(32,)*ndim
                good=np.zeros(shape,dtype=np.uint8)
                good[(slice(9,24),)*ndim]=1
                raw=good.astype(np.float32)*130
                bad=np.roll(good,4,axis=-1)
                for name,array in (("unknown",raw),("close",good),("shifted",bad),("empty",good*0)):
                    np.save(d/(name+".npy"),array)
                cmd=[sys.executable,str(Path(__file__).with_name("faith.py")),str(d/"unknown.npy"),"--out",str(d/"audit")]
                for name in ("close","shifted","empty"):cmd.extend(("--mask",str(d/(name+".npy"))))
                subprocess.check_output(cmd)
                run=json.loads((d/"audit/audit.json").read_text())
                self.assertEqual(run["unscorable"],["empty.npy"])
                with (d/"audit/ranking.csv").open() as f:
                    r=csv.DictReader(f); self.assertEqual(r.fieldnames,["file"])
                    self.assertEqual([row["file"] for row in r],["close.npy","shifted.npy"])

if __name__=="__main__":unittest.main()

