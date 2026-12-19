"""A shared two-arm interface. Only a measured packet reaches each detector."""
import hashlib
import time

import compare
import numpy as np

ARMS = ("direct", "completed")


def digest(data):
    return hashlib.sha256(data).hexdigest()

class Readers:
    """Rank both arms. The historical fixed flag count remains an internal regression control."""
    def __init__(self, private=None):
        if private is not None:raise ValueError("Only physical readers are bundled")
        self.name = "physical"
        self.meta = {"cutoff": compare.CUTOFF, "decision": "strictly greater"}

    def _one(self, z, m, fraction, arm):
        xy, report = compare.infer(z, m, arm == "completed", include_ranking=True)
        return report["ranked"], report["reported"], report["elapsed_ms"], digest(xy.tobytes())

    def pair(self, z, m, fraction, reverse, requested="both"):
        if requested not in (*ARMS, "both"):
            raise ValueError("Unsupported reader")
        arms = ARMS if requested == "both" else (requested,)
        if z.dtype != np.float32 or m.dtype != bool or z.shape != (1024, 1024) or z.shape != m.shape:
            raise ValueError("Invalid measured packet")
        if not (np.isfinite(z[m]).all() and np.isnan(z[~m]).all()):
            raise ValueError("Invalid separation of measured and hidden pixels")
        z.setflags(write=False)
        m.setflags(write=False)
        signature = digest(z[m].tobytes())
        out = {}
        for arm in arms[::-1] if reverse else arms:
            start = time.perf_counter()
            try:
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    if not compare.readout.informative(z[m]):
                        raise ValueError("Insufficient contrast at float32 precision")
                    ranked, count, ms, geom = self._one(z, m, fraction, arm)
                    if ranked.shape != (150, 3) or not np.isfinite(ranked).all():
                        raise ArithmeticError("Ranked list incomplete or non-finite")
                    if not np.all(np.diff(ranked[:, 2]) <= 0) or not 0 <= count <= 150:
                        raise ArithmeticError("Invalid ordering or cutoff")
                    out[arm] = dict(status="issued", flags=count, readout_ms=ms, geometry=geom,
                                    ranked=ranked.tolist(), ranking_sha256=digest(ranked.tobytes()))
            except (ValueError, ArithmeticError, np.linalg.LinAlgError, IndexError) as e:
                out[arm] = dict(status="withheld", reason=str(e), flags=0, ranked=[],
                                geometry=None, readout_ms=1000 * (time.perf_counter() - start))
            out[arm]["attempt_ms"] = 1000 * (time.perf_counter() - start)
            if digest(z[m].tobytes()) != signature:
                raise ArithmeticError("Measured bytes changed")
        if len(out)==2 and all(a["status"] == "issued" for a in out.values()):
            if out["direct"]["geometry"] != out["completed"]["geometry"]:
                raise ArithmeticError("Physical readers registered different sites")
        return out
