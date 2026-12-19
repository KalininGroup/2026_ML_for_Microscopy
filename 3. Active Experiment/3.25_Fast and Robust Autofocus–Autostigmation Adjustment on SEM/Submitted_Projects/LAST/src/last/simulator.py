"""Simulator rendering memoization, independent of the acquisition ledger."""

from collections import OrderedDict

from sem_fastgym.simulator import SEMSimulator


class CachedRaw(SEMSimulator):
    """Memoize deterministic simulator rendering, preserving each logical raw scan."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._frames = OrderedDict()

    def _render_at(self, offset):
        key = (self.volume_id, tuple(offset))
        if key not in self._frames:
            self._frames[key] = super()._render_at(offset)
            if len(self._frames) > 1400:
                self._frames.popitem(last=False)
        else:
            self._frames.move_to_end(key)
        return self._frames[key]
