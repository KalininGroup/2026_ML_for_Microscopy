"""Optional stricter rollback after a confirmed stop. No change to acquisition."""

from transfer import DriftGuard


class LastPassGuard(DriftGuard):
    """Remove readings since the last reference check that passed without warning.

    In DriftGuard, last_good is both a scheduling clock and a rollback boundary.
    Leave the clock alone through every warning. Only at the terminal poll do
    we move the rollback boundary back over consecutive warnings. A subsequent
    passing check ends the warning sequence. This cannot diagnose a global
    sample change or restore coverage lost by excluding a larger batch.
    """

    def poll(self, values, roles, used, remaining, read):
        if not super().poll(values, roles, used, remaining, read):
            return False
        self.last_good = next(
            (
                end
                for end, _, delta in reversed(self.checks[:-1])
                if delta >= self.warn_drop
            ),
            roles.count("seed"),
        )
        return True
