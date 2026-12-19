"""Keep going when the server drops out.

WHY: live sandbox runs kept hitting "server busy" (503) for minutes and requests that never got a reply. The
instrument client now resends single requests through 429/503 until its deadline (Instrument.retry_until_s), but an
error that does get through (a lost reply to `act`, or a session restored in an older state) used to end the whole
align or locate stage. This module repeats the whole step instead.

HOW TO USE: wrap a complete step, "set the view AND read it", not only the read:

    img, ro = keep_trying(lambda: look(inst, x, y), "stage map")

After an outage the server may restore the session in an older state, so the settings must be sent again.
Only wrap steps that are safe to repeat. NEVER wrap submit (one attempt!) or button presses.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from microscopy import config, trace


def is_outage(e: Exception) -> bool:
    """True for "try again later": 429 rate limit, 503 busy, or no reply in time. Anything else is a real error."""
    if getattr(e, "status", None) in (429, 503):
        return getattr(e, "code", None) != "session_limit"  # waiting does not free a session
    # httpx timeouts, matched by name so that this module needs no network library
    return isinstance(e, TimeoutError) or any(c.__name__ == "TimeoutException" for c in type(e).__mro__)


def keep_trying[T](step: Callable[[], T], what: str) -> T:
    """Run `step`, repeating it through outages for up to OUTAGE_PATIENCE_S. Real errors are raised at once."""
    deadline = time.monotonic() + config.OUTAGE_PATIENCE_S
    while True:
        try:
            return step()
        except Exception as e:
            if not is_outage(e) or time.monotonic() >= deadline:
                raise
            trace.emit("instrument", "outage", params={"step": what, "error": type(e).__name__},
                       why=f"no answer from the server during {what}: repeating that step")
            time.sleep(getattr(e, "retry_after", None) or config.OUTAGE_PAUSE_S)
