# Guard a step-based SEM simulator

`Bounds` checks proposed moves against a known rectangular grid. Coordinates are integers in focus, stigmator X, stigmator Y order. Bring your own controller and simulator. The module requires only Python 3.11 or newer.

```python
from limit_guard import Bounds

box = Bounds((-3, -3, -3), (3, 1, 3))
def request(current, step):
    return tuple(a + b for a, b in zip(current, step))

send = box.wrap(request, outside="clip")
assert send((0, 0, 0), (0, 2, 0)) == (0, 1, 0)
```

The default is to reject an invalid proposal. `outside="skip"` returns None without invoking the callback. `outside="clip"` shortens movement to the supplied limits. Clipping can leave a zero move. With relative commands, `box.step(position, delta)` returns a permitted delta. With absolute coordinates, use `box.resolve(point)`. The caller must pass the latest actual position, keep the controller state synchronized with the applied movement and decide what to do when a clipped move has zero length. No retry loop is implicit.

For the study policy, `run_search(acquire, score, limits, correction=..., steps=(1,), cap=25)` calls a measurement callback on requested grid indices relative to the starting point. The score is a scalar to maximize. Give a correction function two acquired focus measurements and return one integer movement. Omit the correction to use classical search. Missing probe pairs and invalid search neighbors are skipped. Learned destinations are clipped. Repeated acquisitions, the starting image and the physical return all cost a request. The result gives actual requests, operations, final position, total grid travel and stop reason. Use `limits=None` only for an unguarded offline replay, where leaving the box raises IndexError. No live instrument connection or hardware safety certification is provided.

## Verification

An invalid score (including NaN or infinity) yields `measurement_failure` at the attempted position. The attempt costs one request. No subsequent return or retry is issued. Check the reason before accepting a position. Callback exceptions propagate to the caller. The only exception is an out-of-grid IndexError on a subsequent unguarded offline acquisition, which signals an exit. A clipped zero step is a limit event. It gives no evidence that the image is in focus.

Run from the repository root with NumPy installed.

```sh
python -B -m unittest limit_guard.test_guard
python -I -B limit_guard/replay_check.py
```

The second command checks the archived one-wall comparisons including charged, failed attempts. It compares all final positions, costs, visits, travel and reasons against the archived receipts. `commands.npz` holds the correction vectors refit from the existing six-date training sets. The replay adapter looks them up only after observing both required probes. It is an offline convenience for the recorded features. A new volume needs a new feature pipeline and validation.

An interior equivalence test applies when all requests are legal. Starting in the interior does not guarantee that the rest of the trajectory stays there. The regression checks cover fixed analytic cases. The guard can change the trajectory and can lower accuracy. In the archived known-limit comparison, 33.53 vs 51.66 grid steps compares the guarded hybrid to tuned search. Mean charged requests were 18.26 vs 18.19 at the same cap. Travel combines different physical axes. This does not measure stage time, dose or wear. See [the recorded study](../diagnostics/Window%20325/README.md).

The new RL bridge adapts the step interface, with a different rule for an entirely blocked move. Its outcomes must be evaluated separately.


## Historical replay and current behavior

The default search stops the correction phase after full clipping, skips an immediately repeated landing and returns invalid_correction with the charged path when the correction vector is malformed. Callback exceptions still propagate. The replay checker explicitly selects archived=True to preserve the original landing and probe charges. The published recovery and travel numbers describe the archived version only. The probe-only control always pays for both rounds when possible, while the hybrid may stop early. They share a cap, not an actual cost. No new performance claim follows from the wrapper changes.
