# Supplying observed prefixes

The [operator guide](README.md) covers the marker, thermal model, schedule and interpretation. This document covers the importable API. No command here acquires a measurement.

## Read a local packet

The Python interface accepts the same CSV folder or NPZ as the command line. Use `load` before passing untrusted or incomplete acquisition data to the evaluator. An invalid packet raises `Refusal` when read. The evaluator returns a structured `REFUSED` status on invalid input or a failed fit. Preserve the status in any downstream display.

~~~python
from markercheck import load, advise, Refusal

try:
    packet = load("examples/C.npz")
except Refusal as exc:
    print("REFUSED", str(exc))
else:
    report = advise(packet)
    print(report["calibration"], report["status"])
    print(report["recommendation"])
    for look in report["looks"]:
        print(look["issue_s"], look["evidence"], look["crossed"])
~~~

### Use only the first return

For retrospective inspection, `prefix` makes a detached copy ending at a specified release. A reader receiving new data can supply the first packet directly. It never has to wait for the second return. The loader checks the structural integrity of the entire supplied archive, so a malformed later packet should not replace a report saved at an earlier release.

~~~python
from markercheck import load, prefix, advise

packet = load("examples/B.npz")
first = prefix(packet, 1)
first_report = advise(first)
assert len(first_report["looks"]) == 1
assert first_report["looks"][0]["last_sensor_s"] == 177
~~~

### Build a packet without CSV conversion

Generate the public sampling grid and compare its addresses, releases and time basis against your acquisition log. The three measurement arrays begin with NaN placeholders. Supply the original acquired heights in order, with no sorting of marker samples. An actual instrument log should supply its own observed addresses and timestamps so the reader can detect discrepancies.

~~~python
import numpy as np
from markercheck import packet_grid, advise

def evaluate_first(survey_nm, heights_nm, address, samples_s, releases_s,
                   thermometer_s, thermometer_K):
    packet = packet_grid("12B", "ramp", 168, looks=1)
    packet.update(survey_nm=survey_nm, marker_nm=heights_nm,
                  marker_address=address, marker_time_s=samples_s,
                  release_s=releases_s, sensor_time_s=thermometer_s,
                  sensor_K=thermometer_K)
    return advise(packet)
~~~

Use `np.savez_compressed("my-scan.npz", **packet)` to save these fields, or `write_csv(new_folder, packet)` from the package to write a new CSV set. Program and announcement are the public heater settings. Replace the illustrated values with the correct scheduled settings.

## NPZ and mapping schema

Use exactly the following keys. T denotes the release second of the last available visit and M the cumulative number of warm and in-scan marker samples. M is either 1,457 or 1,922. All arrays are numeric and finite except for the two string scalars. Standard NPZ files use NPY header version 1 or 2, with no pickles. Files are limited to 1 MiB. Each uncompressed NPZ member is limited to 128 KiB.

| Key | Type and shape | Convention |
|---|---|---|
| `profile` | Unicode scalar | Frozen protocol identifier, e.g. `12B` |
| `program` | Unicode scalar | `cool`, `hold` or `ramp` |
| `announcement_s` | Integer scalar | Announced heater switch on the public clock |
| `pitch_nm` | Real scalar | 22.4 nm in both directions |
| `release_s` | Real vector of length 2 or 3 | Actual whole-second result releases in order, starting with warm |
| `survey_nm` | Real (31, 31) | Preheating marker heights, row-major |
| `marker_address` | Integer (M,) | Global marker addresses, 0–960, ordered by sample time |
| `marker_time_s` | Real (M,) | Measured pixel-center times in seconds from heating start |
| `marker_nm` | Real (M,) | One marker height per chronological address |
| `sensor_time_s` | Real (T,) | Whole seconds 0 through T−1 |
| `sensor_K` | Real (T, 4) | Four temperature channels in K in the documented corner order |

Use float64 when exporting timestamps. The reader allows at most 0.5 microsecond absolute difference from the exact acquisition clock, to permit decimal rounding. It uses the exact model timestamps after validation. Do not replace missing readings, pad the last look, include observations at or beyond the requested release, or infer an acquisition order from a completed image.

## Processing boundary

Every call creates a new ledger. The survey is fit once. The current visit is fit only after the preceding accepted visits. A single alarm uses its original released prefix, and later evidence cannot retract that crossing. The predictor receives a read-only copy of sensor readings through T−1. Extending the final observed value to the fixed model array length supplies no new measurement. Only the released prefix enters thermal conditioning. Failed local fits, absent independent timing information and unsupported schedules are reasons to decline a score.

A batch replay validates the packet as a whole, then reproduces each decision in order. Future arrays never enter its earlier numerical routine. Case, family, motion direction, fault labels, clean paired readings and fault onset are not inputs. The loader cannot verify the provenance of an instrument file or independently guarantee that its metadata reflect how it was collected.

## Startup and timing

The CLI requests single-threaded numerical libraries. Existing Python processes inherit their own library settings. In a long-lived process, preload the saved calibration and imports once before scoring the matching schedule.

~~~python
from markercheck import prepare
planned = prepare("12B", "ramp", 168)
print(planned["visits"])
~~~

The 0.10-second issue allowance belongs to the simulation. Python startup, disk access, real sensor delays and independent operator checks can take longer. Keep the actual acquisition timestamps and check overhead on your system before interpreting available time. This reader does not connect to hardware.
