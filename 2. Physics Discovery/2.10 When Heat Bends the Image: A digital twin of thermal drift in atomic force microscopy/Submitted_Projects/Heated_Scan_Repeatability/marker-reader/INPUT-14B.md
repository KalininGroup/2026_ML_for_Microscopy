# Study 14B measurement packet

Use [the primary reader](README-14B.md) for a 31 × 31 reference peak on the 14B capped clock. The simulation assumes an isolated Gaussian marker, height 8 nm, standard deviation 65 nm and pitch 22.4 nm along each axis. Positive Z is increasing measured height. Preserve the original raster orientation and unflattened marker heights. The observation model assumes 0.25 nm independent pixel noise before accounting for delayed response and other disturbances.

## The acquisition record

Time zero is the start of heating. The initial eight-second survey precedes it. Choose the actual planned program and the public switch announcement from 116, 144, 168 or 196 s.

| Program | Rise | Hold | Return | Temperature rise |
|---|---:|---:|---:|---:|
| `cool` | 39 s | 54 s | 123 s | 10.10 K |
| `hold` | 71 s | 93 s | 91 s | 11.60 K |
| `ramp` | 107 s | 58 s | 99 s | 10.35 K |

Each in-scan visit covers a complementary set of 31-column reference rows. The warm visit runs in ordinary forward row-major order. The two returns use the row sequences below. On each return, read the first listed row in increasing column order and reverse the X direction on each successive line. Global address is 31 × row + column, with zero-based indices.

~~~text
First return    0  4  8  12  16  20  24  28  30  26  22  18  14  10  6  2
Second return   1  5  9  13  17  21  25  29  27  23  19  15  11   7  3
~~~

The exposure interval starts at 4/961 s. On each in-scan visit the model inserts 10 ms before 200 consecutive samples. Counting from zero within each visit, the delayed intervals precede samples 148–347 on the first return and 133–332 on the second. The largest center-to-center interval is about 14.16233 ms. Each visit pays two extra seconds without increasing marker integration. A uniform, single-pause or end-wait sweep cannot be substituted.

| Visit | Samples | First to last center, s | Release | Sensor history through |
|---|---:|---|---:|---:|
| Warm | 961 | 82.002081–85.997919 | 89 s | Included at first look |
| First, announcement 144 s | 496 | 157.377081–161.437435 | 165 s | 164 s |
| First, other announcements | 496 | 171.627081–175.687435 | 179 s | 178 s |
| Second, any announcement | 465 | 233.129097–237.060419 | 241 s | 240 s |

The first visit follows 62 complete specimen rows, or 50 if the announcement is 144 s. The second follows 107. Within the 128 × 128 specimen raster, each line has 1.05 s of tracing and 0.1375 s of retrace. The complete price includes 16,384 specimen addresses, a 961-address survey, a separate 961-address warm reading and 961 in-scan reference addresses.

## CSV

Create a new directory with an exact clock and blank observations.

~~~sh
python3 . --template record --program cool --announcement 144 --looks 2
~~~

Fill the following four files without changing the units. The generated clock is a comparison aid. Confirm it against actual acquisition timestamps and addresses before using the packet. Unresolved timing mismatch or lost marker contact is reason to decline the result.

| File | Format |
|---|---|
| `scan.json` | Public profile `14B`, program, announced switch, marker pitch and actual whole-second releases |
| `survey.csv` | 31 rows × 31 measured heights in nm. No header. |
| `marker.csv` | Visit ordinal, address, sample-center time in seconds and height in nm. Warm is 0, returns are 1 and 2. Keep chronological order. |
| `sensors.csv` | Integer seconds from zero, then four thermometer channels in K ordered top left, top right, bottom left and bottom right on the holder grid. |

The first-look file ends at the first release. A separate two-look file includes both complete returns. A failed later fit cannot retract a previous warning. Preserve the first report separately because a structural error can invalidate an entire later file.

## NPZ or Python

The eleven fields below are the entire model input. Use finite real arrays with at most 64 bits per numeric value. Keep timestamps as float64. Standard NPZ archives use NPY v1 or v2 members with no pickles. Each file is limited to 1 MiB, and each uncompressed NPZ member to 128 KiB.

M equals 1,457 samples for the first look and 1,922 for both. T equals the release second of the latest included look. Supply temperatures only for seconds 0 through T−1. Use the actual confirmed switch announcement, not a fitted event time.

| Field | Shape or value |
|---|---|
| `profile` | Unicode scalar `14B` |
| `program` | Unicode scalar `cool`, `hold` or `ramp` |
| `announcement_s` | Integer scalar 116, 144, 168 or 196 |
| `pitch_nm` | Real scalar 22.4 |
| `release_s` | [89, 165] or [89, 179] for one look. Append 241 for two looks. |
| `survey_nm` | (31, 31) in spatial order |
| `marker_address` | (M,) integers in acquisition order |
| `marker_time_s` | (M,) observed center times, tolerance 0.5 microsecond for rounding |
| `marker_nm` | (M,) heights in the identical order |
| `sensor_time_s` | (T,) exact integer-second grid |
| `sensor_K` | (T, 4) measured temperatures, same corner order as CSV |

The [Python module](markercheck/study14.py) works with either format. This example checks the first released prefix of the retained recording.

~~~python
from markercheck import Refusal, study14

try:
    study14.schedule("hold", 116, preload=True)
    data = study14.load("examples/H.npz")
    report = study14.advise(study14.prefix(data, 1))
    print(report["status"], report["recommendation"])
    for look in report["looks"]:
        print(look["issue_s"], look["evidence"], look["margin"])
except Refusal as exc:
    print("REFUSED", str(exc))
~~~

For your own input, inspect `study14.packet_grid("hold", 116, looks=1)` for the required shape and order. Replace placeholders with measured arrays and confirm each provided address and time against the instrument log. Call `study14.advise(packet)` directly or use `np.savez_compressed("run.npz", **packet)` and `python3 . run.npz`. The importable API returns a structured refusal on failed analysis. The loader can raise `Refusal` before scoring for invalid files.

Recorded inputs are validated as a file, then the reader passes only the released visits and earlier thermometer values into the numerical routines. The first prefix can be evaluated independently. Optional preload avoids some import and coefficient-loading overhead in a persistent process. No hardware deadline or physical correction is guaranteed.
