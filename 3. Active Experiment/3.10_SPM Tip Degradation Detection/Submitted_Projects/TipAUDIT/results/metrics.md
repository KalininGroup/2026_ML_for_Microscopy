# Metrics

Produced by `.\py.cmd evaluate.py`. Latency is in scan lines after the true onset; a premature or missed alarm costs `1024 - onset`. Lower is better.

`bound_first_visible_line` is not a detector. It is computed from the labels and shows the best any detector could do.

False alarms are counted on clean scans. The limit is 5 %: 1 of the 30 clean train scans, or 2 of the 40 clean public scans. Validation has only 10 clean scans, so a single false alarm there already reads as 10 %.

Type macro-F1 is over the 5 classes (clean = no alarm). Radius RMSE is the official one: classes 1-2 only, lines from the true onset to the end; a detector without a radius output is scored with the nominal 2 nm, as in the organizers' score.py. ms per line includes the one-off reconstruction after the last line.

### Validation (50 scans), tau set on train only - the honest number

| Detector | tau | False alarms (clean) | Valid / premature / missed | Latency mean | Latency median | Median by class (blunt / fracture / double / debris) | Type macro-F1 | Radius RMSE nm | ms per line |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bound_first_visible_line | 0.500 | 0 of 10 | 39 / 0 / 1 | 22.0 | 0.0 | 18 / 0 / 0 / 0 | 0.98 | n/a | n/a |
| do_nothing | 0.000 | 0 of 10 | 0 / 0 / 40 | 429.2 | 384.0 | 384 / 307 / 448 / 396 | 0.07 | 16.9 | 0.03 |
| always_at_512 | n/a | 0 of 10 | 0 / 0 / 40 | 429.2 | 384.0 | 384 / 307 / 448 / 396 | 0.07 | 16.9 | 0.03 |
| trace_retrace | 0.763 | 0 of 10 | 5 / 1 / 34 | 343.9 | 304.5 | 296 / 221 / 448 / 313 | 0.12 | 16.9 | 0.32 |
| sharpness | 0.547 | 5 of 10 | 9 / 5 / 26 | 308.0 | 277.0 | 203 / 262 / 354 / 275 | 0.12 | 16.9 | 0.40 |
| line_change | 0.560 | 1 of 10 | 2 / 3 / 35 | 409.1 | 357.5 | 384 / 307 / 354 / 396 | 0.12 | 16.9 | 0.32 |
| organizer_baseline | 0.500 | 1 of 10 | 16 / 1 / 23 | 283.2 | 184.0 | 144 / 197 / 448 / 132 | 0.25 | 11.4 | 11.45 |
| spike | 0.529 | 1 of 10 | 20 / 1 / 19 | 223.8 | 65.0 | 384 / 1 / 200 / 1 | 0.09 | 16.9 | 0.26 |
| cnn | 0.806 | 0 of 10 | 30 / 0 / 10 | 130.5 | 51.0 | 68 / 16 / 266 / 4 | 0.49 | 16.9 | 2.65 |
| combined | 0.500 | 1 of 10 | 33 / 1 / 6 | 112.7 | 2.5 | 88 / 1 / 2 / 1 | 0.78 | 11.6 | 12.49 |

### Validation (50 scans), official tau from all 40 public clean scans

| Detector | tau | False alarms (clean) | Valid / premature / missed | Latency mean | Latency median | Median by class (blunt / fracture / double / debris) | Type macro-F1 | Radius RMSE nm | ms per line |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bound_first_visible_line | 0.500 | 0 of 10 | 39 / 0 / 1 | 22.0 | 0.0 | 18 / 0 / 0 / 0 | 0.98 | n/a | n/a |
| do_nothing | 0.000 | 0 of 10 | 0 / 0 / 40 | 429.2 | 384.0 | 384 / 307 / 448 / 396 | 0.07 | 16.9 | 0.03 |
| always_at_512 | n/a | 0 of 10 | 0 / 0 / 40 | 429.2 | 384.0 | 384 / 307 / 448 / 396 | 0.07 | 16.9 | 0.03 |
| trace_retrace | 0.725 | 0 of 10 | 5 / 1 / 34 | 343.9 | 304.5 | 296 / 221 / 448 / 313 | 0.12 | 16.9 | 0.32 |
| sharpness | 0.607 | 1 of 10 | 7 / 4 / 29 | 329.1 | 290.5 | 296 / 262 / 354 / 275 | 0.15 | 16.9 | 0.40 |
| line_change | 0.560 | 1 of 10 | 2 / 3 / 35 | 409.1 | 357.5 | 384 / 307 / 354 / 396 | 0.12 | 16.9 | 0.32 |
| organizer_baseline | 0.500 | 1 of 10 | 16 / 1 / 23 | 283.2 | 184.0 | 144 / 197 / 448 / 132 | 0.25 | 11.4 | 11.45 |
| spike | 0.529 | 1 of 10 | 20 / 1 / 19 | 223.8 | 65.0 | 384 / 1 / 200 / 1 | 0.09 | 16.9 | 0.26 |
| cnn | 0.801 | 0 of 10 | 31 / 0 / 9 | 122.0 | 33.5 | 68 / 15 / 187 / 4 | 0.51 | 16.9 | 2.65 |
| combined | 0.500 | 1 of 10 | 33 / 1 / 6 | 112.7 | 2.5 | 88 / 1 / 2 / 1 | 0.78 | 11.6 | 12.49 |

### Train (150 scans), tau set on train

| Detector | tau | False alarms (clean) | Valid / premature / missed | Latency mean | Latency median | Median by class (blunt / fracture / double / debris) | Type macro-F1 | Radius RMSE nm | ms per line |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bound_first_visible_line | 0.500 | 0 of 30 | 116 / 0 / 4 | 18.6 | 0.0 | 7 / 0 / 0 / 0 | 0.97 | n/a | n/a |
| do_nothing | 0.000 | 0 of 30 | 0 / 0 / 120 | 489.5 | 462.5 | 569 / 396 / 510 / 479 | 0.07 | 18.5 | 0.03 |
| always_at_512 | n/a | 0 of 30 | 0 / 0 / 120 | 489.5 | 462.5 | 569 / 396 / 510 / 479 | 0.07 | 18.5 | 0.03 |
| trace_retrace | 0.763 | 1 of 30 | 10 / 2 / 108 | 450.6 | 436.5 | 489 / 362 / 451 / 479 | 0.10 | 18.5 | 0.32 |
| sharpness | 0.547 | 1 of 30 | 15 / 20 / 85 | 426.3 | 401.0 | 347 / 386 / 451 / 402 | 0.14 | 18.5 | 0.40 |
| line_change | 0.560 | 1 of 30 | 7 / 15 / 98 | 461.7 | 436.5 | 347 / 374 / 500 / 479 | 0.14 | 18.5 | 0.32 |
| organizer_baseline | 0.500 | 1 of 30 | 49 / 12 / 59 | 323.8 | 238.0 | 146 / 231 / 510 / 136 | 0.29 | 10.2 | 11.45 |
| spike | 0.529 | 1 of 30 | 62 / 1 / 57 | 237.5 | 1.0 | 569 / 1 / 238 / 1 | 0.10 | 18.5 | 0.26 |
| cnn | 0.806 | 1 of 30 | 93 / 5 / 22 | 150.2 | 26.5 | 72 / 14 / 276 / 2 | 0.48 | 18.5 | 2.65 |
| combined | 0.500 | 1 of 30 | 96 / 3 / 21 | 116.0 | 1.5 | 62 / 1 / 168 / 1 | 0.73 | 9.4 | 12.49 |
