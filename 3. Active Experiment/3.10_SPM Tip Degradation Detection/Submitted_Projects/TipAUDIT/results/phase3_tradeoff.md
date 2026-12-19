# Phase 3 - latency versus false alarms

Threshold set on the clean TRAINING scans so that k of them alarm; latency measured on the 40 damaged VALIDATION scans. The official limit is 5 % (k = 1 of 30).

| Detector | Clean training scans allowed to alarm | tau | Clean validation scans alarming | Valid / premature / missed (val) | Latency mean (val) | Latency median (val) |
| --- | --- | --- | --- | --- | --- | --- |
| Organizers' baseline | 0 of 30 | 0.5448 | 1 of 10 | 15 / 1 / 24 | 286.1 | 209.0 |
| Organizers' baseline | 1 of 30 | 0.5000 | 1 of 10 | 16 / 1 / 23 | 283.2 | 184.0 |
| Organizers' baseline | 2 of 30 | 0.4865 | 1 of 10 | 17 / 1 / 22 | 278.3 | 176.5 |
| Organizers' baseline | 3 of 30 | 0.4819 | 1 of 10 | 17 / 1 / 22 | 278.1 | 176.5 |
| Organizers' baseline | 4 of 30 | 0.4754 | 1 of 10 | 17 / 1 / 22 | 277.8 | 176.5 |
| Organizers' baseline | 5 of 30 | 0.4471 | 1 of 10 | 17 / 1 / 22 | 277.3 | 176.5 |
| Organizers' baseline | 6 of 30 | 0.3179 | 2 of 10 | 20 / 7 / 13 | 259.9 | 174.5 |
| Organizers' baseline | 7 of 30 | 0.3030 | 2 of 10 | 20 / 7 / 13 | 255.6 | 170.5 |
| Organizers' baseline | 8 of 30 | 0.3004 | 2 of 10 | 20 / 7 / 13 | 255.4 | 170.5 |
| Spike alarm only | 0 of 30 | 0.7616 | 0 of 10 | 13 / 0 / 27 | 277.9 | 220.5 |
| Spike alarm only | 1 of 30 | 0.5293 | 1 of 10 | 20 / 1 / 19 | 223.8 | 65.0 |
| Spike alarm only | 2 of 30 | 0.3495 | 1 of 10 | 21 / 3 / 16 | 213.8 | 1.0 |
| Spike alarm only | 3 of 30 | 0.3410 | 1 of 10 | 21 / 3 / 16 | 213.8 | 1.0 |
| Spike alarm only | 4 of 30 | 0.3292 | 2 of 10 | 21 / 4 / 15 | 213.8 | 1.0 |
| Spike alarm only | 5 of 30 | 0.3095 | 2 of 10 | 20 / 5 / 15 | 226.6 | 65.0 |
| Spike alarm only | 6 of 30 | 0.2620 | 2 of 10 | 18 / 11 / 11 | 233.2 | 140.0 |
| Spike alarm only | 7 of 30 | 0.2591 | 2 of 10 | 18 / 11 / 11 | 233.2 | 140.0 |
| Spike alarm only | 8 of 30 | 0.2432 | 2 of 10 | 17 / 13 / 10 | 239.9 | 167.5 |
| Network only | 0 of 30 | 0.9181 | 0 of 10 | 19 / 0 / 21 | 228.2 | 179.5 |
| Network only | 1 of 30 | 0.8057 | 0 of 10 | 30 / 0 / 10 | 130.5 | 51.0 |
| Network only | 2 of 30 | 0.8007 | 0 of 10 | 31 / 0 / 9 | 122.0 | 33.5 |
| Network only | 3 of 30 | 0.8004 | 0 of 10 | 31 / 0 / 9 | 122.0 | 33.5 |
| Network only | 4 of 30 | 0.7641 | 0 of 10 | 30 / 2 / 8 | 144.2 | 43.0 |
| Network only | 5 of 30 | 0.7475 | 1 of 10 | 31 / 2 / 7 | 127.7 | 34.5 |
| Network only | 6 of 30 | 0.7436 | 1 of 10 | 31 / 2 / 7 | 127.4 | 34.5 |
| Network only | 7 of 30 | 0.7242 | 1 of 10 | 31 / 2 / 7 | 125.9 | 33.5 |
| Network only | 8 of 30 | 0.7161 | 1 of 10 | 31 / 2 / 7 | 125.4 | 33.5 |
| Combined (ours) | 0 of 30 | 0.7396 | 0 of 10 | 21 / 0 / 19 | 219.3 | 104.0 |
| Combined (ours) | 1 of 30 | 0.5000 | 1 of 10 | 33 / 1 / 6 | 112.7 | 2.5 |
| Combined (ours) | 2 of 30 | 0.5000 | 1 of 10 | 33 / 1 / 6 | 112.7 | 2.5 |
| Combined (ours) | 3 of 30 | 0.4687 | 2 of 10 | 33 / 1 / 6 | 108.9 | 2.5 |
| Combined (ours) | 4 of 30 | 0.4205 | 2 of 10 | 34 / 2 / 4 | 100.6 | 4.0 |
| Combined (ours) | 5 of 30 | 0.4165 | 2 of 10 | 34 / 2 / 4 | 97.7 | 4.0 |
| Combined (ours) | 6 of 30 | 0.3980 | 2 of 10 | 34 / 2 / 4 | 96.2 | 4.0 |
| Combined (ours) | 7 of 30 | 0.3738 | 2 of 10 | 32 / 4 / 4 | 116.5 | 6.5 |
| Combined (ours) | 8 of 30 | 0.3619 | 2 of 10 | 31 / 6 / 3 | 131.6 | 12.5 |
