# Damaged validation scans caught within N lines of the true onset

40 damaged validation scans, thresholds from the training scans. An alarm before the onset never counts as caught.

| Detector | within 1 | within 3 | within 10 | within 30 | within 100 | within 300 | caught at all |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ours: both alarms together | 20 | 20 | 23 | 24 | 27 | 32 | 33 |
| spike alarm alone | 20 | 20 | 20 | 20 | 20 | 20 | 20 |
| network alone | 9 | 11 | 15 | 19 | 24 | 29 | 30 |
| organizers' baseline | 0 | 0 | 0 | 0 | 7 | 16 | 16 |

Caught per damage type (10 scans each): ours gradual blunting 9, abrupt fracture 9, double tip 7, debris pickup 8; organizers' baseline gradual blunting 7, abrupt fracture 3, double tip 0, debris pickup 6.
