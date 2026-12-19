# Why moving the second observation changes the decision

Each complete scan begins with a survey and warm phase. The specimen raster itself starts at second 96 and ends at 264. The two in-scan marker visits take 16 seconds together, including two seconds of added spacing or idle time on each visit. A specimen row therefore takes 152/128 = 19/16 seconds. Together the 128 lines contain 134.4 seconds of specimen integration.

If the second visit interrupts the raster after r specimen rows, the second marker visit ends at 112 + 19r/16 seconds. The first integer release includes at least one second of latency. Add 0.10 s to issue a warning. To act, advance to the first full row after the response allowance. The last useful whole-row start is 243.8125 s, the start of zero-based row 111. The last specimen sample occurs at 263.8583984375 s.

| Second interruption | Issue time | Latest response allowance for ≥20 s remaining | First complete row after 5 s | Wall time remaining |
|---|---:|---:|---:|---:|
| 104 | 237.1 s | 6.7125 s | 110 | 21.2334 s |
| 105 | 238.1 s | 5.7125 s | 111 | 20.0459 s |
| 107 | 241.1 s | 2.7125 s | 113 | 17.6709 s |

For row 105, two different margins matter. The wall-time floor is exceeded by 45.9 ms after the response row starts. The first-row cutoff allows 0.7125 s beyond the nominal five-second response before the next row becomes necessary. These margins refer to different events.

Earlier acquisition can sacrifice sensitivity to new contact-specific faults. A second marker after row 105 begins sampling at approximately second 230.75. Under the specified onset law, disturbances starting at integer seconds 231 and 232 cannot affect a complete subsequent reference. A row-104 interruption additionally misses second 230. A continuous ramp can affect a partial patch. All such cases must remain in the denominator.

For each fixed score and onset law, the difference in actionable counts exactly equals the difference in timely detections plus the competitor's losses to the complete-row criterion minus the nominee's corresponding losses. This is an accounting identity for the recorded thresholds. It cannot isolate a causal effect of the schedule alone because calibration cutoffs may differ.
