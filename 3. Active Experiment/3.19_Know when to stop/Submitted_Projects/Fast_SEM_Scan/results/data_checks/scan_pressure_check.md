# SE and BSE: one scan or separate scans? (metadata only)

Logged chamber pressure (Pa, as in `data/raw/Metadata_All_Samples.xlsx`) of the four challenge views, Helios NanoLab, 10 kV.
Identical pressure is necessary, not sufficient, for two images to come from one scan.

| Region | Files (SE-h / SE-l / BSE-h / BSE-l) | SE-h | SE-l | BSE-h | BSE-l | SE-h = SE-l | SE-l = BSE-l | SE-h = BSE-h |
|---|---|---|---|---|---|---|---|---|
| AsCast_Detail_Nital | 633 / 634 / 635 / 636 | 0.001266 | 0.001209 | 0.001209 | 0.00115 | no | no | no |
| AsCast_Detail_Vilella | 237 / 238 / 239 / 240 | 0.0004465 | 0.0004465 | 0.0004835 | 0.0004511 | yes | no | no |
| AsCast_Overview_Nital | 627 / 628 / 629 / 630 | 0.001594 | 0.001594 | 0.001549 | 0.00146 | yes | no | no |
| AsCast_Overview_Vilella | 231 / 232 / 233 / 234 | 0.0004781 | 0.0004781 | 0.0004781 | 0.0004781 | yes | yes | yes |
| Q980_0h_WC_Detail_Nital | 669 / 670 / 671 / 672 | 0.0005051 | 0.0005051 | 0.0005267 | 0.0005267 | yes | no | no |
| Q980_0h_WC_Detail_Vilella | 273 / 274 / 275 / 276 | 0.0005429 | 0.0005429 | 0.0005652 | 0.0005652 | yes | no | no |
| Q980_0h_WC_Overview_Nital | 663 / 664 / 665 / 666 | 0.0005715 | 0.0005715 | 0.0005715 | 0.0005715 | yes | yes | yes |
| Q980_0h_WC_Overview_Vilella | 267 / 268 / 269 / 270 | 0.0005904 | 0.0005904 | 0.0005778 | 0.0005778 | yes | no | no |
| Q980_9h_AC_Detail_Nital | 705 / 706 / 707 / 708 | 0.0003984 | 0.0003984 | 0.0004159 | 0.0004159 | yes | no | no |
| Q980_9h_AC_Detail_Vilella | 309 / 310 / 311 / 312 | 0.0008308 | 0.0008308 | 0.0008088 | 0.0008088 | yes | no | no |
| Q980_9h_AC_Overview_Nital | 699 / 700 / 701 / 702 | 0.0004378 | 0.0004378 | 0.0004511 | 0.0004511 | yes | no | no |
| Q980_9h_AC_Overview_Vilella | 303 / 304 / 305 / 306 | 0.0009165 | 0.0009165 | 0.0009244 | 0.0008773 | yes | no | no |

- SE high and SE low have the same pressure in 11 of 12 regions.
- SE and BSE at the same dwell differ in at least one dwell in 10 of 12 regions (low dwell differs in 10, high dwell in 10).
- Reading: if the logged pressure is a snapshot taken at acquisition, SE and BSE images with different pressures were not recorded in one scan. Matching pressures say nothing: SE high and SE low are certainly separate scans, yet match in 11 of 12 regions.
