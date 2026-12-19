# LAST figures

Figures from the LAST evaluation, with data and export files. See [figure provenance](manifest.json) and [data attribution](../../ATTRIBUTION.md).

## Paired starts by volume

![LAST versus Learned + Reserve at cap 25. Exact-stop rates, paired gains and losses, and additional scans per start for each validation volume.](paired-volumes.png)

LAST versus Learned + Reserve at cap 25. Exact-stop rates, paired gains and losses, and additional scans per start for each validation volume.

[PDF](paired-volumes.pdf) | [SVG](paired-volumes.svg) | [Data](paired-volumes.csv)

## Success and cost

![Exact-stop rate against mean paid scans for each controller at the two measured caps.](success-cost.png)

Exact-stop rate against mean paid scans for each controller at the two measured caps.

[PDF](success-cost.pdf) | [SVG](success-cost.svg) | [Data](primary-arms.csv)

## Five controllers

![Volume-macro exact-stop rates and mean scan costs for the five primary controllers at caps 25 and 50.](primary-arms.png)

Volume-macro exact-stop rates and mean scan costs for the five primary controllers at caps 25 and 50.

[PDF](primary-arms.pdf) | [SVG](primary-arms.svg) | [Data](primary-arms.csv)

## Visits and stops

![Target visits and exact stops along each controller's own acquired path.](visits-and-stops.png)

Target visits and exact stops along each controller's own acquired path.

[PDF](visits-and-stops.pdf) | [SVG](visits-and-stops.svg) | [Data](visits-and-stops.csv)

## Development comparisons

![Date-grouped development comparisons for stopping and transfer. These runs informed method selection.](development.png)

Date-grouped development comparisons for stopping and transfer. These runs informed method selection.

[PDF](development.pdf) | [SVG](development.svg) | [Data](figure-data.json)

## A matched run on vol_20

![A selected early stop and LAST run from the same setting. Recorded SEM-FASTGym v1.0 images are credited under CC BY 4.0.](matched-case.png)

A selected early stop and LAST run from the same setting. Recorded SEM-FASTGym v1.0 images are credited under CC BY 4.0.

[PDF](matched-case.pdf) | [SVG](matched-case.svg) | [Data](matched-case.json)


## Figures from the Research Paper

These figures appear in the [research paper](../../paper/LAST-paper.pdf) and are kept apart from the shared presentation figures above. The paper's matched run is a separate example from the Digital Twin's start 231.

### Paid return

![A selected run where LAST acquires the expert setting, moves away, and spends its reserved scan to return.](paper/case.png)

[PDF](paper/case.pdf) | [Case and frame provenance](paper/data-provenance.json)

### Performance

![Exact-stop rates and acquisition costs at both caps, with the cap-25 comparison by volume.](paper/performance.png)

[PDF](paper/performance.pdf) | [Per-volume data](paper/per-volume.csv)

### Diagnostics

![Target visits versus exact stops, and the gap between expert sharpness and the sharpest other setting in each recorded volume.](paper/diagnostics.png)

[PDF](paper/diagnostics.pdf) | [Sharpness gaps](paper/sharpness-gaps.csv)

### Development comparisons

![Stopping-rule and CNN-jump comparisons on three date-grouped development sets.](paper/development.png)

[PDF](paper/development.pdf) | [Source fingerprints](paper/data-provenance.json)

