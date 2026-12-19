# Why two matched columns can disagree about their nearest neighbour

Let the candidate join detections *i* and *j*. For endpoint *i*, subtract the distance to *j* from the distance to its closest third point. Do the same at *j* and call the **larger** margin M. With no third point the margin is infinite. An undirected edge exists when at least one endpoint regards the other as nearest, including ties. Thus M ≥ 0 is exactly the edge condition. Taking the smaller margin would ask whether the two points are mutual nearest neighbours, which is a different question.

## Bound under changes of position

Suppose both detections match distinct reference sites. Move each matched detection by at most r to its assigned reference position. Compare first to the graph on **matched sites only**. Dropping unmatched detections cannot reduce either margin. A pairwise distance changes by at most 2r by the triangle inequality. The minimum over any fixed nonempty set of such distances changes by at most 2r as well. Each margin can therefore fall by at most 4r. If M ≥ 4r, the edge survives among matched sites. With the two-pixel matching radius, a gap greater than eight pixels is a conservative numerical check.

Now restore the unmatched reference sites. Take detections at 0, 8 and 29 pixels on a line. The first pair has M = 21 pixels. It survives any positional changes allowed by the two-pixel bound among those three sites. Insert a previously undetected reference site at 4. Neither original endpoint now prefers the other. The full graph rejects the pair even with perfect localization. A detected gap cannot establish the absence of that extra site.

## Counterfactual audit

For an edge with two assigned endpoints that is absent from the reference graph, remove all unmatched reference sites and keep the remaining coordinates fixed.

- If the edge reappears, at least one unmatched competitor was necessary for rejection at those coordinates. This says nothing about which image or annotation is physically correct.
- If the edge stays absent, each endpoint already has a strictly closer matched competitor. At least one nearest-neighbour ordering changed between the detected and matched reference coordinates. Other unmatched competitors may also exist.

For a pair with an unmatched endpoint, inspect its two sets of eligible reference neighbours within two pixels. If either set is empty, both endpoints can never be assigned together. If the two sets contain only the same single label, both cannot use it. Otherwise there is a matching covering both. It extends to a maximum-cardinality matching by augmenting paths, since each augmentation keeps every already matched vertex covered. This argument does not ensure the same minimum total distance. We retain the official assignments for every score.

## Interpretation

Neighbour distance differences can be smaller than the measurement error. [Sang, Oni and LeBeau (2014)](https://doi.org/10.1017/S1431927614013506) discuss this difficulty and use lattice indexing. Our audit retains a nearest-neighbour definition to diagnose the existing score. A crystallographic bond, an equivalent coordination shell and a nearest-neighbour edge need not be the same target. The bounds above are elementary geometric and matching arguments. We make no priority claim.
