"""Cluster-specific biological phenotype discovery.

A reusable post-clustering evaluation module. It never fits, refits or modifies
a clustering model, a descriptor or a dataset: it reads saved cluster
assignments and experimental metadata and derives cluster-level biological
evidence from them.

The unit of biological interpretation here is the INDIVIDUAL CLUSTER, not the
complete partition. A single motion phenotype may be reproducibly enriched in
one condition while the overall cluster-prevalence distributions of the two
conditions remain close, and the aggregate Jensen-Shannon metrics of the
earlier analysis cannot see that.

Everything produced here is exploratory. Trajectories are never treated as
independent biological replicates: movies are nested in wells, wells in
sessions, and the number of independent experimental days is two.
"""
from __future__ import annotations

__all__ = ["config", "core", "contrasts", "rank", "profiles", "overlap"]
