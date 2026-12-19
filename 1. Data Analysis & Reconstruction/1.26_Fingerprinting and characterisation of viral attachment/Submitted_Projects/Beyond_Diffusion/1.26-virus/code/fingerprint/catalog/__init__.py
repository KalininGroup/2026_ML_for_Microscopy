"""Automatic multi-condition motion phenotype discovery.

This package consumes *only* saved results: trajectory descriptors, cluster
assignments, metadata and the existing biological evaluation.  It refits
nothing, recalculates no PCA, repeats no feature extraction and modifies no
existing output.

Where the cluster-level phenotype module (``phen``) asked "how does this one
cluster differ between condition A and condition B", this package asks "what
does this cluster's prevalence look like across ALL conditions at once" -- and
then groups the thousands of resulting answers into a small catalogue of
recurring motion phenotype families.
"""
