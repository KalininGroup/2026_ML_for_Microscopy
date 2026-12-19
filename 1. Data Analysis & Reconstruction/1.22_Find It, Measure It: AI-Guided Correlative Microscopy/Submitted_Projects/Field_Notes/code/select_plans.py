"""Shared survey population and historical controls."""

from common import BUDGET, METHODS, PITCH, TILE, rng
from query_brass import GATES, plan_survey
def rankings(arrays, uniform_key):
    original = plan_survey(arrays, [PITCH, PITCH], TILE)
    common = {r["tile"]: r for r in original["tiles"] if "median_cu_au" in r}
    survey_ids = sorted(common)
    cluster = {i: r["score"] for i, r in common.items() if r["score"] is not None}
    cluster_rank = sorted(cluster, key=lambda i: (-cluster[i], i))
    if cluster_rank[:BUDGET] != [row["tile"] for row in original["selected"]]:
        raise ValueError("The extracted original selection disagrees with its ranked survivors")
    draw = rng(uniform_key).permutation(survey_ids).tolist()
    chem = {i: r["cu_excess"] for i, r in common.items()}
    simplified = {i: .5 * r["cu_excess"] + .25 * r["cu"] + .25 * r["relief"]
                  for i, r in common.items() if all(r[k] >= floor for k, floor in GATES.items())}
    local_rejected = {
        i: [k for k, floor in GATES.items() if r[k] < floor]
        for i, r in common.items() if i not in simplified
    }
    sorts = dict(cu_relief=cluster_rank, uniform=draw,
                 cu_zn=sorted(chem, key=lambda i: (-chem[i], i)),
                 local_only=sorted(simplified, key=lambda i: (-simplified[i], i)))
    scores = dict(cu_relief=cluster, uniform={}, cu_zn=chem, local_only=simplified)
    rejected = dict(
        cu_relief={i: r["reason"] for i, r in common.items() if i not in cluster},
        uniform={}, cu_zn={}, local_only=local_rejected,
    )
    plans = {}
    for method in METHODS:
        order = sorts[method]
        if len(order) != len(set(order)) or set(order) | set(rejected[method]) != set(common):
            raise ValueError("Ranking fails to partition the common survey population")
        chosen = order[:BUDGET]
        plans[method] = dict(ranked=order, scores=scores[method], rejected=rejected[method],
                             slots=chosen + [None] * (BUDGET - len(chosen)))
    return dict(common_eligible=survey_ids, methods=plans, original=original)

