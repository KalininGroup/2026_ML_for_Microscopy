"""MaskTrust AI: independent-reference, three-candidate extension.
Run after the original notebook in the same Colab runtime:
    %run -i /content/MaskTrust_AI_Final_Validation.py
The expert mask is excluded before agreement features are computed.
"""
import hashlib
import json
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from catboost import CatBoostRanker
from sklearn.model_selection import LeaveOneGroupOut
from pathlib import Path

def three_agreement(masks, pair_stats):
    """Compute only agreement among the three AI-generated masks."""
    if len(masks) != 3:
        raise ValueError("Expected exactly three AI-generated masks.")
    pair = np.eye(3)
    acc = np.eye(3)
    for i in range(3):
        for j in range(i+1, 3):
            pair[i,j], acc[i,j] = pair_stats(masks[i], masks[j])
            pair[j,i], acc[j,i] = pair[i,j], acc[i,j]
    features = []
    for i, m in enumerate(masks):
        others = [j for j in range(3) if j != i]
        votes = sum((m == masks[j]).astype(np.uint8) for j in others)
        features.append({
            "consensus_dice_mean": float(pair[i,others].mean()),
            "consensus_dice_min": float(pair[i,others].min()),
            "consensus_dice_max": float(pair[i,others].max()),
            "consensus_pixel_mean": float(acc[i,others].mean()),
            "consensus_zero_votes": float((votes == 0).mean()),
            "consensus_all_votes": float((votes == 2).mean()),
        })
    return features

def prepare_three(ns):
    F, D = ns["F"], ns["D"]
    DS, LABEL_PATHS = ns["DS"], ns["LABEL_PATHS"]
    slots, pair_stats = ns["SLOTS"], ns["pair_stats"]
    independent = list(ns["IMAGE_FEATURES"])
    assert not any(c.startswith("consensus_") for c in independent)
    assert not set(independent) & {"image_id","batch","slot","is_expert","ref_dice","exact_equivalent"}
    rows = []
    for n, (_, row) in enumerate(D.iterrows(), 1):
        iid = row.image_id
        original = F[F.image_id.eq(iid)].set_index("slot")
        assert len(original) == 4 and original.is_expert.sum() == 1
        _, masks = DS.load(row, LABEL_PATHS[iid])
        indices = [i for i, s in enumerate(slots) if original.loc[s,"is_expert"] == 0]
        # The reference is not passed to the feature function.
        ai_masks = [masks[i] for i in indices]
        agreement = three_agreement(ai_masks, pair_stats)
        for i, a in zip(indices, agreement):
            source = original.loc[slots[i]]
            rows.append({"image_id":iid, "batch":row.batch, "slot":slots[i],
                         **{c:float(source[c]) for c in independent},
                         **a, "ref_dice":float(source.ref_dice)})
        if n % 25 == 0 or n == len(D):
            print(f"Independent-reference features: {n}/{len(D)}", flush=True)
    T = pd.DataFrame(rows).sort_values(["image_id","slot"]).reset_index(drop=True)
    assert len(T)==3*D.image_id.nunique()
    assert T.groupby("image_id").size().eq(3).all()
    full = independent + list(agreement[0])
    assert np.isfinite(T[full].to_numpy()).all()
    return T, independent, full

def evaluate_three(T, independent, full, rank_args, seed):
    T=T.copy()
    names = ["Image + geometry ranker", "Combined three-mask ranker"]
    for name in names:
        T[name] = np.nan
    for tr, te in LeaveOneGroupOut().split(T, groups=T.batch):
        train, test = T.iloc[tr], T.iloc[te]
        assert set(train.image_id).isdisjoint(test.image_id)
        for name, cols in zip(names, [independent, full]):
            model = CatBoostRanker(**rank_args)
            # Relevance = actual reference Dice, not expert identity.
            model.fit(train[cols], train.ref_dice,
                      group_id=train.image_id.to_numpy())
            T.loc[T.index[te], name] = model.predict(test[cols])
        print("Held out:", test.batch.iloc[0], flush=True)
    T["Consensus"] = T.consensus_dice_mean
    assert np.isfinite(T[["Consensus"]+names].to_numpy()).all()
    records = []
    for iid, g in T.groupby("image_id", sort=True):
        g = g.sort_values("slot").reset_index(drop=True)
        d = g.ref_dice.to_numpy()
        oracle = float(d.max())
        isbest = np.isclose(d, oracle, rtol=0, atol=1e-9)
        base = {"image_id":iid,"batch":g.batch.iloc[0],"oracle_dice":oracle}
        records.append({**base,"method":"Random (expected)","selected_slot":"uniform",
                        "selected_dice":float(d.mean()),"best_selected":float(isbest.mean()),
                        "regret":float(oracle-d.mean())})
        tie_rng = np.random.default_rng(seed+int(hashlib.sha256(str(iid).encode()).hexdigest()[:8],16))
        tie = tie_rng.permutation(len(g))
        for name in ["Consensus"]+names:
            order = np.lexsort((tie,-g[name].to_numpy()))
            k = int(order[0])
            records.append({**base,"method":name,"selected_slot":g.slot.iloc[k],
                            "selected_dice":float(d[k]),"best_selected":float(isbest[k]),
                            "regret":float(oracle-d[k])})
        records.append({**base,"method":"Oracle (upper bound)","selected_slot":"oracle",
                        "selected_dice":oracle,"best_selected":1.0,"regret":0.0})
    S = pd.DataFrame(records)
    order = ["Random (expected)","Consensus"]+names+["Oracle (upper bound)"]
    summary = S.groupby("method")[["best_selected","selected_dice","regret"]].mean().reindex(order)
    return T, S, summary

def run_extension(ns):
    required = ["F","D","DS","LABEL_PATHS","SLOTS","pair_stats","IMAGE_FEATURES",
                "RANK_ARGS","SEED","RESULTS","FIGURES","MODELS","BASE"]
    missing = [k for k in required if k not in ns]
    if missing:
        raise RuntimeError("Run original notebook first. Missing: "+", ".join(missing))
    results, figures = Path(ns["RESULTS"]), Path(ns["FIGURES"])
    T, independent, full = prepare_three(ns)
    scores, selections, summary = evaluate_three(T, independent, full,
                                                 ns["RANK_ARGS"], ns["SEED"])
    scores.to_csv(results/"three_candidate_oof_scores.csv",index=False)
    selections.to_csv(results/"three_candidate_oof_selections.csv",index=False)
    summary.to_csv(results/"three_candidate_summary.csv")
    baseline = summary.loc["Random (expected)","regret"]
    print("\nFINAL INDEPENDENT-REFERENCE EVALUATION")
    print(summary.round(5).to_string())
    print("\nRegret = best available AI-mask Dice minus selected AI-mask Dice.")
    for name in ["Image + geometry ranker","Combined three-mask ranker"]:
        print(f"{name}: {100*(1-summary.loc[name,'regret']/baseline):.2f}% "
              "reduction in mean regret versus random" if baseline>0 else
              "Random regret is zero; relative reduction undefined.")
    record = {"images":int(T.image_id.nunique()),"ai_candidates":len(T),
              "batches":int(T.batch.nunique()),"primary":"Image + geometry ranker",
              "metrics":summary.to_dict(orient="index"),
              "note":"Exploratory extension on the same seven labeled batches, not an external test. "
                     "Expert masks are targets only; agreement is recomputed without them. "
                     "Oracle is an upper bound, not an inference method. "
                     "Combined ranker is an additional comparison."}
    (results/"three_candidate_report.json").write_text(json.dumps(record,indent=2))
    fig,ax=plt.subplots(figsize=(9,4.6))
    values=summary.regret*100
    ax.barh(values.index,values.values,color=["#a5afbf","#a5afbf","#137c8b","#2863a6","#a5afbf"])
    ax.invert_yaxis();ax.set_xlabel("Mean Dice regret (percentage points; lower is better)")
    ax.set_title("Best AI-mask selection with independent expert reference")
    for i,v in enumerate(values): ax.text(v+0.035,i,f"{v:.2f}",va="center")
    ax.set_xlim(0,max(values.max()*1.2,.5))
    fig.tight_layout();fig.savefig(figures/"08_three_candidate_regret.png",dpi=200,bbox_inches="tight")
    plt.show();plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.6))
    values=summary.best_selected*100
    ax.barh(values.index,values.values,color=["#a5afbf","#a5afbf","#137c8b","#2863a6","#a5afbf"])
    ax.invert_yaxis();ax.set_xlabel("Best available AI mask selected (%)")
    ax.set_title("Independent-reference benchmark | seven held-out batches")
    ax.set_xlim(0,112)
    for i,v in enumerate(values):ax.text(v+1,i,f"{v:.1f}%",va="center")
    fig.tight_layout();fig.savefig(figures/"09_three_candidate_top1.png",dpi=200,bbox_inches="tight")
    plt.show();plt.close(fig)
    base=Path(ns["BASE"])
    archive=base.parent/"MaskTrust_AI_Final_Results.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        report=base/"RESULTS_README.md"
        if report.exists(): z.write(report,report.name)
        for folder in [results,figures,Path(ns["MODELS"])]:
            for p in sorted(folder.glob("*")):
                if p.is_file() and p.suffix!=".tmp":z.write(p,p.relative_to(base))
    print("\nFinal export:",archive)
    try:
        from google.colab import files
        files.download(str(archive))
    except ImportError:
        pass
    return summary

if __name__ == "__main__":
    THREE_SUMMARY = run_extension(globals())
