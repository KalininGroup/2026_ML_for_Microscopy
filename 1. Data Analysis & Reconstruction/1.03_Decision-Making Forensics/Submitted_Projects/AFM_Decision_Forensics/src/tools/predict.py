"""Predicts an agent's picks on a decision trace with a saved reward model.

Run: python -m src.tools.predict trace.pkl --agent gpt_decision_trace_0 [--kind full|compact] [--blend]
     python -m src.tools.predict --export   (fit and save the models)"""

import argparse
import pickle

import numpy as np
import pandas as pd

from src.data.feature_table import load_table
from src.data.loading import TRACES
from src.models.reward_model import MODELS, RewardModel


def export_models() -> None:
    table = load_table()
    for trace in TRACES:
        for kind in ("full", "compact"):
            path = MODELS / f"{trace}__{kind}.json"
            RewardModel.fit(table, trace, kind).save(path)
            print(f"Saved {path.name}", flush=True)


def predict_trace(path: str, agent: str, kind: str, blend: bool = False) -> pd.DataFrame:
    """With `blend`, average the reward model's and the saved CNN's log-probabilities 50/50 (GPT runs only)."""
    model = RewardModel.load(MODELS / f"{agent}__{kind}.json")
    with open(path, "rb") as f:
        trace = pickle.load(f)
    rows = []
    for step in sorted(trace):
        candidates = np.asarray(trace[step]["patches"])
        if blend:
            from src.models.cnn_model import blended, cnn_log_probs
            p = blended(model.scores(candidates), cnn_log_probs(agent, candidates))
            pick = int(np.argmax(p))
        else:
            pick, p = model.predict(candidates)
        row = {"step": step, "predicted": pick, "probability": p[pick]}
        if "selected_candidate" in trace[step]:
            actual = trace[step]["selected_candidate"]
            row |= {"actual": actual, "hit": pick == actual, "actual_rank": int((p > p[actual]).sum()) + 1}
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace", nargs="?", help="decision trace .pkl")
    parser.add_argument("--agent", default="gpt_decision_trace_0")
    parser.add_argument("--kind", default="full", choices=("full", "compact"))
    parser.add_argument("--export", action="store_true", help="fit and save the models for all traces")
    parser.add_argument("--blend", action="store_true",
                        help="blend 50/50 with the saved CNN (GPT runs; train with python -m src.models.cnn_model)")
    args = parser.parse_args()
    if args.export:
        export_models()
        return
    result = predict_trace(args.trace, args.agent, args.kind, args.blend)
    print(result.to_string(index=False))
    if "hit" in result:
        print(f"\ntop-1 {result['hit'].mean():.0%} | top-3 {(result['actual_rank'] <= 3).mean():.0%} | "
              f"mean rank {result['actual_rank'].mean():.1f}  (in-sample if this trace was used for fitting)")


if __name__ == "__main__":
    main()
