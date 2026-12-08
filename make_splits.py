"""
Build the three training sets used in experiment E2.

    python make_splits.py e2/mixed e2/mixed_scores.csv e2/splits.json

clean     episodes recorded by "good" operators (needs ground_truth.csv,
          which record_demos.py writes; real datasets won't have one)
mixed     every episode
filtered  episodes the quality checker marked "keep"
"""
import json, os, sys
import pandas as pd


def main(dataset, scores_csv, out):
    scores = pd.read_csv(scores_csv)
    splits = {"mixed": sorted(scores.episode_index.tolist()),
              "filtered": sorted(scores[scores.verdict == "keep"].episode_index.tolist())}
    truth_path = os.path.join(dataset, "ground_truth.csv")
    if os.path.exists(truth_path):
        truth = pd.read_csv(truth_path)
        splits["clean"] = sorted(truth[truth.operator_style == "good"].episode_index.tolist())
    json.dump(splits, open(out, "w"))
    print({k: len(v) for k, v in splits.items()})


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
