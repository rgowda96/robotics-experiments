"""
Run the quality checker on real public robot datasets from Hugging Face.

    pip install huggingface_hub
    python real_data_check.py --datasets datasets.txt --out results/real

For each dataset id in the list it downloads only the tables (meta/ and
data/, not the videos), runs the checker, and writes per-dataset reports plus
results/real/SUMMARY.md comparing them all. A dataset that fails to download
or check is recorded with its error and the run carries on.
"""
import argparse, json, os, shutil, sys, tempfile, time, traceback
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quality_check as qc  # noqa: E402


def table_size_gb(repo_id):
    """Size of the dataset's data/ tables on the Hub, without downloading them."""
    from huggingface_hub import HfApi
    info = HfApi().dataset_info(repo_id, files_metadata=True)
    return sum((s.size or 0) for s in info.siblings if s.rfilename.startswith("data/")) / 1e9


def check_one(repo_id, out_dir, cache, max_gb=None):
    from huggingface_hub import snapshot_download
    name = repo_id.split("/")[-1]
    t0 = time.time()
    if max_gb:
        gb = table_size_gb(repo_id)
        if gb > max_gb:
            raise RuntimeError(f"tables are {gb:.1f} GB, over the {max_gb} GB limit; skipped")
    local = snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=os.path.join(cache, name),
                              allow_patterns=["meta/*", "meta/**", "data/*", "data/**"])
    info, df, rows, limits = qc.analyze(local)
    qc.write_report(os.path.join(out_dir, f"{name}.html"), local, info, rows, limits)
    scores = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    scores["flags"] = scores["flags"].apply("; ".join)
    scores.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    summary = qc.summarize(local, info, rows, limits)
    summary.update(dataset=repo_id, seconds=round(time.time() - t0, 1),
                   codebase_version=info.get("codebase_version"))
    json.dump(summary, open(os.path.join(out_dir, f"{name}.json"), "w"), indent=2)
    return summary


def write_summary(results, out_dir):
    lines = ["# Real-data check", "",
             "The quality checker run on public LeRobot datasets (tables only, no videos).", "",
             "| Dataset | Robot | Episodes | fps | Action dims | Success labels | Keep | Review | Reject | Top flags | Need trim |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in results:
        if "error" in s:
            lines.append(f"| {s['dataset']} | error: {s['error'][:80]} | | | | | | | | | |")
            continue
        v = s["verdicts"]
        top = ", ".join(f"{k} ({n})" for k, n in list(s["flag_counts"].items())[:3]) or "none"
        lines.append(f"| {s['dataset']} | {s['robot_type']} | {s['episodes']} | {s['fps']} | {s['action_dims']} | "
                     f"{'yes' if s['has_success_labels'] else 'no'} | {v['keep']} | {v['review']} | {v['reject']} | "
                     f"{top} | {s['episodes_needing_trim']} |")
    warned = [s for s in results if s.get("warnings")]
    if warned:
        lines += ["", "**Dataset warnings**", ""]
        lines += [f"- {s['dataset']}: {w}" for s in warned for w in s["warnings"]]
    lines += ["", "Per-dataset reports: `<name>.html` (open in a browser), scores: `<name>.csv`, numbers: `<name>.json`."]
    open(os.path.join(out_dir, "SUMMARY.md"), "w").write("\n".join(lines) + "\n")
    json.dump(results, open(os.path.join(out_dir, "all.json"), "w"), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="datasets.txt")
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--keep-downloads", action="store_true")
    ap.add_argument("--max-gb", type=float, help="skip datasets whose tables are bigger than this")
    args = ap.parse_args()
    ids = [l.split("#")[0].strip() for l in open(args.datasets)]
    ids = [i for i in ids if i]
    os.makedirs(args.out, exist_ok=True)
    cache = tempfile.mkdtemp(prefix="rdq_")
    results = []
    for repo_id in ids:
        print(f"== {repo_id}", flush=True)
        try:
            s = check_one(repo_id, args.out, cache, args.max_gb)
            print(f"   {s['episodes']} episodes, verdicts {s['verdicts']}, flags {s['flag_counts']}", flush=True)
        except (Exception, SystemExit) as e:  # keep going: one bad dataset shouldn't stop the run
            traceback.print_exc()
            s = {"dataset": repo_id, "error": f"{type(e).__name__}: {e}"}
        results.append(s)
        if not args.keep_downloads:
            shutil.rmtree(os.path.join(cache, repo_id.split("/")[-1]), ignore_errors=True)
    write_summary(results, args.out)
    print(f"\nSummary: {os.path.join(args.out, 'SUMMARY.md')}")


if __name__ == "__main__":
    main()
