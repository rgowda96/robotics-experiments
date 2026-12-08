"""Fetch a small slice of a public LeRobot dataset's tables (no videos) for offline labs.

    python tools/fetch_sample.py lerobot/svla_so101_pickplace samples/so101_pickplace --episodes 12
"""
import argparse, glob, json, os, shutil, tempfile
import pandas as pd
from huggingface_hub import snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("repo_id"); ap.add_argument("out"); ap.add_argument("--episodes", type=int, default=12)
a = ap.parse_args()
tmp = tempfile.mkdtemp()
snapshot_download(a.repo_id, repo_type="dataset", local_dir=tmp, allow_patterns=["meta/info.json", "data/**"])
files = sorted(glob.glob(f"{tmp}/data/**/*.parquet", recursive=True))
df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
keep = [c for c in df.columns if not c.startswith("observation.images")]
df = df[df.episode_index < a.episodes][keep]
os.makedirs(a.out, exist_ok=True)
df.to_parquet(f"{a.out}/data.parquet")
shutil.copy(f"{tmp}/meta/info.json", f"{a.out}/info.json")
print(df.shape, list(df.columns))
