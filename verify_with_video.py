"""
Check the checker against the camera: for every episode of a dataset, pull
frames from the episode video and measure how much the picture changes.

    python verify_with_video.py lerobot/svla_so100_stacking --scores results/real/svla_so100_stacking.csv

Writes to results/video/:
  <name>_sheet_<n>.png  contact sheets: one row per episode, 5 frames from start
                        to end, with the checker's verdict and the video motion
  <name>_video.csv      per-episode video motion next to the checker's verdict

Video motion is independent of the joint data the checker uses: it is the
average change between camera frames sampled twice a second (0 = frozen
picture). Needs ffmpeg on the PATH (LeRobot videos are usually AV1).
"""
import argparse, json, os, subprocess, sys, tempfile
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont

FPS_SAMPLE = 2          # frames per second pulled from the video
W, H = 160, 120         # thumbnail size
ROWS_PER_SHEET = 20


def decode(path, fps=FPS_SAMPLE):
    """Whole video -> (frames uint8 [N,H,W,3], timestamps) at a low frame rate."""
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vf", f"fps={fps},scale={W}:{H}",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    return frames, np.arange(len(frames)) / fps


def grab(path, t):
    """One frame at exactly time t (seconds into the file), as a thumbnail."""
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", path, "-frames:v", "1",
           "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw[:W * H * 3], np.uint8).reshape(H, W, 3)


def episode_table(root, key):
    files = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(root, "meta", "episodes"))
                   for f in fs if f.endswith(".parquet"))
    ep = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    c = lambda s: f"videos/{key}/{s}"
    return ep[["episode_index", c("chunk_index"), c("file_index"), c("from_timestamp"), c("to_timestamp")]] \
        .rename(columns={c("chunk_index"): "chunk", c("file_index"): "file",
                         c("from_timestamp"): "t0", c("to_timestamp"): "t1"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo_id")
    ap.add_argument("--scores", help="checker CSV for this dataset (adds verdicts to the sheets)")
    ap.add_argument("--out", default="results/video")
    args = ap.parse_args()
    from huggingface_hub import snapshot_download
    name = args.repo_id.split("/")[-1]
    os.makedirs(args.out, exist_ok=True)
    root = tempfile.mkdtemp(prefix="vid_")
    snapshot_download(args.repo_id, repo_type="dataset", local_dir=root, allow_patterns=["meta/*", "meta/**"])
    info = json.load(open(os.path.join(root, "meta", "info.json")))
    keys = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    key = next((k for k in keys if "top" in k), keys[0])
    snapshot_download(args.repo_id, repo_type="dataset", local_dir=root, allow_patterns=[f"videos/{key}/**"])
    eps = episode_table(root, key)
    scores = pd.read_csv(args.scores).set_index("episode_index") if args.scores else None

    cache, rows = {}, []
    for _, e in eps.sort_values("episode_index").iterrows():
        fk = (int(e.chunk), int(e.file))
        path = os.path.join(root, info["video_path"].format(video_key=key, chunk_index=fk[0], file_index=fk[1]))
        if fk not in cache:
            cache = {fk: decode(path)}                      # one video file in memory at a time
        frames, ts = cache[fk]
        # motion: low-rate samples, staying a quarter second clear of both ends so no
        # frame from a neighbouring episode can slip in (the 2 fps grid can straddle a boundary)
        sel = np.where((ts >= e.t0 + 0.25) & (ts <= e.t1 - 0.25))[0]
        clip = frames[sel].astype(np.float32).mean(axis=3)
        motion = float(np.abs(np.diff(clip, axis=0)).mean() / 255 * 100) if len(clip) > 1 else 0.0
        # thumbnails: exact seeks, from just after the start to just before the end
        frame_dt = 1.0 / info.get("fps", 30)
        times = np.linspace(e.t0 + frame_dt, max(e.t0 + frame_dt, e.t1 - 2 * frame_dt), 5)
        r = dict(episode_index=int(e.episode_index), seconds=round(float(e.t1 - e.t0), 2),
                 video_motion=round(motion, 3), _thumbs=[grab(path, t) for t in times])
        if scores is not None and r["episode_index"] in scores.index:
            s = scores.loc[r["episode_index"]]
            r["verdict"] = s["verdict"]
            r["flags"] = "" if pd.isna(s["flags"]) else s["flags"]
        rows.append(r)

    # contact sheets
    font = ImageFont.load_default()
    color = {"keep": (47, 158, 110), "review": (217, 154, 30), "reject": (214, 69, 69)}
    label_w, pad = 300, 6
    for page in range(0, len(rows), ROWS_PER_SHEET):
        chunk = rows[page:page + ROWS_PER_SHEET]
        sheet = Image.new("RGB", (label_w + 5 * (W + pad), len(chunk) * (H + pad) + pad), "white")
        d = ImageDraw.Draw(sheet)
        for i, r in enumerate(chunk):
            y = pad + i * (H + pad)
            v = r.get("verdict", "?")
            d.rectangle([4, y, 10, y + H], fill=color.get(v, (150, 150, 150)))
            d.text((16, y + 4), f"episode {r['episode_index']}   {r['seconds']}s", fill="black", font=font)
            d.text((16, y + 22), f"checker: {v}", fill=color.get(v, (90, 90, 90)), font=font)
            for j, line in enumerate((r.get("flags") or "-")[:90].split("; ")[:3]):
                d.text((16, y + 40 + 16 * j), line, fill=(90, 90, 90), font=font)
            d.text((16, y + H - 18), f"video motion {r['video_motion']:.2f}", fill="black", font=font)
            for j, th in enumerate(r["_thumbs"]):
                sheet.paste(Image.fromarray(th), (label_w + j * (W + pad), y))
        sheet.save(os.path.join(args.out, f"{name}_sheet_{page // ROWS_PER_SHEET + 1}.png"))

    out = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    out.to_csv(os.path.join(args.out, f"{name}_video.csv"), index=False)
    print(out.sort_values("video_motion").head(12).to_string(index=False))


if __name__ == "__main__":
    main()
