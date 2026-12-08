"""
Record robot demonstrations in the PushT simulator and save them in a
LeRobot-style layout:

  dataset/
    meta/info.json              what's in the dataset (fps, features, episodes)
    meta/episodes.jsonl         one line per episode (length, task)
    data/episode_000000.parquet one row per timestep: state, action, reward...
    videos/episode_000000.mp4   the camera view, one frame per row

The task: a round "finger" (the robot) must push a T-shaped block onto a
target. Each episode is driven by a scripted "operator". To mimic a real
data-collection team, operators have different habits:

  good      smooth, purposeful pushes
  jittery   shaky hands -> noisy actions
  hesitant  stops and starts -> long idle stretches
  laggy     good driving, but the logger drops frames
  lost      wanders around and never really pushes (a failed demo)

The ground truth is saved to ground_truth.csv so we can check later whether
our quality checker catches the bad ones *without* being told.
"""
import json, os, sys
import numpy as np, pandas as pd, cv2
import gymnasium as gym, gym_pusht  # noqa: F401

FPS = 10
MAX_STEPS = 300
TASK = "Push the T-shaped block onto the target."  # success = block centre within 15px of target


def block_center(block_pose):
    """The T's reference point is at the top of the bar; its centre of mass is 45px down the stem."""
    x, y, a = block_pose
    return np.array([x - 45 * np.sin(a), y + 45 * np.cos(a)])


def expert_target(agent, block, goal, mem):
    """Simple pushing strategy: get behind the block, then push it to the goal.
    `mem` remembers whether we are currently pushing (stops flip-flopping)."""
    to_goal = goal - block
    dist = np.linalg.norm(to_goal) + 1e-6
    if dist < 8:
        return agent                       # close enough: hold still
    d = to_goal / dist
    rel = agent - block
    along, across = np.dot(rel, d), abs(np.dot(rel, [-d[1], d[0]]))
    if mem.get("pushing") and (along > -20 or across > 45 or along < -120):
        mem["pushing"] = False             # slipped off the block: reposition
    if not mem.get("pushing") and along < -60 and across < 25:
        mem["pushing"] = True              # lined up behind the block
    if mem.get("pushing"):
        return block + d * min(40, dist)   # push towards the goal
    if along > -60 and np.linalg.norm(rel) < 150:
        perp = np.array([-d[1], d[0]])     # go around the block, not through it
        side = perp if np.dot(rel, perp) >= 0 else -perp
        return np.clip(block + side * 110 - d * 100, 20, 492)
    return np.clip(block - d * 90, 20, 492)  # get behind the block


def run_episode(env, seed, style, rng):
    obs, info = env.reset(seed=seed)
    goal = block_center(info["goal_pose"])
    rows, frames = [], []
    cmd = np.array(info["pos_agent"], dtype=float)
    idle_left = 0
    mem = {}
    wander = rng.uniform(80, 430, size=2)
    for t in range(MAX_STEPS):
        agent = np.array(info["pos_agent"], dtype=float)
        block = block_center(info["block_pose"])

        if style == "lost":
            if np.linalg.norm(cmd - wander) < 10 or rng.random() < 0.02:
                wander = rng.uniform(80, 430, size=2)
            target = wander
        else:
            target = expert_target(agent, block, goal, mem)

        # move the command towards the target at a limited speed (smooth hand)
        step = target - cmd
        n = np.linalg.norm(step)
        cmd = cmd + (step / n * min(n, 12) if n > 0 else 0)
        action = cmd.copy()

        if style == "jittery":
            action = action + rng.normal(0, 18, size=2)
        if style == "hesitant":
            if idle_left == 0 and rng.random() < 0.06:
                idle_left = int(rng.integers(10, 30))
            if idle_left > 0:
                idle_left -= 1
                action = rows[-1]["action"].copy() if rows else action
                cmd = action.copy()

        action = np.clip(action, 0, 512)
        frames.append(obs["pixels"])
        state = obs["agent_pos"].astype(np.float32)
        bx, by, ba = info["block_pose"]
        bc = block_center(info["block_pose"])
        env_state = np.array([bc[0], bc[1], np.sin(ba), np.cos(ba)], dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        rows.append(dict(
            frame_index=t, timestamp=t / FPS,
            **{"observation.state": state, "observation.environment_state": env_state,
               "action": action.astype(np.float32)},
            **{"next.reward": float(reward), "next.success": bool(np.linalg.norm(block_center(info["block_pose"]) - goal) < 15),
               "next.done": bool(terminated)},
        ))
        if terminated:
            break

    if style == "laggy":  # logger drops ~25% of frames in bursts
        keep = np.ones(len(rows), bool)
        i = 0
        while i < len(rows):
            if rng.random() < 0.08:
                keep[i:i + int(rng.integers(3, 8))] = False
                i += 8
            i += 1
        rows = [r for r, k in zip(rows, keep) if k]
        frames = [f for f, k in zip(frames, keep) if k]
    return rows, frames


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="dataset")
    ap.add_argument("--good", type=int, default=22)
    ap.add_argument("--jittery", type=int, default=6)
    ap.add_argument("--hesitant", type=int, default=6)
    ap.add_argument("--laggy", type=int, default=4)
    ap.add_argument("--lost", type=int, default=4)
    ap.add_argument("--seed-offset", type=int, default=1000)
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    global OUT
    OUT = args.out
    os.makedirs(f"{OUT}/data", exist_ok=True)
    os.makedirs(f"{OUT}/videos", exist_ok=True)
    os.makedirs(f"{OUT}/meta", exist_ok=True)
    rng = np.random.default_rng(7)
    env = gym.make("gym_pusht/PushT-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")

    styles = (["good"] * args.good + ["jittery"] * args.jittery + ["hesitant"] * args.hesitant
              + ["laggy"] * args.laggy + ["lost"] * args.lost)
    rng.shuffle(styles)
    truth, episodes, global_index = [], [], 0
    for ep, style in enumerate(styles):
        rows, frames = run_episode(env, seed=args.seed_offset + ep, style=style, rng=rng)
        df = pd.DataFrame(rows)
        df["episode_index"] = ep
        df["index"] = np.arange(global_index, global_index + len(df))
        df["task_index"] = 0
        global_index += len(df)
        df.to_parquet(f"{OUT}/data/episode_{ep:06d}.parquet")

        if args.no_video:
            frames = []
        vw = None if args.no_video else cv2.VideoWriter(f"{OUT}/videos/episode_{ep:06d}.mp4",
                             cv2.VideoWriter_fourcc(*"mp4v"), FPS, (96, 96))
        for f in frames:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        if vw is not None:
            vw.release()

        episodes.append(dict(episode_index=ep, length=len(df), tasks=[TASK]))
        truth.append(dict(episode_index=ep, operator_style=style,
                          success=bool(df["next.success"].any()),
                          max_coverage=float(df["next.reward"].max())))
        print(f"episode {ep:2d}  {style:9s} steps={len(df):3d} "
              f"best coverage={df['next.reward'].max():.2f}")

    with open(f"{OUT}/meta/episodes.jsonl", "w") as f:
        for e in episodes:
            f.write(json.dumps(e) + "\n")
    info = dict(
        robot_type="pusht_point_finger", fps=FPS, total_episodes=len(episodes),
        total_frames=global_index, tasks=[TASK],
        features={
            "observation.image": {"dtype": "video", "shape": [96, 96, 3]},
            "observation.state": {"dtype": "float32", "shape": [2], "names": ["x", "y"]},
            "observation.environment_state": {"dtype": "float32", "shape": [4],
                                              "names": ["block_x", "block_y", "sin_angle", "cos_angle"]},
            "action": {"dtype": "float32", "shape": [2], "names": ["target_x", "target_y"]},
            "next.reward": {"dtype": "float32", "shape": [1]},
            "next.success": {"dtype": "bool", "shape": [1]},
        },
    )
    json.dump(info, open(f"{OUT}/meta/info.json", "w"), indent=2)
    pd.DataFrame(truth).to_csv(f"{OUT}/ground_truth.csv", index=False)


if __name__ == "__main__":
    main()
