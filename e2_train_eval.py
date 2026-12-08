"""
Experiment E2: does filtering bad demonstrations make the robot better?

Trains the same small imitation-learning policy on three versions of the data
and tests each one on starting positions it has never seen:

  clean     only the demos from good operators          (the ideal)
  mixed     everything, one third from bad operators    (what a buyer receives)
  filtered  the mixed set after our quality checker     (what we would sell)

Policy: behaviour cloning with action chunking (the core idea behind ACT),
a small neural network that looks at where the finger and the block are, now
and one step ago (so it can tell which way things are moving), and predicts
the next 8 moves. Each version is trained with several random seeds
so the comparison isn't luck.

Usage: python e2_train_eval.py e2/mixed e2/splits.json --seeds 3 --episodes 50
"""
import argparse, glob, json, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn
import gymnasium as gym, gym_pusht  # noqa: F401
from record_demos import block_center

K = 8          # actions predicted per step (the "chunk")
EXECUTE = 4    # how many of them to run before looking again
POS = 512.0    # workspace size, used to scale inputs
DELTA = 100.0  # scale for "move this far from where the finger is"


def obs_vector(agent_xy, block_pose):
    c = block_center(block_pose)
    a = block_pose[2]
    return np.array([agent_xy[0] / POS, agent_xy[1] / POS, c[0] / POS, c[1] / POS,
                     np.sin(a), np.cos(a)], dtype=np.float32)


def load_episodes(root, keep):
    files = sorted(glob.glob(os.path.join(root, "data", "*.parquet")))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df[df.episode_index.isin(keep)]
    X, Y = [], []
    for _, ep in df.groupby("episode_index"):
        agent = np.stack(ep["observation.state"].to_numpy())
        env = np.stack(ep["observation.environment_state"].to_numpy())
        act = np.stack(ep["action"].to_numpy())
        n = len(ep)
        o = np.concatenate([agent / POS, env[:, :2] / POS, env[:, 2:]], axis=1)
        for t in range(n):
            x = np.concatenate([o[t], o[max(t - 1, 0)]])                 # now + one step ago
            idx = np.minimum(np.arange(t, t + K), n - 1)          # pad the end with the last action
            y = ((act[idx] - agent[t]) / DELTA).ravel()            # moves relative to the finger
            X.append(x); Y.append(y)
    return torch.tensor(np.array(X), dtype=torch.float32), torch.tensor(np.array(Y), dtype=torch.float32)


def make_policy():
    return nn.Sequential(nn.Linear(12, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                         nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 2 * K))


def train(X, Y, seed, steps=10000, batch=512):
    torch.manual_seed(seed)
    net = make_policy()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        i = torch.randint(0, len(X), (batch,), generator=g)
        x = X[i] + torch.randn(batch, 12, generator=g) * 0.005   # small noise: robustness to drift
        loss = ((net(x) - Y[i]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net.eval(), float(loss.detach())


def evaluate(net, seeds, max_steps=300):
    env = gym.make("gym_pusht/PushT-v0", obs_type="state")
    results = []
    for s in seeds:
        _, info = env.reset(seed=s)
        goal = block_center(info["goal_pose"])
        success, step = False, 0
        prev = obs_vector(info["pos_agent"], info["block_pose"])
        while step < max_steps and not success:
            cur = obs_vector(info["pos_agent"], info["block_pose"])
            x = torch.tensor(np.concatenate([cur, prev]))[None]
            with torch.no_grad():
                moves = net(x)[0].numpy().reshape(K, 2) * DELTA + np.array(info["pos_agent"])
            for a in moves[:EXECUTE]:
                prev = obs_vector(info["pos_agent"], info["block_pose"])
                _, _, term, _, info = env.step(np.clip(a, 0, 512))
                step += 1
                if np.linalg.norm(block_center(info["block_pose"]) - goal) < 15:
                    success = True
                if success or step >= max_steps:
                    break
        dist = float(np.linalg.norm(block_center(info["block_pose"]) - goal))
        results.append(dict(seed=s, success=success, steps=step, final_dist=dist))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("splits")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--out", default="e2/results.csv")
    args = ap.parse_args()
    splits = json.load(open(args.splits))
    test_seeds = list(range(9000, 9000 + args.episodes))   # never used for training
    rows = []
    for name in splits:
        X, Y = load_episodes(args.data, splits[name])
        for seed in range(args.seeds):
            t0 = time.time()
            net, loss = train(X, Y, seed)
            res = evaluate(net, test_seeds)
            sr = np.mean([r["success"] for r in res])
            for r in res:
                rows.append(dict(dataset=name, train_seed=seed, demos=len(splits[name]), **r))
            print(f"{name:9s} seed {seed}: demos={len(splits[name])} samples={len(X)} "
                  f"loss={loss:.4f} success={sr:.0%} ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
