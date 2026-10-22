"""
Shared evaluation harness: runs any policy on identical seeded maps.

    python evaluate.py --policy {gotogoal,mppi,ppo} [--model models/best.zip] [--n 100]

Test seeds are 1000..1000+n-1 (never used for training). Results are written
to results/<policy>.json (summary + per-episode outcomes).
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
from tqdm import tqdm

from env import NavEnv

TEST_SEED_START = 1000


class PPOPolicy:
    """Wraps an SB3 PPO model so it exposes act(env) like the scripted controllers."""

    def __init__(self, model_path, deterministic=True):
        from stable_baselines3 import PPO
        # Model zips pickle spaces/buffers with numpy- and Python-version-specific
        # internals (a numpy 2 save fails to load on numpy 1.x). Supply those entries
        # directly so loading works across versions; inference does not need them.
        e = NavEnv()
        self.model = PPO.load(model_path, device="cpu", custom_objects={
            "observation_space": e.observation_space,
            "action_space": e.action_space,
            "lr_schedule": lambda _: 3e-4,
            "clip_range": lambda _: 0.2,
            "_last_obs": None,
            "_last_episode_starts": None,
        })
        self.deterministic = deterministic

    def reset(self, seed=None):
        pass

    def act(self, env):
        action, _ = self.model.predict(env.get_obs(), deterministic=self.deterministic)
        return action


class RandomPolicy:
    def reset(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def act(self, env):
        return self.rng.uniform(-1, 1, size=2).astype(np.float32)


def run_episode(policy, seed, env_kwargs=None, record=False, title=None):
    """Run one episode. Returns (episode_dict, frames)."""
    env = NavEnv(render_mode="rgb_array" if record else None, **(env_kwargs or {}))
    env.reset(seed=seed)
    if hasattr(policy, "reset"):
        policy.reset(seed=seed)
    frames = []
    total_reward, info = 0.0, {}
    terminated = truncated = False
    while not (terminated or truncated):
        if record:
            if title is not None:
                env.render_title = f"{title} | step {env.steps}"
            frames.append(env.render())
        action = policy.act(env)
        _, r, terminated, truncated, info = env.step(action)
        total_reward += r
    if record:
        if title is not None:
            outcome = "GOAL" if info["success"] else ("COLLISION" if info["collision"] else "TIMEOUT")
            env.render_title = f"{title} | step {env.steps} | {outcome}"
        frames.append(env.render())
    env.close()
    ep = {
        "seed": int(seed),
        "success": bool(info["success"]),
        "collision": bool(info["collision"]),
        "timeout": bool(truncated and not info["success"] and not info["collision"]),
        "steps": int(env.steps),
        "path_length": float(info["path_length"]),
        "reward": float(total_reward),
    }
    return ep, frames


def evaluate(policy_fn, seeds, env_kwargs=None, progress=True):
    """
    Run one episode per seed and return summary metrics + per-episode results.

    policy_fn: object with act(env) (and optionally reset(seed)), or a bare
               callable env -> action.
    """
    if not hasattr(policy_fn, "act"):
        fn = policy_fn

        class _Wrap:
            def act(self, env):
                return fn(env)
        policy_fn = _Wrap()

    episodes = []
    for s in tqdm(list(seeds), disable=not progress, desc="eval"):
        ep, _ = run_episode(policy_fn, s, env_kwargs)
        episodes.append(ep)

    n = len(episodes)
    succ = [e for e in episodes if e["success"]]
    summary = {
        "n_episodes": n,
        "success_rate": sum(e["success"] for e in episodes) / n,
        "collision_rate": sum(e["collision"] for e in episodes) / n,
        "timeout_rate": sum(e["timeout"] for e in episodes) / n,
        "mean_path_length_success": float(np.mean([e["path_length"] for e in succ])) if succ else None,
        "mean_steps": float(np.mean([e["steps"] for e in episodes])),
        "mean_reward": float(np.mean([e["reward"] for e in episodes])),
    }
    return summary, episodes


def make_policy(name, model_path=None, seed=0):
    if name == "gotogoal":
        from controllers import GoToGoal
        return GoToGoal()
    if name == "mppi":
        from controllers import MPPI
        return MPPI(seed=seed)
    if name == "ppo":
        return PPOPolicy(model_path or "models/best.zip")
    if name == "random":
        return RandomPolicy()
    raise ValueError(name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True, choices=["gotogoal", "mppi", "ppo", "random"])
    p.add_argument("--model", default="models/best.zip", help="PPO model path")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--no-obstacles", action="store_true", help="obstacle-free variant (sanity check)")
    p.add_argument("--out", default=None, help="output json (default results/<policy>.json)")
    args = p.parse_args()

    seeds = range(TEST_SEED_START, TEST_SEED_START + args.n)
    env_kwargs = {"n_obstacles": (0, 0)} if args.no_obstacles else None
    policy = make_policy(args.policy, args.model)
    summary, episodes = evaluate(policy, seeds, env_kwargs)

    os.makedirs("results", exist_ok=True)
    suffix = "_noobs" if args.no_obstacles else ""
    out = args.out or f"results/{args.policy}{suffix}.json"
    with open(out, "w") as f:
        json.dump({"policy": args.policy, "seeds": [seeds.start, seeds.stop - 1],
                   "env_kwargs": env_kwargs, "summary": summary, "episodes": episodes}, f, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
