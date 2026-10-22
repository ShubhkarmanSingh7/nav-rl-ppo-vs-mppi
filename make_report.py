"""
Build the report figures from results/*.json and logs/evaluations.npz.

    python make_report.py [--model models/best.zip] [--seed SEED]

Outputs:
    results/outcomes.png        success / collision / timeout, PPO vs MPPI
    results/training_curve.png  eval reward + success rate vs env steps
    results/comparison.gif      side-by-side PPO (left) vs MPPI (right), < 5 MB
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402  (installed with matplotlib)

from controllers import MPPI  # noqa: E402
from evaluate import PPOPolicy, run_episode  # noqa: E402

GIF_MAX_BYTES = 5 * 1024 * 1024
GIF_FRAME_MS = 100        # ms per env step (env dt = 0.1 s), multiplied by frame_skip
GIF_HOLD_LAST_MS = 1500   # hold the final frame


def load(name):
    with open(f"results/{name}.json") as f:
        return json.load(f)


def outcomes_chart(ppo, mppi):
    labels = ["success", "collision", "timeout"]
    keys = ["success_rate", "collision_rate", "timeout_rate"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, (name, res, color) in enumerate([("PPO (lidar)", ppo, "tab:blue"),
                                            ("MPPI (true geometry)", mppi, "tab:orange")]):
        vals = [100 * res["summary"][k] for k in keys]
        bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, label=name, color=color)
        ax.bar_label(bars, fmt="%.0f%%", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylabel(f"% of {ppo['summary']['n_episodes']} test episodes")
    ax.set_ylim(0, 110)
    ax.set_title("Outcomes on test seeds 1000-1099")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/outcomes.png", dpi=120)
    plt.close(fig)


def training_curve(path="logs/evaluations.npz"):
    if not os.path.exists(path):
        print(f"no {path}, skipping training curve")
        return
    d = np.load(path)
    t = d["timesteps"]
    r = d["results"]
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(t, r.mean(1), color="tab:blue", label="mean eval reward")
    ax1.fill_between(t, r.mean(1) - r.std(1), r.mean(1) + r.std(1), color="tab:blue", alpha=0.2)
    ax1.set_xlabel("environment steps")
    ax1.set_ylabel("eval reward (20 fixed seeds)", color="tab:blue")
    if "successes" in d and len(d["successes"]) == len(t):
        ax2 = ax1.twinx()
        ax2.plot(t, 100 * d["successes"].mean(1), color="tab:green", ls="--", label="success rate")
        ax2.set_ylabel("eval success %", color="tab:green")
        ax2.set_ylim(0, 105)
    ax1.set_title("PPO training (EvalCallback, seeds 2000-2019)")
    fig.tight_layout()
    fig.savefig("results/training_curve.png", dpi=120)
    plt.close(fig)


def outcome(ep):
    return "success" if ep["success"] else ("collision" if ep["collision"] else "timeout")


def pick_seed(ppo, mppi):
    """Prefer a seed where outcomes differ (PPO success / MPPI fail first, then the reverse)."""
    by_seed = {e["seed"]: e for e in mppi["episodes"]}
    pairs = [(p, by_seed[p["seed"]]) for p in ppo["episodes"] if p["seed"] in by_seed]
    for want in [lambda p, m: p["success"] and not m["success"],
                 lambda p, m: m["success"] and not p["success"],
                 lambda p, m: outcome(p) != outcome(m),
                 lambda p, m: abs(p["steps"] - m["steps"]) > 30]:
        for p, m in pairs:
            if want(p, m):
                return p["seed"]
    return pairs[0][0]["seed"]


def side_by_side_gif(model_path, seed, frame_skip=2, px=320, out="results/comparison.gif"):
    kw = {"render_size_px": px}
    _, f_ppo = run_episode(PPOPolicy(model_path), seed, kw, record=True, title="PPO")
    _, f_mppi = run_episode(MPPI(seed=seed), seed, kw, record=True, title="MPPI")
    n = max(len(f_ppo), len(f_mppi))
    # Hold the final frame of the shorter episode.
    f_ppo += [f_ppo[-1]] * (n - len(f_ppo))
    f_mppi += [f_mppi[-1]] * (n - len(f_mppi))
    idx = list(range(0, n, frame_skip))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    frames = [Image.fromarray(np.concatenate([f_ppo[i], f_mppi[i]], axis=1)) for i in idx]
    # Explicit per-frame durations in ms: real-time playback (env dt = 100 ms per step),
    # with the final frame held so the outcome is readable.
    durations = [GIF_FRAME_MS * frame_skip] * (len(frames) - 1) + [GIF_HOLD_LAST_MS]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, optimize=False)
    return os.path.getsize(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/best.zip")
    p.add_argument("--seed", type=int, default=None, help="force GIF seed")
    args = p.parse_args()

    ppo, mppi = load("ppo"), load("mppi")
    outcomes_chart(ppo, mppi)
    training_curve()

    seed = args.seed if args.seed is not None else pick_seed(ppo, mppi)
    # Shrink until under 5 MB.
    for skip, px in [(2, 320), (3, 280), (4, 240), (5, 200)]:
        size = side_by_side_gif(args.model, seed, skip, px)
        if size < GIF_MAX_BYTES:
            break
    pe = {e["seed"]: e for e in ppo["episodes"]}[seed]
    me = {e["seed"]: e for e in mppi["episodes"]}[seed]
    print(f"GIF seed {seed}: PPO={outcome(pe)} ({pe['steps']} steps), "
          f"MPPI={outcome(me)} ({me['steps']} steps), {size / 1e6:.2f} MB")
    print("wrote results/outcomes.png, results/training_curve.png, results/comparison.gif")


if __name__ == "__main__":
    main()
