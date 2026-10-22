"""
Paired analysis of PPO vs MPPI on the shared test seeds (1000-1099).

    python analyze.py

Reads results/ppo.json and results/mppi.json (no new rollouts), prints the
analysis and writes results/analysis.json. Uses only the standard library and
numpy; the sign test is an exact binomial test implemented with math.comb.
"""

from __future__ import annotations

import json
import math

import numpy as np

from env import NavEnv

EARLY_STEPS = 20        # PPO collision with steps <= 20 counts as "early"
TIGHT_GAP = 0.8         # m, start-to-nearest-obstacle-edge gap below which a start is "tight"


def load(name):
    with open(f"results/{name}.json") as f:
        return {e["seed"]: e for e in json.load(f)["episodes"]}


def sign_test_two_sided(k, n):
    """Exact two-sided binomial test of k successes in n trials under p = 0.5."""
    if n == 0:
        return 1.0
    pmf = [math.comb(n, i) / 2 ** n for i in range(n + 1)]
    p_obs = pmf[k]
    # Sum probabilities of all outcomes at least as extreme (as unlikely) as observed.
    p = sum(q for q in pmf if q <= p_obs + 1e-12)
    return min(1.0, p)


def outcome(e):
    return "success" if e["success"] else ("collision" if e["collision"] else "timeout")


def rates(eps):
    n = len(eps)
    if n == 0:
        return {"success": None, "collision": None}
    return {"success": sum(e["success"] for e in eps) / n,
            "collision": sum(e["collision"] for e in eps) / n}


def start_geometry(seed):
    """Gap from start to nearest obstacle edge and that obstacle's bearing relative to the robot heading."""
    env = NavEnv()
    env.reset(seed=seed)
    d = env.obstacles[:, :2] - env.pos
    gaps = np.linalg.norm(d, axis=1) - env.obstacles[:, 2]
    i = int(np.argmin(gaps))
    bearing = math.atan2(d[i, 1], d[i, 0]) - env.theta
    bearing = (bearing + math.pi) % (2 * math.pi) - math.pi
    return float(gaps[i]), float(math.degrees(bearing))


def main():
    ppo, mppi = load("ppo"), load("mppi")
    seeds = sorted(set(ppo) & set(mppi))
    assert seeds == list(range(1000, 1100)), "expected paired test seeds 1000-1099"

    # (a) paired outcomes
    both_succ = [s for s in seeds if ppo[s]["success"] and mppi[s]["success"]]
    ppo_only_fail = [s for s in seeds if not ppo[s]["success"] and mppi[s]["success"]]
    mppi_only_fail = [s for s in seeds if ppo[s]["success"] and not mppi[s]["success"]]
    both_fail = [s for s in seeds if not ppo[s]["success"] and not mppi[s]["success"]]

    # (b) sign test on discordant pairs
    n_disc = len(ppo_only_fail) + len(mppi_only_fail)
    p_sign = sign_test_two_sided(len(mppi_only_fail), n_disc)

    # (c) efficiency on seeds where both succeed
    eff = {
        "n": len(both_succ),
        "ppo_mean_steps": float(np.mean([ppo[s]["steps"] for s in both_succ])),
        "mppi_mean_steps": float(np.mean([mppi[s]["steps"] for s in both_succ])),
        "ppo_mean_path": float(np.mean([ppo[s]["path_length"] for s in both_succ])),
        "mppi_mean_path": float(np.mean([mppi[s]["path_length"] for s in both_succ])),
    }

    # (d) classify PPO failures
    ppo_fail = [s for s in seeds if not ppo[s]["success"]]
    early = [s for s in ppo_fail if ppo[s]["collision"] and ppo[s]["steps"] <= EARLY_STEPS]
    en_route = [s for s in ppo_fail if s not in early]
    fail_detail = {s: {"outcome": outcome(ppo[s]), "steps": ppo[s]["steps"],
                       "path_length": round(ppo[s]["path_length"], 3),
                       "mppi_outcome": outcome(mppi[s])} for s in ppo_fail}

    # (e) tight vs open start
    geo = {s: start_geometry(s) for s in seeds}
    groups = {}
    for name, sel in [("tight", lambda g: g < TIGHT_GAP), ("open", lambda g: g >= TIGHT_GAP)]:
        ss = [s for s in seeds if sel(geo[s][0])]
        groups[name] = {"n": len(ss),
                        "ppo": rates([ppo[s] for s in ss]),
                        "mppi": rates([mppi[s] for s in ss])}

    result = {
        "paired_outcomes": {
            "both_succeed": {"n": len(both_succ)},
            "ppo_only_fail": {"n": len(ppo_only_fail), "seeds": ppo_only_fail},
            "mppi_only_fail": {"n": len(mppi_only_fail), "seeds": mppi_only_fail},
            "both_fail": {"n": len(both_fail), "seeds": both_fail},
        },
        "sign_test": {"discordant_pairs": n_disc, "mppi_only_fail": len(mppi_only_fail),
                      "ppo_only_fail": len(ppo_only_fail), "p_two_sided": p_sign},
        "both_succeed_efficiency": eff,
        "ppo_failures": {"early_threshold_steps": EARLY_STEPS, "early": early,
                         "en_route": en_route, "detail": fail_detail},
        "start_geometry": {"tight_gap_m": TIGHT_GAP, "groups": groups,
                           "per_seed": {s: {"gap_m": round(g, 3), "bearing_deg": round(b, 1)}
                                        for s, (g, b) in geo.items()}},
    }
    with open("results/analysis.json", "w") as f:
        json.dump(result, f, indent=2)

    # ---- print ----
    print("(a) paired outcomes (both succeed / PPO-only fail / MPPI-only fail / both fail):")
    print(f"    {len(both_succ)} / {len(ppo_only_fail)} / {len(mppi_only_fail)} / {len(both_fail)}")
    print(f"    PPO-only fail : {ppo_only_fail}")
    print(f"    MPPI-only fail: {mppi_only_fail}")
    print(f"    both fail     : {both_fail}")
    print(f"(b) exact two-sided sign test on {n_disc} discordant pairs: p = {p_sign:.4f}")
    print(f"(c) both succeed (n={eff['n']}): steps PPO {eff['ppo_mean_steps']:.1f} vs MPPI {eff['mppi_mean_steps']:.1f}; "
          f"path PPO {eff['ppo_mean_path']:.2f} m vs MPPI {eff['mppi_mean_path']:.2f} m")
    print(f"(d) PPO failures: early (collision, steps <= {EARLY_STEPS}) = {len(early)} {early}; en-route = {en_route}")
    for s in ppo_fail:
        d = fail_detail[s]
        g, b = geo[s]
        print(f"    {s}: {d['outcome']:9s} steps={d['steps']:3d} path={d['path_length']:.2f} m  "
              f"MPPI={d['mppi_outcome']:9s} start gap={g:.2f} m bearing={b:+.0f} deg")
    print(f"(e) start geometry split at gap {TIGHT_GAP} m:")
    for name, gr in groups.items():
        print(f"    {name:5s} n={gr['n']:3d}  PPO success {gr['ppo']['success']:.1%} collision {gr['ppo']['collision']:.1%} | "
              f"MPPI success {gr['mppi']['success']:.1%} collision {gr['mppi']['collision']:.1%}")
    print("saved -> results/analysis.json")


if __name__ == "__main__":
    main()
