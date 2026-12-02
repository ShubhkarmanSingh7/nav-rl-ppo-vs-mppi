# PPO vs MPPI for 2D lidar goal navigation

A differential-drive robot (radius 0.2 m) has to reach a goal in a 10 × 10 m arena
with 5–8 random circular obstacles. We compare:

- **PPO** (Stable-Baselines3, default hyperparameters) that sees only a 48-ray lidar,
  goal range/bearing and its previous action.
- **MPPI**, a sampling-based MPC (256 samples, 1.5 s horizon, temperature 1.0)
  that uses the **true obstacle geometry**.

Both are evaluated on the same 100 held-out maps (seeds 1000–1099).

**Summary:** Across the 100 held-out maps, PPO (lidar only) reaches **91%** success vs
MPPI (ground-truth geometry) **96%**. The difference is not statistically significant
(exact sign test, p = 0.125), and the whole gap comes from the 16 tight-start maps.

## Files

| file | what |
|---|---|
| `env.py` | Gymnasium env: seeded map generation, vectorised analytic lidar, reward, matplotlib render (`human` / `rgb_array`) |
| `controllers.py` | `GoToGoal` (P-controller, no avoidance, sanity check only) and `MPPI` |
| `evaluate.py` | shared eval harness → `results/<policy>.json` |
| `train.py` | PPO training with fixed-seed EvalCallback, TensorBoard, optional curriculum |
| `make_report.py` | bar chart, training curve, side-by-side GIF |
| `analyze.py` | paired PPO-vs-MPPI analysis of the test results (no rollouts) → `results/analysis.json` |

## How to run

Tested on **Python 3.10.12**. From a fresh virtual environment:

```bash
pip install -r requirements.txt

python3 train.py                        # 500k steps (~6 min on 2 CPU cores) -> models/best.zip
python3 train.py --steps 1000000 --curriculum   # optional curriculum (2-3 -> 5-8 obstacles)
tensorboard --logdir runs

python3 evaluate.py --policy mppi --n 100
python3 evaluate.py --policy ppo --model models/best.zip --n 100
python3 evaluate.py --policy gotogoal --n 100   # add --no-obstacles for obstacle-free check

python3 analyze.py                      # paired analysis -> results/analysis.json
python3 make_report.py                  # needs results/ppo.json and results/mppi.json
```

## Results (test seeds 1000–1099, one episode each)

| policy | success | collision | timeout | mean path length (successes) | mean steps |
|---|---|---|---|---|---|
| PPO (lidar only, 500k steps, best ckpt @ 475k) | **91%** | 9% | 0% | 7.91 m | 79.2 |
| MPPI (true geometry) | **96%** | 0% | 4% | 7.98 m | 117.7 |
| GoToGoal (no avoidance, reference) | 54% | 46% | 0% | 7.43 m | 61.2 |

![outcomes](results/outcomes.png)
![training curve](results/training_curve.png)

Side by side on seed 1092 (PPO left, MPPI right). PPO routes around the obstacle
cluster in 78 steps; MPPI's 1.5 s horizon gets stuck in the local minimum of its
goal-distance cost in front of the cluster and times out.

**This GIF is a best case for PPO, not a typical episode.** Seed 1092 is the *only* test
map where MPPI fails and PPO succeeds; there are 6 maps where the reverse happens.

![comparison](results/comparison.gif)

### Paired analysis (`python analyze.py`)

**Paired outcomes** on the same 100 maps: both succeed **90**, PPO-only fail **6**
(1001, 1003, 1014, 1027, 1030, 1050), MPPI-only fail **1** (1092), both fail **3**
(1006, 1070, 1077). An exact two-sided sign test on the 7 discordant pairs gives
**p = 0.125**, so the 91% vs 96% gap is **not statistically distinguishable** at n = 100
with a single PPO training seed.

**Efficiency on the 90 maps both solve:** PPO takes 84.2 steps vs MPPI 107.9 (≈22% fewer),
with nearly identical path length (7.91 m vs 7.94 m), i.e. PPO drives the same route faster
rather than a shorter one. The raw mean steps in the table above (79.2 vs 117.7) should not be
compared directly: PPO's average is pulled down by early crashes (6–15 steps) and MPPI's is
pushed up by its 300-step timeouts.

**How PPO fails.** All 9 PPO failures are collisions, but most are not "aggressive driving
en route":

- **6 are early collisions near spawn** (≤ 15 steps, typically ~0.45 m travelled, range
  0.30–1.11 m): 1001, 1003, 1014, 1027, 1030, 1070. MPPI solves 5 of these maps (1070 is
  also an MPPI timeout).
- **3 are classified en-route** (> 20 steps): 1006 and 1077 are genuine mid-route collisions
  after 5–7 m, and MPPI times out on both, so these are hard maps for both methods. 1050 is
  borderline: it crashes after 44 steps but only 0.93 m from a tight start, and MPPI solves it.

**Hypothesis (not proven):** PPO fails to brake or turn early enough when an obstacle is
close at spawn, often roughly in front (for 4 of the 6 early collisions the nearest obstacle
at spawn is within ±30° of the initial heading). The start-geometry split below is consistent
with this, but we have not tested it directly (e.g. with controlled spawn placements).

| start (gap from start to nearest obstacle edge) | n | PPO success | PPO collision | MPPI success | MPPI collision |
|---|---|---|---|---|---|
| tight (< 0.8 m) | 16 | 62.5% | 37.5% | 93.8% | 0.0% |
| open (≥ 0.8 m) | 84 | 96.4% | 3.6% | 96.4% | 0.0% |

(Gap is measured from the robot's centre; subtract 0.2 m for the robot's body clearance.)
On open starts the two methods have the same success rate (each fails on 3 of 84 maps), so
the whole overall gap comes from the 16 tight-start maps.

PPO's eval-time success on seeds 2000–2019 reached 95–100%, but because `best.zip` was selected
on those 20 maps, the held-out 91% is the honest number.

## Limitations

- **Unequal information.** MPPI uses ground-truth obstacle geometry (exact circle centres
  and radii); PPO only sees the 48-ray lidar. MPPI is a privileged baseline.
- **2D kinematic sim only.** Unicycle kinematics with Euler integration; no dynamics,
  acceleration limits, wheel slip or latency.
- **No sensor noise.** Lidar and pose are perfect.
- Single PPO training seed and 100 test maps, so differences of a few percent are within noise.
- PPO model checkpoint was selected on 20 eval maps (seeds 2000-2019); test seeds were never used for selection.
- MPPI cost weights (goal / heading / proximity / collision) and noise std (0.4 m/s, 1.0 rad/s)
  were set by hand once and not tuned, in the same spirit as default PPO hyperparameters.

## Seed variance
PPO retrained with `python train.py --seed N` for N = 0..4 and evaluated on the same 100 held-out maps:
success 91 / 94 / 92 / 90 / 94% (mean 92.2%, range 90-94%); see results/seed_sweep.csv.
MPPI (96%) is above all five. The committed models/best.zip (91%) was trained earlier and is not bit-reproducible
from train.py; the retrains above are separate checkpoints and are not committed.
