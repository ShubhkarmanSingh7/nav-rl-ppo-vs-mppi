"""
Train PPO (SB3, default hyperparameters) on NavEnv.

    python train.py [--steps 500000] [--curriculum] [--seed 0]

- 8 parallel envs via make_vec_env, MlpPolicy, no VecNormalize.
- EvalCallback every 25k env steps on fixed seeds 2000..2019 (full task),
  best model -> models/best.zip, eval log -> logs/evaluations.npz.
- TensorBoard logs -> runs/.
- Training maps come from the env's own RNG stream (seeded 0..7 at start);
  test seeds 1000..1099 are never used here.
"""

from __future__ import annotations

import argparse
import os

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from env import NavEnv

N_ENVS = 8
EVAL_SEEDS = list(range(2000, 2020))
EVAL_EVERY = 25_000
# Curriculum levels (inclusive obstacle-count ranges). Last level = the real task.
CURRICULUM = [(2, 3), (3, 5), (4, 6), (5, 8)]
CURRICULUM_THRESHOLD = 0.70


class SeedCycle(gym.Wrapper):
    """Resets cycle through a fixed seed list; restart() rewinds to the first seed."""

    def __init__(self, env, seeds):
        super().__init__(env)
        self.seeds = list(seeds)
        self.idx = 0

    def restart(self):
        self.idx = 0

    def reset(self, *, seed=None, options=None):
        s = self.seeds[self.idx % len(self.seeds)]
        self.idx += 1
        return self.env.reset(seed=s, options=options)


def make_eval_env(seeds, n_obstacles=(5, 8)):
    return DummyVecEnv([lambda: Monitor(SeedCycle(NavEnv(n_obstacles=n_obstacles), seeds))])


class FixedSeedEvalCallback(EvalCallback):
    """
    EvalCallback that (a) rewinds the eval env to seed 2000 before every
    evaluation so every eval uses exactly the same 20 maps, and (b) also
    evaluates once at step 0 so the log has an untrained baseline.
    """

    def _evaluate_now(self):
        self.eval_env.env_method("restart")
        self._is_success_buffer = []
        rewards, lengths = evaluate_policy(
            self.model, self.eval_env, n_eval_episodes=self.n_eval_episodes,
            deterministic=self.deterministic, return_episode_rewards=True,
            callback=self._log_success_callback)
        return rewards, lengths

    def _on_training_start(self):
        super()._on_training_start()
        rewards, lengths = self._evaluate_now()
        self.evaluations_timesteps.append(0)
        self.evaluations_results.append(rewards)
        self.evaluations_length.append(lengths)
        self.evaluations_successes.append(self._is_success_buffer)
        sr = float(np.mean(self._is_success_buffer))
        print(f"[eval @ 0] mean_reward={np.mean(rewards):.2f} +/- {np.std(rewards):.2f} success={sr:.2f}")
        self.logger.record("eval/mean_reward", float(np.mean(rewards)))
        self.logger.record("eval/success_rate", sr)
        self.initial_mean_reward = float(np.mean(rewards))

    def _on_step(self):
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            self.eval_env.env_method("restart")
        return super()._on_step()


class CurriculumCallback(BaseCallback):
    """
    Every EVAL_EVERY steps, evaluate on seeds 2000..2019 *at the current
    curriculum level*; if success > 70%, move all training envs to the next
    obstacle-count range. The main EvalCallback always measures the full task.
    """

    def __init__(self, eval_freq_calls, verbose=1):
        super().__init__(verbose)
        self.eval_freq_calls = eval_freq_calls
        self.level = 0

    def _set_level(self):
        lo, hi = CURRICULUM[self.level]
        self.training_env.env_method("set_obstacle_range", lo, hi)
        self.logger.record("curriculum/level", self.level)
        if self.verbose:
            print(f"[curriculum] level {self.level}: {lo}-{hi} obstacles")

    def _on_training_start(self):
        self._set_level()

    def _on_step(self):
        if self.level >= len(CURRICULUM) - 1 or self.n_calls % self.eval_freq_calls != 0:
            return True
        env = make_eval_env(EVAL_SEEDS, CURRICULUM[self.level])
        succ = []

        def cb(locals_, globals_):
            if locals_["done"]:
                succ.append(locals_["info"].get("is_success", False))

        evaluate_policy(self.model, env, n_eval_episodes=len(EVAL_SEEDS),
                        deterministic=True, callback=cb)
        sr = float(np.mean(succ))
        self.logger.record("curriculum/level_success", sr)
        if self.verbose:
            print(f"[curriculum] level {self.level} success={sr:.2f}")
        if sr > CURRICULUM_THRESHOLD:
            self.level += 1
            self._set_level()
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=500_000)
    p.add_argument("--curriculum", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--models-dir", default="models")
    p.add_argument("--logs-dir", default="logs")
    p.add_argument("--tb-dir", default="runs")
    args = p.parse_args()

    os.makedirs(args.models_dir, exist_ok=True)
    os.makedirs(args.logs_dir, exist_ok=True)

    env_kwargs = {"n_obstacles": CURRICULUM[0]} if args.curriculum else {}
    train_env = make_vec_env(NavEnv, n_envs=N_ENVS, seed=args.seed, env_kwargs=env_kwargs)
    eval_env = make_eval_env(EVAL_SEEDS)

    eval_freq_calls = max(EVAL_EVERY // N_ENVS, 1)
    eval_cb = FixedSeedEvalCallback(
        eval_env, n_eval_episodes=len(EVAL_SEEDS), eval_freq=eval_freq_calls,
        best_model_save_path=args.models_dir, log_path=args.logs_dir,
        deterministic=True, verbose=1)
    callbacks = [eval_cb]
    if args.curriculum:
        callbacks.append(CurriculumCallback(eval_freq_calls))

    # DEFAULT PPO hyperparameters - intentionally not tuned.
    model = PPO("MlpPolicy", train_env, seed=args.seed, verbose=0,
                tensorboard_log=args.tb_dir, device="cpu")
    model.learn(total_timesteps=args.steps, callback=CallbackList(callbacks),
                progress_bar=False, tb_log_name="ppo_curriculum" if args.curriculum else "ppo")
    model.save(os.path.join(args.models_dir, "final"))

    final = eval_cb.evaluations_results[-1]
    print(f"\nmean eval reward: start={eval_cb.initial_mean_reward:.2f}  "
          f"end={np.mean(final):.2f}  best={eval_cb.best_mean_reward:.2f}")
    print(f"best model -> {os.path.join(args.models_dir, 'best_model.zip')} (copied to best.zip)")
    # EvalCallback always names it best_model.zip; the spec wants best.zip.
    src = os.path.join(args.models_dir, "best_model.zip")
    if os.path.exists(src):
        import shutil
        shutil.copy(src, os.path.join(args.models_dir, "best.zip"))


if __name__ == "__main__":
    main()
