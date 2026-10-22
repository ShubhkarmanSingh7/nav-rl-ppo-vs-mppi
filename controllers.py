"""
Scripted controllers for the NavEnv.

Both controllers expose:
    reset(seed=None)   -> clear internal state at the start of an episode
    act(env)           -> action in the env's normalised [-1, 1]^2 action space
"""

from __future__ import annotations

import math

import numpy as np

from env import (DT, GOAL_TOL, MAP_SIZE, ROBOT_RADIUS, V_MAX, W_MAX,
                 vw_to_action, wrap_angle)


class GoToGoal:
    """
    Proportional go-to-goal controller with NO obstacle avoidance.
    Only used to sanity-check the env (it should reach ~100% of goals when
    there are no obstacles).
    """

    def __init__(self, k_w=2.5, k_v=1.0):
        self.k_w = k_w
        self.k_v = k_v

    def reset(self, seed=None):
        pass

    def act(self, env):
        delta = env.goal - env.pos
        dist = float(np.linalg.norm(delta))
        err = float(wrap_angle(math.atan2(delta[1], delta[0]) - env.theta))
        w = np.clip(self.k_w * err, -W_MAX, W_MAX)
        # Drive forward only when roughly facing the goal; slow down near it.
        v = np.clip(self.k_v * dist, 0.0, V_MAX) * max(math.cos(err), 0.0)
        return vw_to_action(v, w)


class MPPI:
    """
    Model Predictive Path Integral controller.

    NOTE: this controller uses the TRUE obstacle geometry (env.obstacles, the
    exact circle centres/radii) and the known wall positions, NOT the lidar.
    It is therefore a privileged baseline compared to PPO, which only sees
    the 48-ray lidar scan.

    Rollouts use the same unicycle model and dt as the env and are
    vectorised over all K samples with numpy (the only Python loop is over
    the H = 15 horizon steps).
    """

    def __init__(self,
                 horizon_s=1.5,
                 n_samples=256,
                 temperature=1.0,
                 noise_std=(0.4, 1.0),       # std of (v [m/s], w [rad/s]) perturbations
                 w_goal=1.0,                 # per-step goal distance weight
                 w_goal_terminal=5.0,        # extra weight on final-state goal distance
                 w_heading=0.3,              # |heading error to goal| weight
                 w_prox=50.0,                # obstacle/wall proximity weight
                 safety_margin=0.3,          # m of clearance below which proximity cost kicks in
                 collision_cost=1000.0,      # per step while in collision
                 seed=None):
        self.H = int(round(horizon_s / DT))
        self.K = n_samples
        self.lam = temperature
        self.sigma = np.asarray(noise_std, dtype=np.float64)
        self.w_goal = w_goal
        self.w_goal_terminal = w_goal_terminal
        self.w_heading = w_heading
        self.w_prox = w_prox
        self.safety_margin = safety_margin
        self.collision_cost = collision_cost
        self.u_min = np.array([0.0, -W_MAX])
        self.u_max = np.array([V_MAX, W_MAX])
        self.reset(seed)

    def reset(self, seed=None):
        self.rng = np.random.default_rng(seed)
        # Nominal control sequence (H, 2) in physical units, start by driving gently forward.
        self.U = np.tile(np.array([0.5 * V_MAX, 0.0]), (self.H, 1))

    def _rollout_costs(self, x0, y0, th0, controls, goal, obstacles):
        """controls: (K, H, 2). Returns total cost per sample, shape (K,)."""
        K = controls.shape[0]
        x = np.full(K, x0)
        y = np.full(K, y0)
        th = np.full(K, th0)
        cost = np.zeros(K)
        collided = np.zeros(K, dtype=bool)

        for t in range(self.H):
            v = controls[:, t, 0]
            w = controls[:, t, 1]
            x = x + DT * v * np.cos(th)
            y = y + DT * v * np.sin(th)
            th = th + DT * w

            dx = goal[0] - x
            dy = goal[1] - y
            dist = np.sqrt(dx * dx + dy * dy)
            head_err = np.abs(wrap_angle(np.arctan2(dy, dx) - th))

            # Clearance (robot edge to nearest obstacle edge / wall), true geometry.
            clear_wall = np.minimum.reduce([x, MAP_SIZE - x, y, MAP_SIZE - y]) - ROBOT_RADIUS
            if len(obstacles) > 0:
                ox = obstacles[:, 0][None, :]
                oy = obstacles[:, 1][None, :]
                orad = obstacles[:, 2][None, :]
                d_obs = np.sqrt((x[:, None] - ox) ** 2 + (y[:, None] - oy) ** 2) - orad - ROBOT_RADIUS
                clear = np.minimum(clear_wall, d_obs.min(axis=1))
            else:
                clear = clear_wall

            collided |= clear < 0.0
            prox = np.clip(self.safety_margin - clear, 0.0, None) ** 2

            # Once the goal is reached in a rollout, stop charging heading error.
            at_goal = dist < GOAL_TOL
            cost += (self.w_goal * dist
                     + self.w_heading * head_err * ~at_goal
                     + self.w_prox * prox
                     + self.collision_cost * collided)

        cost += self.w_goal_terminal * dist
        return cost

    def act(self, env):
        # Warm start: the nominal sequence U was already shifted at the end of
        # the previous call, so it is ready to be perturbed.
        noise = self.rng.normal(size=(self.K, self.H, 2)) * self.sigma
        noise[0] = 0.0                      # keep the unperturbed nominal as one sample
        controls = np.clip(self.U[None] + noise, self.u_min, self.u_max)
        noise = controls - self.U[None]     # effective (clipped) perturbation

        costs = self._rollout_costs(env.pos[0], env.pos[1], env.theta, controls,
                                    env.goal, env.obstacles)
        beta = costs.min()
        weights = np.exp(-(costs - beta) / self.lam)
        weights /= weights.sum()

        self.U = np.clip(self.U + np.einsum("k,khc->hc", weights, noise),
                         self.u_min, self.u_max)
        v, w = self.U[0]

        # Warm start for the next step: shift left, repeat the last control.
        self.U = np.roll(self.U, -1, axis=0)
        self.U[-1] = self.U[-2]
        return vw_to_action(v, w)
