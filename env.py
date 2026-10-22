"""
2D lidar goal-navigation environment (Gymnasium).

A differential-drive (unicycle) robot must reach a goal in a 10 x 10 m arena
with random circular obstacles, observing only a 48-ray 360-degree lidar,
the goal's range/bearing and its own previous action.

Everything is seeded through `self.np_random`, so `reset(seed=s)` always
reproduces the same obstacles, start pose and goal.
"""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# ----------------------------------------------------------------------------
# Constants (from the spec)
# ----------------------------------------------------------------------------
MAP_SIZE = 10.0          # arena is [0, 10] x [0, 10] m, bounded by walls
ROBOT_RADIUS = 0.2       # m
DT = 0.1                 # s
V_MAX = 1.0              # m/s   (v = (a0 + 1) / 2 * V_MAX, so v in [0, 1])
W_MAX = 1.5              # rad/s (w = a1 * W_MAX)
N_RAYS = 48
LIDAR_RANGE = 5.0        # m
GOAL_DIST_NORM = 14.2    # ~ arena diagonal, used to normalise goal distance
GOAL_TOL = 0.3           # m, goal reached when centre distance < this
MIN_START_GOAL = 6.0     # m
OBST_R_RANGE = (0.3, 0.8)
MAX_STEPS = 300

# Reward terms (from the spec; do not change silently)
R_PROGRESS = 10.0
R_GOAL = 20.0
R_COLLISION = -20.0
R_STEP = -0.01

# Clearance used when sampling start/goal so the robot never spawns touching
# an obstacle or a wall (robot radius + small margin).
SPAWN_CLEARANCE = ROBOT_RADIUS + 0.1


def wrap_angle(a):
    """Wrap angle(s) to [-pi, pi)."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def action_to_vw(action):
    """Map a normalised action in [-1, 1]^2 to (v [m/s], w [rad/s])."""
    a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
    v = (a[..., 0] + 1.0) / 2.0 * V_MAX
    w = a[..., 1] * W_MAX
    return v, w


def vw_to_action(v, w):
    """Inverse of action_to_vw (clipped to the valid action box)."""
    a0 = np.clip(2.0 * np.asarray(v) / V_MAX - 1.0, -1.0, 1.0)
    a1 = np.clip(np.asarray(w) / W_MAX, -1.0, 1.0)
    return np.stack([a0, a1], axis=-1).astype(np.float32)


def cast_rays(pos, angles, obstacles, max_range=LIDAR_RANGE, map_size=MAP_SIZE):
    """
    Analytic, fully vectorised 2D ray casting.

    pos:        (2,) ray origin (robot centre)
    angles:     (R,) absolute ray angles in the world frame
    obstacles:  (N, 3) array of circles [cx, cy, r]
    returns:    (R,) hit distance, clipped to max_range

    Ray-circle: for ray p + t*d (|d| = 1) and circle (c, r), with f = p - c,
    t^2 + 2 (f.d) t + (f.f - r^2) = 0, so t = -b - sqrt(b^2 - cc) with
    b = f.d, cc = f.f - r^2. We take the nearest non-negative root.
    Walls: axis-aligned planes x=0, x=L, y=0, y=L.
    """
    d = np.stack([np.cos(angles), np.sin(angles)], axis=1)          # (R, 2)
    dist = np.full(angles.shape[0], max_range, dtype=np.float64)

    # --- Walls -------------------------------------------------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(d[:, 0] > 0, (map_size - pos[0]) / d[:, 0],
                      np.where(d[:, 0] < 0, (0.0 - pos[0]) / d[:, 0], np.inf))
        ty = np.where(d[:, 1] > 0, (map_size - pos[1]) / d[:, 1],
                      np.where(d[:, 1] < 0, (0.0 - pos[1]) / d[:, 1], np.inf))
    t_wall = np.maximum(np.minimum(tx, ty), 0.0)
    dist = np.minimum(dist, t_wall)

    # --- Circles -----------------------------------------------------------
    if len(obstacles) > 0:
        c = obstacles[:, :2]                                         # (N, 2)
        r = obstacles[:, 2]                                          # (N,)
        f = pos[None, :] - c                                         # (N, 2)
        b = d @ f.T                                                  # (R, N)
        cc = np.sum(f * f, axis=1) - r ** 2                          # (N,)
        disc = b ** 2 - cc[None, :]                                  # (R, N)
        sq = np.sqrt(np.maximum(disc, 0.0))
        t1 = -b - sq                                                 # near root
        t2 = -b + sq                                                 # far root
        # If the origin is inside a circle (cc < 0), distance is 0.
        t = np.where(t1 >= 0.0, t1, np.where(t2 >= 0.0, 0.0, np.inf))
        t = np.where(disc >= 0.0, t, np.inf)
        t = np.where(cc[None, :] < 0.0, 0.0, t)
        dist = np.minimum(dist, t.min(axis=1))

    return np.clip(dist, 0.0, max_range)


class NavEnv(gym.Env):
    """2D lidar goal-navigation env. See module docstring and README."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, render_mode=None, n_obstacles=(5, 8), max_steps=MAX_STEPS,
                 render_size_px=400):
        super().__init__()
        self.render_mode = render_mode
        self.n_obstacles = tuple(n_obstacles)   # inclusive (min, max)
        self.max_steps = max_steps
        self.render_size_px = render_size_px

        # Observation: 48 lidar + goal dist + sin/cos bearing + prev action (2)
        low = np.concatenate([np.zeros(N_RAYS), [0.0], [-1.0, -1.0], [-1.0, -1.0]])
        high = np.concatenate([np.ones(N_RAYS), [1.0], [1.0, 1.0], [1.0, 1.0]])
        self.observation_space = spaces.Box(low.astype(np.float32),
                                            high.astype(np.float32), dtype=np.float32)
        self.action_space = spaces.Box(np.array([-1.0, -1.0], np.float32),
                                       np.array([1.0, 1.0], np.float32), dtype=np.float32)

        self._ray_offsets = np.linspace(0.0, 2.0 * np.pi, N_RAYS, endpoint=False)

        # State (populated in reset)
        self.obstacles = np.zeros((0, 3))
        self.pos = np.zeros(2)
        self.theta = 0.0
        self.goal = np.zeros(2)
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.steps = 0
        self.path_length = 0.0
        self.trajectory = []
        self._last_lidar = np.full(N_RAYS, LIDAR_RANGE)
        self._fig = None
        self.render_title = None   # optional title used by render()

    # ------------------------------------------------------------------
    # Curriculum hook
    # ------------------------------------------------------------------
    def set_obstacle_range(self, lo, hi):
        """Change the (inclusive) number-of-obstacles range for future resets."""
        self.n_obstacles = (int(lo), int(hi))

    # ------------------------------------------------------------------
    # Map generation
    # ------------------------------------------------------------------
    def _free(self, p, obstacles, clearance):
        """True if point p is at least `clearance` from every obstacle edge and wall."""
        if np.any(p < clearance) or np.any(p > MAP_SIZE - clearance):
            return False
        if len(obstacles) == 0:
            return True
        d = np.linalg.norm(obstacles[:, :2] - p, axis=1) - obstacles[:, 2]
        return bool(np.all(d >= clearance))

    def _generate(self):
        rng = self.np_random
        lo, hi = self.n_obstacles
        for _ in range(1000):
            n = int(rng.integers(lo, hi + 1))
            r = rng.uniform(*OBST_R_RANGE, size=n)
            c = rng.uniform(0.0, MAP_SIZE, size=(n, 2))
            obstacles = np.column_stack([c, r]) if n > 0 else np.zeros((0, 3))

            # Sample start and goal in free space, >= 6 m apart.
            for _ in range(200):
                start = rng.uniform(0.0, MAP_SIZE, size=2)
                goal = rng.uniform(0.0, MAP_SIZE, size=2)
                if (np.linalg.norm(goal - start) >= MIN_START_GOAL
                        and self._free(start, obstacles, SPAWN_CLEARANCE)
                        and self._free(goal, obstacles, SPAWN_CLEARANCE)):
                    theta = float(rng.uniform(-np.pi, np.pi))
                    return obstacles, start, goal, theta
        raise RuntimeError("Could not sample a valid map")

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.obstacles, self.pos, self.goal, self.theta = self._generate()
        self.prev_action = np.zeros(2, dtype=np.float32)
        self.steps = 0
        self.path_length = 0.0
        self.trajectory = [self.pos.copy()]
        self._prev_goal_dist = self.goal_distance()
        obs = self._get_obs()
        return obs, self._info(success=False, collision=False)

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        v, w = action_to_vw(action)
        v, w = float(v), float(w)

        # Unicycle kinematics, explicit Euler with dt = 0.1 s.
        self.pos = self.pos + DT * v * np.array([math.cos(self.theta), math.sin(self.theta)])
        self.theta = float(wrap_angle(self.theta + DT * w))
        self.path_length += v * DT
        self.steps += 1
        self.prev_action = action
        self.trajectory.append(self.pos.copy())

        goal_dist = self.goal_distance()
        collision = self.in_collision()
        success = (not collision) and goal_dist < GOAL_TOL

        reward = R_PROGRESS * (self._prev_goal_dist - goal_dist) + R_STEP
        if success:
            reward += R_GOAL
        if collision:
            reward += R_COLLISION
        self._prev_goal_dist = goal_dist

        terminated = bool(success or collision)
        truncated = bool(self.steps >= self.max_steps and not terminated)
        obs = self._get_obs()
        return obs, float(reward), terminated, truncated, self._info(success, collision)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def goal_distance(self):
        return float(np.linalg.norm(self.goal - self.pos))

    def in_collision(self, pos=None):
        p = self.pos if pos is None else pos
        if np.any(p < ROBOT_RADIUS) or np.any(p > MAP_SIZE - ROBOT_RADIUS):
            return True
        if len(self.obstacles) == 0:
            return False
        d = np.linalg.norm(self.obstacles[:, :2] - p, axis=1) - self.obstacles[:, 2]
        return bool(np.any(d < ROBOT_RADIUS))

    def lidar(self):
        angles = self.theta + self._ray_offsets
        return cast_rays(self.pos, angles, self.obstacles)

    def _get_obs(self):
        self._last_lidar = self.lidar()
        delta = self.goal - self.pos
        dist = np.linalg.norm(delta)
        bearing = wrap_angle(math.atan2(delta[1], delta[0]) - self.theta)
        obs = np.concatenate([
            self._last_lidar / LIDAR_RANGE,
            [min(dist / GOAL_DIST_NORM, 1.0)],
            [math.sin(bearing), math.cos(bearing)],
            self.prev_action,
        ]).astype(np.float32)
        return obs

    def get_obs(self):
        """Observation for the current state (used by policy wrappers)."""
        return self._get_obs()

    def _info(self, success, collision):
        return {
            "success": bool(success),
            "is_success": bool(success),   # key SB3's EvalCallback looks for
            "collision": bool(collision),
            "path_length": float(self.path_length),
        }

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def render(self):
        if self.render_mode is None:
            return None
        import matplotlib
        if self.render_mode == "rgb_array":
            matplotlib.use("Agg", force=False)
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle

        if self._fig is None:
            inches = self.render_size_px / 100.0
            self._fig, self._ax = plt.subplots(figsize=(inches, inches), dpi=100)
        fig, ax = self._fig, self._ax
        ax.clear()
        ax.set_xlim(0, MAP_SIZE)
        ax.set_ylim(0, MAP_SIZE)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(2)

        # Lidar rays (from robot centre to hit point)
        angles = self.theta + self._ray_offsets
        ends = self.pos[None, :] + self._last_lidar[:, None] * np.stack(
            [np.cos(angles), np.sin(angles)], axis=1)
        for e, rng_ in zip(ends, self._last_lidar):
            ax.plot([self.pos[0], e[0]], [self.pos[1], e[1]],
                    color="tab:red" if rng_ < LIDAR_RANGE else "tab:orange",
                    lw=0.5, alpha=0.5)
        ax.scatter(ends[:, 0], ends[:, 1], s=3, color="tab:red", zorder=3)

        for cx, cy, r in self.obstacles:
            ax.add_patch(Circle((cx, cy), r, color="0.35", zorder=2))

        traj = np.array(self.trajectory)
        ax.plot(traj[:, 0], traj[:, 1], color="tab:blue", lw=1, alpha=0.7)

        ax.add_patch(Circle(tuple(self.goal), GOAL_TOL, color="tab:green", alpha=0.6, zorder=2))
        ax.add_patch(Circle(tuple(self.pos), ROBOT_RADIUS, color="tab:blue", zorder=4))
        hx = self.pos + 0.35 * np.array([math.cos(self.theta), math.sin(self.theta)])
        ax.plot([self.pos[0], hx[0]], [self.pos[1], hx[1]], color="k", lw=2, zorder=5)

        title = self.render_title if self.render_title is not None else f"step {self.steps}"
        ax.set_title(title, fontsize=10)
        fig.tight_layout()

        if self.render_mode == "rgb_array":
            fig.canvas.draw()
            img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
            return img
        plt.pause(1.0 / self.metadata["render_fps"])
        return None

    def close(self):
        if self._fig is not None:
            import matplotlib.pyplot as plt
            plt.close(self._fig)
            self._fig = None
