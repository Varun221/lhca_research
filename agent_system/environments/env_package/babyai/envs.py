import os
import ast
import ray
import gym
import numpy as np
import pandas as pd

from agent_system.environments.env_package.babyai.babyai_env import BabyAI, all_levels, category_of

_DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def _parse_extra_info(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


_SPLIT_FILES = {"train": "train.parquet", "val": "val.parquet"}


def load_split(split):
    """Read the BabyAI parquet and return per-row (data_idx, task_category).

    split: 'train' (1800 rows, all 40 levels) or 'val' (200 rows). Each row's
    interaction_kwargs.data_idx drives the env reset (level = data_idx % 40 + 1,
    seed = data_idx // 40).
    """
    path = os.path.join(_DATA_DIR, _SPLIT_FILES[split])
    df = pd.read_parquet(path, columns=["extra_info"])
    data_idxs, categories = [], []
    for x in df["extra_info"]:
        ei = _parse_extra_info(x)
        ik = ei.get("interaction_kwargs", {})
        data_idxs.append(int(ik["data_idx"]))
        categories.append(ik.get("task_category"))
    return data_idxs, categories


def _level_of(data_idx: int) -> int:
    return data_idx % 40 + 1


def _seed_of(data_idx: int) -> int:
    return data_idx // 40


class BabyAIWorker:
    """Ray remote actor holding one BabyAI instance.

    The level and seed are derived from data_idx exactly as the source env-server:
    game = all_levels[data_idx % 40 + 1], seed = data_idx // 40. The env is (re)built
    on every reset so a worker can be re-pointed at a different data_idx.
    """

    def __init__(self, max_episode_steps):
        self.max_episode_steps = max_episode_steps
        self.env = None

    def _action_space_str(self):
        action_space = "\nAvailable actions: ["
        for action in self.env._get_action_space():
            action_space += "\"" + action + "\", "
        if action_space[-1] != "[":
            action_space = action_space[:-2]
            action_space += "]"
        return action_space

    def reset(self, data_idx):
        self.env = BabyAI(
            max_episode_steps=self.max_episode_steps,
            game_name=all_levels[_level_of(data_idx)],
            seed=_seed_of(data_idx),
        )
        self.env.reset()
        obs = self.env._get_obs() + self._action_space_str()
        info = {
            "goal": self.env._get_goal(),
            "won": False,
            "is_action_valid": True,
            "data_idx": int(data_idx),
            "level": _level_of(data_idx),
        }
        return obs, info

    def step(self, action):
        obs_text, reward, done, infos = self.env.step(action)
        obs = obs_text + self._action_space_str()
        info = {
            "goal": self.env._get_goal(),
            "won": bool(done),
            "is_action_valid": bool(infos.get("action_is_valid", True)),
        }
        return obs, float(reward), bool(done), info


class BabyAIMultiProcessEnv(gym.Env):
    """Ray-based vectorized BabyAI with dataset cycling.

    Holds the full task pool (`data_idxs`) and a fixed set of num_processes =
    env_num * group_n Ray workers. Each reset() hands the workers the next block of
    env_num tasks (each repeated group_n times so a GRPO group shares a task), advancing
    a cursor over a shuffled order of the pool. When the pool is exhausted the order is
    reshuffled and the cursor wraps (a new data-epoch). Envs in the same group share the
    same data_idx.

    Train (is_train=True): shuffle + cycle. Val (is_train=False): fixed — the first
    env_num tasks of the pool, no shuffle, no cycling. If env_num == len(pool) a single
    reset covers the whole pool (used by the one-shot trajectory generator).
    """

    def __init__(self,
                 data_idxs,
                 env_num=None,
                 group_n=1,
                 max_episode_steps=50,
                 resources_per_worker={"num_cpus": 0.1},
                 is_train=True,
                 seed=0):
        super().__init__()

        if not ray.is_initialized():
            ray.init()

        self.is_train = is_train
        self.group_n = group_n
        self.pool = [int(x) for x in data_idxs]
        self.env_num = int(env_num) if env_num is not None else len(self.pool)
        assert self.env_num <= len(self.pool), \
            f"env_num={self.env_num} exceeds task pool size {len(self.pool)}"
        self.num_processes = self.env_num * group_n
        self.max_episode_steps = max_episode_steps

        self._rng = np.random.default_rng(seed)
        self._order = list(range(len(self.pool)))
        if self.is_train:
            self._rng.shuffle(self._order)
        self._cursor = 0
        self.epoch = 0
        self.data_idxs = None  # current block's per-worker data_idx, set each reset()
        self.num_resets = 0

        env_worker = ray.remote(**resources_per_worker)(BabyAIWorker)
        self.workers = [env_worker.remote(self.max_episode_steps) for _ in range(self.num_processes)]

    def _next_block(self):
        n = self.env_num
        if not self.is_train:
            positions = self._order[:n]
        else:
            if self._cursor + n > len(self._order):
                self._rng.shuffle(self._order)
                self._cursor = 0
                self.epoch += 1
            positions = self._order[self._cursor:self._cursor + n]
            self._cursor += n
        return [self.pool[p] for p in positions]

    def step(self, actions):
        assert len(actions) == self.num_processes

        futures = [worker.step.remote(action) for worker, action in zip(self.workers, actions)]
        results = ray.get(futures)
        obs_list, reward_list, done_list, info_list = [], [], [], []
        for (obs, reward, done, info), data_idx in zip(results, self.data_idxs):
            info["data_idx"] = int(data_idx)
            info["level"] = _level_of(data_idx)
            info["category"] = category_of(_level_of(data_idx))
            obs_list.append(obs)
            reward_list.append(reward)
            done_list.append(done)
            info_list.append(info)

        return obs_list, reward_list, done_list, info_list

    def fast_forward(self, n):
        """Advance the task order as if reset() had been called n times (used when resuming)."""
        for _ in range(n):
            self._next_block()
        self.num_resets += n

    def reset(self):
        block = self._next_block()
        self.num_resets += 1
        # per-group data_idx, repeated group_n times to match the worker layout
        self.data_idxs = np.repeat(np.asarray(block, dtype=np.int64), self.group_n).tolist()
        futures = [worker.reset.remote(data_idx) for worker, data_idx in zip(self.workers, self.data_idxs)]
        results = ray.get(futures)
        obs_list, info_list = [], []
        for (obs, info), data_idx in zip(results, self.data_idxs):
            info["data_idx"] = int(data_idx)
            info["level"] = _level_of(data_idx)
            info["category"] = category_of(_level_of(data_idx))
            obs_list.append(obs)
            info_list.append(info)
        return obs_list, info_list

    def close(self):
        for worker in self.workers:
            try:
                ray.kill(worker)
            except Exception:
                pass

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def build_babyai_envs(
        data_idxs,
        env_num=None,
        group_n=1,
        max_episode_steps=50,
        resources_per_worker={"num_cpus": 0.1},
        is_train=True,
        seed=0):
    return BabyAIMultiProcessEnv(
        data_idxs=data_idxs,
        env_num=env_num,
        group_n=group_n,
        max_episode_steps=max_episode_steps,
        resources_per_worker=resources_per_worker,
        is_train=is_train,
        seed=seed,
    )
