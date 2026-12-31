"""
rl_scheduler.py
===============
Runs the trained RL agent (MICAI 2026 paper) as a live scheduler in the twin.

  mode "RL"    the trained agent (ppo_best_s1.zip, the seed used for the paper's main results)
  mode "CMOS"  the rule-based scheduler exactly as the paper compares it with the agent
  mode "FCFS"  first come, first served: the general baseline, also as in the paper

All three run on the paper's own rules (naval_berth_env.py), so they can be compared
with each other. The older simulator in Naval_sim_em_heuristics.py (modes "CMOS_OLD", "FCFS_OLD") uses
other values (half the fatigue, a lunch break without tugs), so its numbers differ.

The object looks like NavalFinalOptimizer to server.py: t, berths, scenario,
shifting, fatigue, delay, emissions, weather_level, weather_rem, step(), run().

The agent is read with NumPy only. PyTorch and Stable-Baselines3 are needed for
training, not here.  Check against the paper:  python test_rl_scheduler.py
"""

import io
import pickle
import zipfile
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np

from naval_berth_env import (FCFSPolicy, GreedyPolicy, N_TUGS, NavalBerthEnv, PIER_CONFIG,
                             VESSEL_SPECS)

AGENT = Path(__file__).resolve().parent / "ppo_best_s1.zip"
MODES = ("RL", "CMOS", "FCFS")

# kg CO2, same values as Naval_sim_em_heuristics.py (shown in the UI only; the agent does not see emissions)
E_IDLE = {'K': 2134, 'F': 1280, 'L': 2560, 'P': 427}            # per hour waiting
E_UNDERWAY = {'K': 12000, 'F': 5760, 'L': 9000, 'P': 1920}      # per hour of shifting


# ── The agent ────────────────────────────────────────────────────────────────

def _read_weights(path):
    """Read the policy weights from a Stable-Baselines3 zip without PyTorch."""
    with zipfile.ZipFile(path) as z:
        inner = zipfile.ZipFile(io.BytesIO(z.read("policy.pth")))
    root = next(n for n in inner.namelist() if n.endswith("data.pkl"))[:-len("data.pkl")]

    def tensor(store, offset, size, stride, *_):
        return np.lib.stride_tricks.as_strided(store[offset:], size, [4 * s for s in stride]).copy()

    class Reader(pickle.Unpickler):                             # accepts float tensors and nothing else
        def find_class(self, module, name):
            known = {"_rebuild_tensor_v2": tensor, "OrderedDict": OrderedDict, "FloatStorage": "float32"}
            if name not in known:
                raise pickle.UnpicklingError(f"unexpected content in {path}: {module}.{name}")
            return known[name]

        def persistent_load(self, pid):
            return np.frombuffer(inner.read(f"{root}data/{pid[2]}"), "<f4")

    return Reader(io.BytesIO(inner.read(root + "data.pkl"))).load()


class RLPolicy:
    """The trained network: 89 inputs, two layers of 256 (tanh), 20 actions. Picks the best allowed action."""

    def __init__(self, path=AGENT):
        w = _read_weights(path)
        self.layers = [(w[f"{n}.weight"], w[f"{n}.bias"]) for n in
                       ("mlp_extractor.policy_net.0", "mlp_extractor.policy_net.2", "action_net")]

    def __call__(self, env):
        x = env._obs()
        for weight, bias in self.layers[:-1]:
            x = np.tanh(weight @ x + bias)
        weight, bias = self.layers[-1]
        return int(np.argmax(np.where(env.action_masks(), weight @ x + bias, -np.inf)))


@lru_cache(maxsize=4)
def load_agent(path=AGENT):
    return RLPolicy(path)


# ── The scheduler ────────────────────────────────────────────────────────────

class PolicyScheduler(NavalBerthEnv):
    """The paper's environment, moved one half-hour tick at a time instead of one decision at a time."""

    def __init__(self, scenario, mode="RL", horizon_h=240, weather_prob=0.0, seed=0, agent=AGENT, weather=None):
        """weather: the level (0-3) of every tick, from the weather app; without it, weather is random as before."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        super().__init__(horizon_h=horizon_h, weather_prob=weather_prob, lunch_break=False)
        self.initial_scenario = [dict(v) for v in scenario]
        self.mode, self.seed = mode, seed
        self.use_weather(weather)
        self.alpha = self.beta = self.gamma = self.delta = 0.25   # operator weights: only CMOS uses them
        self.policy = load_agent(agent) if mode == "RL" else GreedyPolicy() if mode == "CMOS" else FCFSPolicy()
        self.reset()

    def reset(self, *, seed=None, options=None):
        self._rng.seed(self.seed if seed is None else seed)
        self.scenario = [{**v, 'arr_orig': v.get('arr_orig', v['arr']), 'berthed': False} for v in self.initial_scenario]
        self.t = 0
        self.berths = {p: [None] * c['layers'] for p, c in PIER_CONFIG.items()}
        self.tug_free_time = [0] * N_TUGS
        self.shifting = self.night_ops = self.total_ops = 0
        self.fatigue_arr = self.fatigue_dep = self.delay = self.emissions = 0.0
        self.weather_level = self.weather_rem = 0
        self._weather_tick = None
        self._held, self._held_until = 0, 0                     # a level set by the operator, and until when
        self._tick_queue, self._avail_tugs, self._current, self._prev_cost = [], 0, None, 0.0

    # what server.py shows
    @property
    def fatigue(self):
        return self.fatigue_arr + self.fatigue_dep

    def _advance(self):
        """step() below moves the time, not the decision."""

    def _update_weather(self):
        """Once per tick. (The paper's environment also updates it after each decision, which makes storms a little
        shorter; in clear weather there is no difference.)"""
        if self._weather_tick != self.t:
            self._weather_tick = self.t
            if self.weather is None:
                super()._update_weather()
            elif self.t < self._held_until:
                self.weather_level, self.weather_rem = self._held, self._held_until - self.t - 1
            else:
                lv, end = self.weather[self.t], self.t + 1
                while end < len(self.weather) and self.weather[end] == lv:
                    end += 1
                self.weather_level, self.weather_rem = lv, end - self.t - 1

    def use_weather(self, levels):
        """The level of every tick, from now on. None: random weather."""
        if levels is not None and len(levels) < self.T_ticks:
            raise ValueError(f"the weather covers {len(levels) / 2:g} h, but the simulation runs {self.T_ticks // 2} h: "
                             "send a longer piece, or shorten the simulation")
        self.weather = levels

    def hold_weather(self, level, ticks):
        """The operator sets a level for some ticks; after that the loaded weather goes on."""
        self._held, self._held_until = level, self.t + ticks

    def _process_departures(self):
        """The paper's departures, one ship at a time, to know which ship each shift belongs to (for its emissions)."""
        due = sorted((v for layers in self.berths.values() for v in layers if v and v['act_dep'] <= self.t),
                     key=lambda v: VESSEL_SPECS[v['type']]['readiness'], reverse=True)
        when = [v['act_dep'] for v in due]
        for v in due:
            v['act_dep'] = float('inf')                         # hidden until its turn
        for i, v in enumerate(due):
            before, v['act_dep'] = self.shifting, when[i]
            super()._process_departures()
            if self.shifting > before:
                self.emissions += E_UNDERWAY[v['type']] * VESSEL_SPECS[v['type']]['duration']
            when[i], v['act_dep'] = v['act_dep'], float('inf')
        for v, dep in zip(due, when):
            v['act_dep'] = dep

    def step(self, max_h=None):
        """One half-hour tick: departures first, then a berth-or-wait decision for every vessel that is ready."""
        if self.t >= self.T_ticks:
            return
        if self.mode == "CMOS":
            self.policy.beta, self.policy.gamma, self.policy.delta = self.beta, self.gamma, self.delta
        ready = [v for v in self.scenario if not v['berthed'] and v['arr'] == self.t]
        while True:
            self._begin_tick()
            if not self._next_decision_from_queue():
                break
            while True:
                NavalBerthEnv.step(self, self.policy(self))
                if not self._next_decision_from_queue():
                    break
        self._current = None
        self.emissions += sum(E_IDLE[v['type']] * 0.5 for v in ready if not v['berthed'])
        self.t += 1

    def run(self, max_h=None):
        self.reset()
        while self.t < self.T_ticks:
            self.step()
        return self.metrics()
