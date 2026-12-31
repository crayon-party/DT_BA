"""
Checks that the RL agent in the twin is the paper's agent.

    python test_rl_scheduler.py      (or: python -m pytest test_rl_scheduler.py)

Runs the 25 test cases (seeds 130-154, 240 h, clear weather) tick by tick, as the
twin does, and compares every cost with the paper's saved results in results_clear.csv.
"""

import csv
from pathlib import Path

from naval_berth_env import generate_scenario
from rl_scheduler import PolicyScheduler

HERE = Path(__file__).resolve().parent


def ticks(hours):
    return [{**v, 'arr': v['arr'] * 2, 'arr_orig': v['arr'] * 2} for v in hours]


def run(mode, seed, horizon_h=240, **kw):
    sim = PolicyScheduler(ticks(generate_scenario(horizon_h, seed=seed)), mode=mode, horizon_h=horizon_h, seed=seed, **kw)
    return sim.run()


def compare(file, horizon_h=240):
    with open(HERE / file) as f:
        saved = {int(float(r['seed'])): r for r in csv.DictReader(f)}
    rows = []
    for seed, r in saved.items():
        for mode, col in (("RL", "DRL"), ("CMOS", "Greedy"), ("FCFS", "FCFS")):
            m = run(mode, seed, horizon_h)
            assert abs(m['obj_full'] - float(r[f'{col}_obj'])) < 0.05, f"{file}, case {seed}, {mode}: {m['obj_full']} instead of {r[f'{col}_obj']}"
            assert m['shifting'] == int(float(r[f'{col}_shift'])) and abs(m['delay_h'] - float(r[f'{col}_delay'])) < 0.05
            rows.append((mode, m['obj_full']))
    return {mode: sum(c for k, c in rows if k == mode) / len(saved) for mode in ("RL", "CMOS", "FCFS")}


def test_clear_weather():
    mean = compare("results_clear.csv")
    assert round(mean["RL"], 1) == 504.7 and round(mean["CMOS"], 1) == 778.2


def test_other_horizons():
    compare("results_h168.csv", 168)
    compare("results_h336.csv", 336)


def test_storms_are_the_same_for_all_and_repeatable():
    seen = {}
    for mode in ("RL", "CMOS", "FCFS", "RL"):
        sim = PolicyScheduler(ticks(generate_scenario(240, seed=130)), mode=mode, seed=130, weather_prob=0.05)
        levels = []
        while sim.t < sim.T_ticks:
            sim.step()
            levels.append(sim.weather_level)
        assert any(levels)
        seen.setdefault("weather", levels)
        assert levels == seen["weather"]
        assert seen.setdefault(mode, sim.metrics()) == sim.metrics()


if __name__ == "__main__":
    print("Mean cost of the paper's 25 test cases, run through the twin:", {k: round(v, 1) for k, v in compare("results_clear.csv").items()})
    test_other_horizons()
    test_storms_are_the_same_for_all_and_repeatable()
    print("All the same as the paper's saved results.")
