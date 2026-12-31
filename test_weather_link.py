"""
Checks that the twin follows the weather it is given.  python test_weather_link.py  (or with pytest)
Uses made-up weather, no site data. The weather app does not have to be open.
"""

import copy

import weather_link
from naval_berth_env import VESSEL_SPECS, generate_scenario
from rl_scheduler import PolicyScheduler
from test_rl_scheduler import ticks

MODES = ("RL", "CMOS", "FCFS")


def week(levels, step=30, start="06-01 00:00"):
    rows = [dict(step=i, local=f"tick {i}", utc="", wind_kt=10.0 * lv, gust_kt=12.0 * lv, hs_m=1.0 * lv, level=lv, storm="") for i, lv in enumerate(levels)]
    return dict(format=weather_link.FORMAT, site="T", scenario="test", strength=1.0, year=0, start_local=start, step_minutes=step, weather=rows, storms=[])


def storm(hours=240):
    """Clear, then a typhoon from hour 60 to 100: level 1, 2, 3, 2, 1."""
    lv = [0] * (hours * 2)
    for a, b, x in ((60, 100, 1), (68, 92, 2), (74, 86, 3)):
        lv[a * 2:b * 2] = [x] * ((b - a) * 2)
    return lv


def sim(mode, weather, seed=130, horizon_h=240, **kw):
    return PolicyScheduler(ticks(generate_scenario(horizon_h, seed=seed)), mode=mode, horizon_h=horizon_h, seed=seed, weather=weather, **kw)


def test_clear_week_is_the_paper():
    for mode in MODES:
        for seed in range(130, 155):
            assert sim(mode, [0] * 480, seed).run() == sim(mode, None, seed).run()


def test_every_tick_follows_the_weather_and_nobody_moves_above_their_limit():
    lv = storm()
    for mode in MODES:
        for seed in range(130, 155):
            s = sim(mode, lv, seed)
            while s.t < s.T_ticks:
                t = s.t
                before = {v['id']: v for layers in s.berths.values() for v in layers if v}
                s.step()
                after = {v['id']: v for layers in s.berths.values() for v in layers if v}
                assert s.weather_level == lv[t]
                for i in before.keys() ^ after.keys():
                    v = before.get(i) or after[i]
                    assert lv[t] <= VESSEL_SPECS[v['type']]['weather_limit'], f"{i} moved at level {lv[t]}"
                if lv[t] == 3:
                    assert before.keys() == after.keys()


def test_operator_level_wins_for_its_time():
    s = sim("RL", storm())
    for _ in range(10):
        s.step()
    s.hold_weather(2, 6)
    seen = []
    for _ in range(8):
        s.step()
        seen.append(s.weather_level)
    assert seen == [2] * 6 + [0] * 2


def test_too_short_or_wrong_weather_is_refused():
    for bad in (lambda: sim("RL", [0] * 336), lambda: weather_link.check(week([0], step=60)), lambda: weather_link.check(week([0], start="06-01 09:00")),
                lambda: weather_link.check({"hello": 1}), lambda: weather_link.check([])):
        try:
            bad()
        except (ValueError, weather_link.WeatherError):
            continue
        raise AssertionError("this should have been refused")


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok ", name[5:].replace("_", " "))
    clear, typhoon = [0] * 480, storm()
    print("\nMean cost over the paper's 25 cases (made-up storm of 40 h):")
    for mode in MODES:
        c = [sum(sim(mode, w, s).run()['obj_full'] for s in range(130, 155)) / 25 for w in (clear, typhoon)]
        print(f"  {mode:<5} clear {c[0]:7.1f}   storm {c[1]:7.1f}")
