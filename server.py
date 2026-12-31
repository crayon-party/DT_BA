"""
Naval Berth Allocation — FastAPI Server  (Phase 2)
===================================================
Session-based FastAPI server for the Naval Berth Digital Twin.
Unity drives everything via plain HTTP (UnityWebRequest) — no WebSocket needed.

Architecture
------------
  Unity (UnityWebRequest)
        |
        | HTTP POST/GET
        v
  FastAPI server  (this file)
        |
        +---> PolicyScheduler      (rl_scheduler.py)    RL, CMOS, FCFS; stateful per-session
        +---> NavalFinalOptimizer  (Naval_sim_em_heuristics.py)  older rules: CMOS_OLD, FCFS_OLD
        +---> build_milp()         (naval_milp_benchmark.py)  stateless, optional

Endpoints
---------
  GET    /health                      Server alive + capability check
  POST   /init_scenario               Create (or re-init) a session from Unity state
  GET    /state/{session_id}          Full snapshot for a session
  GET    /timeline/{session_id}       Weather level of every half hour
  POST   /step_forward                Advance one session by N ticks
  POST   /weather/collect             Collect the week sent from the weather app again (new weeks are picked up by themselves)
  GET    /weather                     What new simulations will use
  DELETE /weather                     Back to random weather
  POST   /set_weather                 Inject weather event into a session
  POST   /set_uncertainty             Update uncertainty params (applied on next init)
  POST   /run_full                    Run solver(s) to completion
  POST   /solve_milp                  Run MILP, return optimal schedule
  POST   /compare                     RL + CMOS + FCFS + MILP on same scenario
  GET    /sweep                       Benchmark N seeds, download CSV
  DELETE /session/{session_id}        Remove a session from memory

Run
---
  pip install fastapi uvicorn
  python naval_api_server.py
  python naval_api_server.py --port 9000 --reload

Docs (auto-generated):
  http://localhost:8000/docs
"""

from __future__ import annotations

import argparse
import copy
import csv
import io
import random
import sys
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Import the older simulator  (CMOS_OLD, FCFS_OLD)
# ---------------------------------------------------------------------------
try:
    from Naval_sim_em_heuristics import NavalFinalOptimizer
except ImportError:
    try:
        from Naval_sim_emissions import NavalFinalOptimizer
    except ImportError:
        print("[ERROR] Could not import NavalFinalOptimizer.")
        print("        Place Naval_sim_core.py alongside this file.")
        sys.exit(1)

# ---------------------------------------------------------------------------
# Import MILP (optional)
# ---------------------------------------------------------------------------
try:
    from naval_milp_benchmark import build_milp, generate_scenario as generate_milp_scenario
    MILP_AVAILABLE = True
except ImportError as e:
    MILP_AVAILABLE = False
    print(f"[WARN] MILP not loaded ({e}) — /solve_milp, /compare and /sweep disabled.")

# ---------------------------------------------------------------------------
# Import the RL agent (optional) — modes "RL", "CMOS" and "FCFS", see rl_scheduler.py
# ---------------------------------------------------------------------------
try:
    from rl_scheduler import AGENT, MODES as RL_MODES, PolicyScheduler
    RL_AVAILABLE = AGENT.exists()
    if not RL_AVAILABLE:
        print(f"[WARN] {AGENT.name} not found — mode 'RL' disabled.")
except ImportError as e:
    RL_AVAILABLE, RL_MODES = False, ()
    print(f"[WARN] RL agent not loaded ({e}) — modes 'RL', 'CMOS' and 'FCFS' disabled.")

import weather_link

# The week collected from the weather app. None: weather is random, as before.
_weather: Optional[Dict[str, Any]] = None
_weather_seen: Any = None        # when the last week that was looked at was sent
_weather_asked: float = 0.0      # when the app was last asked
_app_on: bool = False            # did the app answer the last time
_week_there: bool = False        # and is the week above still in it: only then a new scenario uses it
WEATHER_EVERY_S = 2.0


def refresh_weather(now: bool = False) -> None:
    """Pick up a newly sent week from the weather app, if there is one. Without the app nothing changes."""
    global _weather, _weather_seen, _weather_asked, _app_on, _week_there
    if not now and time.time() - _weather_asked < WEATHER_EVERY_S:
        return
    _weather_asked = time.time()
    try:
        week = weather_link.fetch(timeout=1)
        _app_on = True
        sent = week.get("sent") if isinstance(week, dict) else None
        if sent != _weather_seen:
            _weather_seen = sent
            _week_there = False
            _weather = weather_link.check(week)
            log_weather()
        _week_there = _weather is not None and _weather.get("sent") == sent
    except weather_link.NothingThere as e:
        _app_on, _week_there = e.app_on, False
    except weather_link.WeatherError as e:
        print(f"[naval-api] WEATHER | not used: {e}")


def log_weather() -> None:
    s = weather_link.summary(_weather)
    bad = {k: v for k, v in s["hours_at_level"].items() if k != "0" and v}
    print(f"[naval-api] WEATHER | site {s['site']}, {s['scenario']}, from {s['start']}, {s['hours']:g} h | "
          + (f"hours at level {bad}" if bad else "clear all week, so nothing will change in the twin"))


# ===========================================================================
# Problem constants
# ===========================================================================

VESSEL_SPECS: Dict[str, Any] = {
    "K": {"readiness": 94, "fatigue": 8.0, "stay_range": (72,  96),  "tugs": 2,
          "weather_limit": 2, "cycle": 504, "count": 3,  "assigned_piers": ["P1","P2","P7","P8"]},
    "F": {"readiness": 79, "fatigue": 4.0, "stay_range": (96,  168), "tugs": 1,
          "weather_limit": 1, "cycle": 336, "count": 5,  "assigned_piers": ["P4","P5","P6"]},
    "L": {"readiness": 63, "fatigue": 6.0, "stay_range": (168, 168), "tugs": 2,
          "weather_limit": 1, "cycle": 168, "count": 4,  "assigned_piers": ["P1","P2","P7","P8"]},
    "P": {"readiness": 31, "fatigue": 1.0, "stay_range": (96,  144), "tugs": 1,
          "weather_limit": 0, "cycle": 240, "count": 12, "assigned_piers": ["P3","P4","P5","P6"]},
}

DEFAULT_HORIZON_H = 168
DEFAULT_SEED      = 42

# Operational uncertainty params — updated live via /set_uncertainty
_uncertainty: Dict[str, Any] = {
    "weather_prob":     0.05,   # P(weather event per tick)
    "stay_noise_frac":  0.10,   # +/- fraction noise on stay duration
    "arrival_jitter":   0,      # +/- ticks of arrival time noise
    "tug_failure_prob": 0.0,    # P(a tug unavailable per tick)
}


# ===========================================================================
# Scenario generators
# ===========================================================================

def build_scenario(
    horizon_h: int = DEFAULT_HORIZON_H,
    seed: int = DEFAULT_SEED,
    vessel_counts: Dict[str, int] = None,   # override per-type counts e.g. {"K":2,"P":20}
) -> List[Dict[str, Any]]:
    """
    Procedurally generate a vessel manifest for the simulators (half-hour ticks).
    Respects current _uncertainty params (stay_noise_frac, arrival_jitter).
    vessel_counts overrides the default count for each vessel type.
    """
    random.seed(seed)
    scenario: List[Dict[str, Any]] = []
    for vtype, info in VESSEL_SPECS.items():
        count = (vessel_counts or {}).get(vtype, info["count"])
        for i in range(count):
            curr_h = random.randint(0, min(info["cycle"], horizon_h))
            while curr_h < horizon_h:
                stay = random.randint(*info["stay_range"])
                noise = _uncertainty["stay_noise_frac"]
                if noise > 0:
                    stay = max(1, int(stay * (1 + random.uniform(-noise, noise))))
                arr_tick = curr_h * 2
                jitter = _uncertainty["arrival_jitter"]
                if jitter > 0:
                    arr_tick = max(0, arr_tick + random.randint(-jitter, jitter))
                scenario.append({
                    "id":       f"{vtype}{i}_{curr_h}",
                    "type":     vtype,
                    "arr":      arr_tick,
                    "arr_orig": arr_tick,
                    "stay":     stay,
                })
                curr_h += info["cycle"]
    return sorted(scenario, key=lambda v: v["arr"])


def build_milp_scenario(
    horizon_h: int = DEFAULT_HORIZON_H,
    seed: int = DEFAULT_SEED,
) -> List[Dict[str, Any]]:
    """Generate a vessel manifest in MILP format (arr and stay in hours), the same one as in the paper."""
    return generate_milp_scenario(horizon_h=horizon_h, seed=seed)


# The older simulator (half the fatigue, a lunch break without tugs), only for reproducing earlier results.
# The names on the right are its own; its "GA" is the older CMOS, it was never a genetic algorithm.
OLD_MODES = {"CMOS_OLD": "GA", "FCFS_OLD": "FCFS"}


def mode_name(mode: str) -> str:
    """"GA" is what scenes saved in Unity may still send for CMOS."""
    return "CMOS" if mode == "GA" else mode


def make_sim(scenario: List[Dict], mode: str, horizon_h: int, seed: int, weather_prob: Optional[float] = None,
             weather: Optional[Dict[str, Any]] = None):
    """The simulator for a mode: "RL", "CMOS" and "FCFS" on the MICAI paper's rules, "CMOS_OLD" / "FCFS_OLD" on the older ones.
    weather is a week from the weather app; the older modes cannot use it and keep their random weather."""
    mode = mode_name(mode)
    if mode in OLD_MODES:
        return NavalFinalOptimizer(scenario, mode=OLD_MODES[mode], record_log=False)
    if mode not in ("RL", "CMOS", "FCFS"):
        raise ValueError(f"unknown mode '{mode}': use RL, CMOS, FCFS, CMOS_OLD or FCFS_OLD")
    if mode not in RL_MODES or (mode == "RL" and not RL_AVAILABLE):
        raise RuntimeError(f"mode '{mode}' is not available, see the message at server start")
    return PolicyScheduler(scenario, mode=mode, horizon_h=horizon_h, seed=seed,
                           weather_prob=_uncertainty["weather_prob"] if weather_prob is None else weather_prob,
                           weather=weather_link.levels(weather) if weather else None)


def against_milp(milp_scenario: List[Dict], horizon_h: int, seed: int) -> Dict[str, Dict[str, float]]:
    """RL, CMOS and FCFS on a MILP scenario, in clear weather because the MILP has no weather."""
    scenario = [{"id": v["id"], "type": v["type"], "arr": v["arr"] * 2, "arr_orig": v["arr"] * 2,
                 "stay": v["stay"]} for v in milp_scenario]
    out = {}
    for mode in ("RL", "CMOS", "FCFS") if RL_AVAILABLE else ("CMOS", "FCFS"):
        sim = make_sim(scenario, mode, horizon_h, seed, weather_prob=0.0)
        sim.run()
        out[mode] = {"shifting": sim.shifting, "fatigue": round(sim.fatigue, 2), "delay": round(sim.delay, 2),
                     "combined": round(sim.shifting + sim.fatigue + sim.delay, 2)}
    return out


def percent(val: float, ref: float) -> Optional[float]:
    """How far val is above ref, in percent of ref."""
    return round((val - ref) / ref * 100, 1) if ref and ref > 0 else None


# ===========================================================================
# Canonical snapshot serialiser  (snapshot_to_dict)
# ===========================================================================

def snapshot_to_dict(sim: NavalFinalOptimizer, session_id: str = "",
                     horizon_h: int = DEFAULT_HORIZON_H) -> Dict[str, Any]:
    """
    Convert a live NavalFinalOptimizer to a fully JSON-serialisable dict.

    Attribute mapping (Naval_sim_core.py):
      sim.scenario      - vessel list (use this, not sim.vessels)
      sim.berths        - {pier: [occupant|None, ...]}
      sim.t             - current tick (half-hours)
      sim.weather_level - 0-3
      sim.weather_rem   - ticks remaining
      sim.shifting      - shift count
      sim.fatigue       - cumulative float
      sim.delay         - cumulative float in hours (each half-hour tick of waiting adds 0.5)
      finished          - sim.t >= horizon_h * 2  (no is_finished() method)
    """
    # Berth occupancy
    berths: List[Dict] = []
    for pier, layers in sim.berths.items():
        for layer_idx, occupant in enumerate(layers):
            berths.append({
                "pier":        pier,
                "layer":       layer_idx,
                "vessel_id":   occupant["id"]   if occupant else None,
                "vessel_type": occupant["type"] if occupant else None,
                "occupied":    occupant is not None,
            })

    # Build set of currently berthed vessel ids for status tagging
    berthed_ids = {
        occ["id"]
        for layers in sim.berths.values()
        for occ in layers if occ is not None
    }

    # Vessel list lives in sim.scenario
    vessels: List[Dict] = []
    for v in sim.scenario:
        if v["id"] in berthed_ids:
            status = "berthed"
        elif v.get("arr", 0) > sim.t or "act_dep" not in v:   # no departure time yet: still waiting for a berth
            status = "queued"
        else:
            status = "departed"
        vessels.append({
            "id":       v["id"],
            "type":     v["type"],
            "status":   status,
            "arr_tick": v["arr"],
            "arr_h":    v["arr"] // 2,
            "stay_h":   v["stay"],
            "due_tick": v.get("arr_orig", v["arr"]),            # when it wanted to come in
            "dep_tick": v["act_dep"] if v["id"] in berthed_ids else -1,   # when it leaves, as planned now
        })

    finished = sim.t >= horizon_h * 2  # matches Naval_sim_core.is_finished(max_h=horizon_h)

    return {
        "session_id":    session_id,
        "tick":          sim.t,
        "time_h":        round(sim.t / 2, 2),
        "weather_level": sim.weather_level,
        "weather_rem":   sim.weather_rem,
        "finished":      finished,
        "metrics": {
            "shifting":  sim.shifting,
            "fatigue":   round(sim.fatigue, 2),
            "delay":     round(sim.delay, 2),
            "emissions": round(getattr(sim, "emissions", 0.0) / 1000, 2),  # kg → tonnes
            "combined":  round(sim.shifting + sim.fatigue + sim.delay, 2),
        },
        "berths":  berths,
        "vessels": vessels,
        "tugs":    [int(sim.weather_level < 3 and not 0 < sim.t <= f) for f in sim.tug_free_time],   # 1: ready, 0: at work in the last half hour, or stopped
    }


# ===========================================================================
# Session store
# ===========================================================================

class Session:
    """Wraps a live simulator with its associated metadata."""

    def __init__(self, session_id: str, scenario: List[Dict], horizon_h: int,
                 seed: int, mode: str,
                 alpha: float = 0.25, beta: float = 0.25,
                 gamma: float = 0.25, delta: float = 0.25,
                 weather: Optional[Dict[str, Any]] = None):
        """weather: a week from the weather app; without it, weather is random."""
        self.session_id = session_id
        self.scenario   = scenario
        self.horizon_h  = horizon_h
        self.seed       = seed
        self.mode       = mode
        self.sim        = make_sim(scenario, mode, horizon_h, seed, weather=weather)
        self.weather    = weather if getattr(self.sim, "weather", None) else None
        self.refused    = None
        self.known_week = _weather           # only a week sent after this moment changes the run
        self.seen: List[int] = []            # the level of every half hour so far
        self.weather_version = 0             # goes up when the weather ahead changes
        self.before_event = None             # to undo the last weather event
        self.sim.alpha  = alpha
        self.sim.beta   = beta
        self.sim.gamma  = gamma
        self.sim.delta  = delta
        self.created_at = time.time()

    def step(self):
        self.sim.step()
        self.seen.append(self.sim.weather_level)

    def timeline(self) -> Dict[str, Any]:
        """The level of every half hour: what happened, then what is known to come (-1: not known)."""
        t, end = self.sim.t, self.horizon_h * 2
        ahead = [-1] * end
        if self.weather:
            ahead = weather_link.levels(self.weather)[:end]
            for i in range(t, min(end, self.sim._held_until)):
                ahead[i] = self.sim._held
        else:                                                   # random weather: only how long the current level lasts
            for i in range(t, min(end, t + self.sim.weather_rem)):
                ahead[i] = self.sim.weather_level
        return {"version": self.weather_version, "levels": (self.seen + ahead[len(self.seen):])[:end],
                "storms": [{"storm": s["storm"], "tick": s["closest_step"], "max_level": s["max_level"],
                            **weather_link.peak(self.weather, s["closest_step"])}
                           for s in self.weather["storms"] if 0 <= s["closest_step"] < end] if self.weather else []}

    def set_weights(self, alpha: float, beta: float, gamma: float, delta: float):
        """Update operator weights on the running sim."""
        self.sim.alpha = alpha
        self.sim.beta  = beta
        self.sim.gamma = gamma
        self.sim.delta = delta

    def remember(self):
        """Keep the simulation as it is now, so the next weather event can be undone."""
        same = [x for x in (getattr(self.sim, "policy", None), getattr(self.sim, "weather", None)) if x is not None]
        self.before_event = (copy.deepcopy(self.sim, {id(x): x for x in same}), list(self.seen))

    def undo(self):
        self.sim, self.seen = self.before_event
        self.before_event = None
        self.weather_version += 1

    def follow_weather(self):
        """A running simulation goes on in a newly sent week, from its current half hour."""
        if _weather is None or self.known_week is _weather or not hasattr(self.sim, "use_weather"):
            return
        try:
            self.sim.use_weather(weather_link.levels(_weather))
            self.weather = self.known_week = _weather
            self.weather_version += 1
            print(f"[naval-api] SESSION {self.session_id[:8]}... | new weather from hour {self.sim.t / 2:g}")
        except ValueError as e:
            if self.refused is not _weather:
                self.refused = _weather
                print(f"[naval-api] SESSION {self.session_id[:8]}... | keeps its weather: {e}")

    def snapshot(self) -> Dict[str, Any]:
        snap = snapshot_to_dict(self.sim, self.session_id, self.horizon_h)
        snap.update(horizon_h=self.horizon_h, mode=self.mode, seed=self.seed, feed=_app_on, weather_version=self.weather_version,
                    weights=[self.sim.alpha, self.sim.beta, self.sim.gamma, self.sim.delta])
        if self.weather:                                        # the last simulated tick; its level can differ if the operator set one
            snap["weather"] = {"site": self.weather["site"], **weather_link.now(self.weather, self.sim.t - 1)}
        return snap


# Module-level session store
_sessions: Dict[str, Session] = {}


def _get_session(session_id: str) -> Session:
    if session_id not in _sessions:
        raise HTTPException(404, f"Session '{session_id}' not found. "
                                 "Call /init_scenario first.")
    return _sessions[session_id]


# ===========================================================================
# Pydantic models
# ===========================================================================

class UnityState(BaseModel):
    """
    Primary Unity -> server message.  Mirrors your original UnityState class
    with additions for session management and solver selection.

    Vessel tick format: {"id":"K0_0", "type":"K", "arr":0, "arr_orig":0, "stay":144}
    Leave `scenario` empty to auto-generate from seed.
    """
    scenario:         List[Dict[str, Any]] = Field(default_factory=list)
    horizon_h:        int                  = Field(DEFAULT_HORIZON_H)
    seed:             int                  = Field(DEFAULT_SEED)
    mode:             str                  = Field("CMOS", description="'RL' (trained agent), 'CMOS' or 'FCFS'; 'CMOS_OLD' / 'FCFS_OLD': older rules")
    vessel_counts:    Optional[Dict[str, int]] = Field(None,
                          description="Override vessel count per type e.g. {K:2, F:8, L:4, P:20}")
    current_time:     int                  = Field(0, ge=0,
                                                   description="Fast-forward to this tick")
    weather_override: Optional[int]        = Field(None, ge=0, le=3,
                                                   description="Immediately set weather level")
    force_recalc:     bool                 = Field(False,
                                                   description="Destroy and recreate session")
    session_id:       Optional[str]        = Field(None,
                                                   description="Reuse this ID (or new UUID)")
    same_weather_as:  Optional[str]        = Field(None,
                                                   description="Reset: the session to repeat, with the same weather, also when the weather app is closed")
    weather:          Optional[str]        = Field(None, pattern="^(random|feed)$",
                                                   description="'random', or 'feed' for the week in weather_pick; left out: the week sent last from the app, if it is open")
    weather_pick:     Optional[Dict[str, Any]] = Field(None,
                                                   description='e.g. {"site":"A","scenario":"real","strength":1,"year":2003,"start":"09-10"}')
    weights:          Optional[List[float]] = Field(None, min_length=4, max_length=4,
                                                   description="Starting priorities: shifting, fatigue, delay, emissions")


class StepRequest(BaseModel):
    session_id: str
    ticks: int = Field(1, ge=1, le=4800)


class WeatherRequest(BaseModel):
    session_id: str
    level:      int   = Field(..., ge=0, le=3)
    duration_h: float = Field(4.0, gt=0)


class WeatherEventRequest(BaseModel):
    """Operator-triggered weather change — reschedules the affected vessels."""
    session_id:  str
    level:       int   = Field(..., ge=0, le=3)
    duration_h:  float = Field(8.0, gt=0)


class WeightRequest(BaseModel):
    """Operator priority weights for the multi-objective CMOS fitness function (RL and FCFS do not use them)."""
    session_id: str
    alpha: float = Field(0.25, ge=0.0, le=1.0, description="Shifting weight")
    beta:  float = Field(0.25, ge=0.0, le=1.0, description="Fatigue weight")
    gamma: float = Field(0.25, ge=0.0, le=1.0, description="Delay weight")
    delta: float = Field(0.25, ge=0.0, le=1.0, description="Emission weight")


class UncertaintyRequest(BaseModel):
    weather_prob:     Optional[float] = Field(None, ge=0.0, le=1.0)
    stay_noise_frac:  Optional[float] = Field(None, ge=0.0, le=1.0)
    arrival_jitter:   Optional[int]   = Field(None, ge=0)
    tug_failure_prob: Optional[float] = Field(None, ge=0.0, le=1.0)


class RunFullRequest(BaseModel):
    horizon_h: int                        = Field(DEFAULT_HORIZON_H)
    seed:      int                        = Field(DEFAULT_SEED)
    solver:    str                        = Field("CMOS",
                                                  description="'RL' | 'CMOS' | 'FCFS' | 'ALL' (these three) | 'CMOS_OLD' | 'FCFS_OLD' (older rules)")
    vessels:   Optional[List[Dict[str, Any]]] = None


class MilpRequest(BaseModel):
    horizon_h:    int                        = Field(DEFAULT_HORIZON_H)
    seed:         int                        = Field(DEFAULT_SEED)
    time_limit_s: int                        = Field(120)
    vessels:      Optional[List[Dict[str, Any]]] = None


class CompareRequest(BaseModel):
    horizon_h:    int = Field(DEFAULT_HORIZON_H)
    seed:         int = Field(DEFAULT_SEED)
    time_limit_s: int = Field(120)


# ===========================================================================
# App
# ===========================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"[naval-api] Starting. MILP available: {MILP_AVAILABLE}")
    yield
    print("[naval-api] Shutdown.")


app = FastAPI(
    title="Naval Berth Digital Twin API",
    version="2.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ===========================================================================
# Housekeeping
# ===========================================================================

@app.get("/health", tags=["Housekeeping"])
def health():
    """Liveness check. Unity polls this on scene start."""
    return {
        "status":      "ok",
        "version":     "2.1.0",
        "milp":        MILP_AVAILABLE,
        "rl":          RL_AVAILABLE,
        "weather":     "app" if _week_there else "random",
        "sessions":    len(_sessions),
        "uncertainty": _uncertainty,
    }


@app.delete("/session/{session_id}", tags=["Housekeeping"])
def delete_session(session_id: str):
    """Remove a session (call when Unity unloads a scene)."""
    if session_id not in _sessions:
        raise HTTPException(404, f"Session '{session_id}' not found.")
    del _sessions[session_id]


@app.delete("/sessions/all", tags=["Housekeeping"])
def delete_all_sessions():
    """Clear all sessions — call on Unity scene load to avoid accumulation."""
    count = len(_sessions)
    _sessions.clear()
    return {"ok": True, "deleted": count}
    return {"ok": True, "deleted": session_id, "remaining": len(_sessions)}


# ===========================================================================
# Simulation control
# ===========================================================================

@app.post("/init_scenario", tags=["Simulation"])
def init_scenario(state: UnityState):
    """
    Create (or re-initialise) a simulation session.

    This is the primary Unity entry point — mirrors the original `init_scenario`.
    Called at scene start, on scenario changes, or on environment overrides
    (corresponds to `OnEnvironmentChange()` in the original C# client).

    Session lifecycle:
    - `session_id` omitted → fresh UUID generated and returned.
    - `session_id` exists + `force_recalc=False` → existing session returned (idempotent).
    - `force_recalc=True` → session destroyed and recreated from scratch.
    - `current_time > 0` → sim fast-forwarded to that tick before returning.
    """
    sid = state.session_id or str(uuid.uuid4())

    if sid in _sessions and not state.force_recalc:
        return {"session_id": sid, "reused": True,
                "state": _sessions[sid].snapshot()}

    if state.weather == "feed":
        pick_weather(state.weather_pick or {}, state.horizon_h)
    refresh_weather(now=True)
    before = _sessions.get(state.same_weather_as or "")
    weather = before.weather if before else None if state.weather == "random" else _weather if _week_there else None
    total = sum(state.weights or [])
    alpha, beta, gamma, delta = [w / total for w in state.weights] if total > 0 else [0.25] * 4
    scenario = state.scenario if state.scenario else build_scenario(
        state.horizon_h, state.seed, state.vessel_counts)

    try:
        session = Session(
            session_id=sid,
            scenario=scenario,
            horizon_h=state.horizon_h,
            seed=state.seed,
            mode=mode_name(state.mode),
            alpha=alpha, beta=beta, gamma=gamma, delta=delta,
            weather=weather,
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, f"Failed to create session: {e}")

    # Fast-forward  (Unity warm-start)
    if state.current_time > 0:
        for _ in range(state.current_time):
            if session.sim.t >= session.horizon_h * 2:
                break
            session.step()

    # Immediate weather override  (Unity sensor / UI input)
    if state.weather_override is not None:
        session.sim.weather_level = state.weather_override

    _sessions[sid] = session

    # Count vessels by type for debug log
    from collections import Counter
    type_counts = dict(Counter(v["type"] for v in scenario))
    counts_str = "  ".join(f"{k}:{v}" for k, v in sorted(type_counts.items()))
    print(f"[naval-api] NEW SESSION {sid[:8]}... | "
          f"{len(scenario)} vessels ({counts_str}) | "
          f"horizon={state.horizon_h}h | seed={state.seed} | mode={session.mode} | "
          f"weather={'app, site ' + session.weather['site'] if session.weather else 'random'}")

    return {
        "session_id":   sid,
        "reused":       False,
        "vessels":      len(scenario),
        "vessel_counts": type_counts,   # e.g. {"K":3,"F":5,"L":4,"P":12}
        "horizon_h":    state.horizon_h,
        "seed":         state.seed,
        "mode":         session.mode,
        "state":        session.snapshot(),
    }


@app.get("/state/{session_id}", tags=["Simulation"])
def get_state(session_id: str):
    """Return a full snapshot (snapshot_to_dict) for the session."""
    return _get_session(session_id).snapshot()


@app.get("/timeline/{session_id}", tags=["Simulation"])
def get_timeline(session_id: str):
    """The weather level of every half hour of the simulation, for the timeline. Ask again when weather_version changes."""
    return _get_session(session_id).timeline()


@app.post("/step_forward", tags=["Simulation"])
def step_forward(req: StepRequest):
    """
    Advance a session by `ticks` half-hour steps.

    Maps to the original StepSimulation() coroutine in AllocatorAPIClient.
    Returns snapshot_to_dict — Unity parses this and calls UpdateVisualization().
    """
    session = _get_session(req.session_id)
    refresh_weather()
    session.follow_weather()
    if session.sim.t >= session.horizon_h * 2:
        return {"finished": True, "state": session.snapshot()}
    try:
        for _ in range(req.ticks):
            if session.sim.t >= session.horizon_h * 2:
                break
            session.step()
        return {"finished": session.sim.t >= session.horizon_h * 2, "state": session.snapshot()}
    except Exception as e:
        raise HTTPException(500, str(e))


def pick_weather(pick: Dict[str, Any], hours: int) -> None:
    """Have the weather app send the chosen week, for a new scenario."""
    global _weather, _weather_seen, _week_there
    try:
        week = weather_link.choose(pick, hours)
        if week["steps"] < hours * 2:
            raise weather_link.WeatherError(f"The weather ends after {week['hours']} h, before the run does. Pick an earlier start date")
    except KeyError as e:
        raise HTTPException(400, f"The weather needs a {e.args[0]}")
    except weather_link.WeatherError as e:
        raise HTTPException(400, str(e))
    _weather, _weather_seen, _week_there = week, week.get("sent"), True
    log_weather()


@app.get("/weather/options", tags=["Weather app"])
def weather_options():
    """The sites and scenarios of the weather app, for the New scenario window."""
    try:
        return weather_link.options()
    except weather_link.WeatherError as e:
        raise HTTPException(503, str(e))


@app.get("/weather/storms", tags=["Weather app"])
def weather_storms(site: str, scenario: str, year: int, strength: float = 1.0):
    """The typhoons in one year, to pick a start date."""
    try:
        return {"storms": weather_link.storms_of(site, scenario, strength, year)}
    except weather_link.WeatherError as e:
        raise HTTPException(400, str(e))


@app.post("/weather/collect", tags=["Weather app"])
def collect_weather(twin: str = Query("berth-twin", pattern="^[a-z0-9-]+$", description="the twin's name in the weather app's link")):
    """
    Collect the week that was sent to this twin in the weather app, and say why if that is not possible.

    Not needed normally: the twin picks up a newly sent week by itself, for new and running simulations.
    Use it to load the same week again after DELETE /weather.
    """
    global _weather, _weather_seen, _week_there
    try:
        _weather = weather_link.collect(twin)
    except weather_link.WeatherError as e:
        raise HTTPException(409, str(e))
    _weather_seen = _weather.get("sent")
    _week_there = True
    log_weather()
    return {"ok": True, "weather": weather_link.summary(_weather)}


@app.get("/weather", tags=["Weather app"])
def get_weather():
    """What new simulations will use."""
    return {"source": "app" if _weather else "random", "weather": weather_link.summary(_weather) if _weather else None}


@app.delete("/weather", tags=["Weather app"])
def forget_weather():
    """Back to random weather for new simulations, until a new week is sent."""
    global _weather, _week_there
    _weather, _week_there = None, False
    return {"ok": True, "source": "random"}


@app.post("/set_weather", tags=["Simulation"])
def set_weather(req: WeatherRequest):
    """
    Inject a weather event into a running session.

    Maps to OnEnvironmentChange() when the operator changes the weather slider.
    Takes effect on the next step.
    """
    session = _get_session(req.session_id)
    try:
        session.sim.weather_level = req.level
        session.sim.weather_rem   = int(req.duration_h * 2)
        if session.weather:
            session.sim.hold_weather(req.level, int(req.duration_h * 2))
        session.weather_version += 1
        return {
            "ok":            True,
            "weather_level": session.sim.weather_level,
            "weather_rem":   session.sim.weather_rem,
            "duration_h":    req.duration_h,
        }
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/set_weather_event", tags=["Simulation"])
def set_weather_event(req: WeatherEventRequest):
    """
    Operator-triggered weather change; reschedules the affected vessels.

    Workflow:
      1. Record metrics before change
      2. Set the level for duration_h; the simulator holds the ships whose limit is lower
      3. List the vessels that this holds, and until when at least
      4. Return before/after metrics + affected vessel list
    """
    session = _get_session(req.session_id)
    sim     = session.sim
    t       = sim.t

    # ── Snapshot BEFORE ──────────────────────────────────────────────────────
    metrics_before = {
        "shifting": sim.shifting,
        "fatigue":  round(sim.fatigue, 2),
        "delay":    round(sim.delay, 2),
        "combined": round(sim.shifting + sim.fatigue + sim.delay, 2),
    }

    old_level = sim.weather_level

    session.remember()

    # ── Force weather ─────────────────────────────────────────────────────────
    ticks = int(req.duration_h * 2)
    sim.weather_level  = req.level
    sim.weather_rem    = ticks
    if session.weather:
        sim.hold_weather(req.level, ticks)
    session.weather_version += 1

    # ── Who is affected ──────────────────────────────────────────────────────
    # Only a list for the operator. The simulator itself holds these ships while the weather is above
    # their limit and counts every half hour of it as delay.
    affected  = []
    new_level = req.level
    end       = t + ticks

    for v in sim.scenario:                                      # due to arrive, or waiting for a berth
        if "act_dep" not in v and v["arr"] < end and new_level > VESSEL_SPECS[v["type"]]["weather_limit"]:
            affected.append({"id": v["id"], "type": v["type"], "action": "arrival_delayed",
                             "from": v["arr"] / 2, "to": end / 2})

    for pier, layers in sim.berths.items():                     # berthed, due to leave
        for l_idx, v in enumerate(layers):
            if v and v["act_dep"] < end and new_level > VESSEL_SPECS[v["type"]]["weather_limit"]:
                affected.append({"id": v["id"], "type": v["type"], "action": "departure_delayed",
                                 "pier": pier, "layer": l_idx, "from": v["act_dep"] / 2, "to": end / 2})

    # ── Snapshot AFTER ───────────────────────────────────────────────────────
    metrics_after = {
        "shifting": sim.shifting,
        "fatigue":  round(sim.fatigue, 2),
        "delay":    round(sim.delay, 2),
        "combined": round(sim.shifting + sim.fatigue + sim.delay, 2),
    }

    weather_names = {0: "Clear", 1: "Light", 2: "Moderate", 3: "Storm"}
    message = (
        f"Weather changed: {weather_names.get(old_level,'?')} → "
        f"{weather_names.get(new_level,'?')} "
        f"({len(affected)} vessels rescheduled)"
    )

    print(f"[naval-api] WEATHER EVENT | {message} | "
          f"delay {metrics_before['delay']:.1f}h → {metrics_after['delay']:.1f}h | "
          f"shifting {metrics_before['shifting']} → {metrics_after['shifting']}")
    for v in affected:
        print(f"  {v['id']} ({v['type']}): {v['action']}  "
              f"{v['from']:.0f}h → {v['to']:.0f}h")

    return {
        "ok":             True,
        "message":        message,
        "weather_level":  new_level,
        "duration_h":     req.duration_h,
        "affected":       affected,
        "metrics_before": metrics_before,
        "metrics_after":  metrics_after,
        "state":          session.snapshot(),
    }


class SessionRequest(BaseModel):
    session_id: str


@app.post("/undo_weather_event", tags=["Simulation"])
def undo_weather_event(req: SessionRequest):
    """Take the session back to the moment before the last weather event."""
    session = _get_session(req.session_id)
    if session.before_event is None:
        raise HTTPException(400, "There is no weather event to undo")
    session.undo()
    return {"ok": True, "state": session.snapshot()}


@app.post("/set_weights", tags=["Simulation"])
def set_weights(req: WeightRequest):
    """
    Update the multi-objective CMOS priority weights mid-simulation.

    Weights must sum to 1.0 (Unity enforces this via slider constraint).
    Takes effect on the very next sim.step() call.

    alpha = shifting weight
    beta  = fatigue weight
    gamma = delay weight
    delta = emission weight
    """
    session = _get_session(req.session_id)
    total   = req.alpha + req.beta + req.gamma + req.delta
    if total <= 0:
        raise HTTPException(400, "Weights must sum to > 0")
    # Normalise in case of floating point drift
    alpha = req.alpha / total
    beta  = req.beta  / total
    gamma = req.gamma / total
    delta = req.delta / total
    session.set_weights(alpha, beta, gamma, delta)
    return {
        "ok":    True,
        "alpha": round(alpha, 4),
        "beta":  round(beta,  4),
        "gamma": round(gamma, 4),
        "delta": round(delta, 4),
    }


@app.post("/set_uncertainty", tags=["Simulation"])
def set_uncertainty(req: UncertaintyRequest):
    """
    Update operational uncertainty parameters (applied on next /init_scenario).

    | Param              | Effect                                          |
    |--------------------|-------------------------------------------------|
    | weather_prob       | P(spontaneous weather event per tick)           |
    | stay_noise_frac    | +/- fractional noise on each vessel stay time   |
    | arrival_jitter     | +/- ticks of noise on vessel arrival times      |
    | tug_failure_prob   | P(tug becomes unavailable per tick)             |
    """
    updates = req.model_dump(exclude_none=True)
    _uncertainty.update(updates)
    return {"ok": True, "uncertainty": _uncertainty}


# ===========================================================================
# Solvers
# ===========================================================================

@app.post("/run_full", tags=["Solvers"])
def run_full(req: RunFullRequest):
    """
    Run solver(s) to completion on a fresh scenario (blocking).

    solver: "RL" | "CMOS" | "FCFS" | "ALL" (these three, same rules) | "CMOS_OLD" | "FCFS_OLD" (older rules)
    Use /init_scenario + /step_forward for frame-by-frame control.
    """
    refresh_weather(now=True)
    scenario = req.vessels or build_scenario(req.horizon_h, req.seed)

    def _run(mode: str) -> Dict[str, Any]:
        sim = make_sim(scenario, mode, req.horizon_h, req.seed, weather=_weather if _week_there else None)
        t0  = time.time()
        sim.run(max_h=req.horizon_h)
        return {
            "mode":      mode_name(mode),
            "weather":   "app" if getattr(sim, "weather", None) else "random",
            "elapsed_s": round(time.time() - t0, 3),
            "shifting":  sim.shifting,
            "fatigue":   round(sim.fatigue, 2),
            "delay":     round(sim.delay, 2),
            "combined":  round(sim.shifting + sim.fatigue + sim.delay, 2),
        }

    try:
        if req.solver == "ALL":
            return {"horizon_h": req.horizon_h, "seed": req.seed,
                    "results": {mode: _run(mode) for mode in ("RL", "CMOS", "FCFS")}}
        return {"horizon_h": req.horizon_h, "seed": req.seed,
                "results": _run(req.solver)}
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/solve_milp", tags=["Solvers"])
def solve_milp(req: MilpRequest):
    """
    Run MILP (CBC) and return the provably optimal schedule.
    Blocking — expect 5-30 s for 168 h horizon.
    Returns full per-vessel assignments for the Unity visualiser.
    """
    if not MILP_AVAILABLE:
        raise HTTPException(501, "The MILP is not available, see the message at server start.")
    try:
        scenario = req.vessels or build_milp_scenario(req.horizon_h, req.seed)
        t0  = time.time()
        res = build_milp(scenario, horizon_h=req.horizon_h,
                         time_limit_s=req.time_limit_s)
        return {
            "status":    res["status"],
            "elapsed_s": round(time.time() - t0, 3),
            "n_vessels": res["n_vessels"],
            "results": {
                "shifting":  res["shifting"],
                "fatigue":   res["fatigue"],
                "delay":     res["delay"],
                "combined":  round(res["shifting"] + res["fatigue"] + res["delay"], 2),
                "obj_value": res["obj_value"],
            },
            "assignments": res["assignments"],
            "solve_meta": {
                "solve_time_s":  res["solve_time_s"],
                "n_vars":        res["n_vars"],
                "n_constraints": res["n_constraints"],
            },
        }
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/compare", tags=["Solvers"])
def compare(req: CompareRequest):
    """
    Run RL, CMOS, FCFS and MILP on the SAME scenario (paper's rules, clear weather), return gap analysis.
    Use for Unity results panels or research dashboards.

    gap_vs_milp          % above the MILP cost
    improvement_vs_fcfs  % below the FCFS cost
    """
    if not MILP_AVAILABLE:
        raise HTTPException(501, "The MILP is not available, see the message at server start.")
    try:
        milp_scenario = build_milp_scenario(req.horizon_h, req.seed)

        t0   = time.time()
        milp = build_milp(milp_scenario, horizon_h=req.horizon_h,
                          time_limit_s=req.time_limit_s)
        t_milp = round(time.time() - t0, 2)
        milp_c = round(milp["shifting"] + milp["fatigue"] + milp["delay"], 2)

        res     = against_milp(milp_scenario, req.horizon_h, req.seed)
        fcfs_c  = res["FCFS"]["combined"]
        results = {"MILP": {**{k: milp[k] for k in ("shifting","fatigue","delay")},
                            "combined": milp_c, "gap_vs_milp": 0.0,
                            "status": milp["status"]}}
        for mode, r in res.items():
            better = percent(r["combined"], fcfs_c)
            results[mode] = {**r, "gap_vs_milp": percent(r["combined"], milp_c),
                             "improvement_vs_fcfs": None if mode == "FCFS" or better is None else -better}

        return {
            "horizon_h":    req.horizon_h,
            "seed":         req.seed,
            "n_vessels":    milp["n_vessels"],
            "milp_solve_s": t_milp,
            "results":      results,
            "milp_schedule": milp["assignments"],
        }
    except Exception as e:
        raise HTTPException(500, str(e))


# ===========================================================================
# Research
# ===========================================================================

@app.get("/sweep", tags=["Research"])
def sweep(
    n_seeds:      int = Query(10, ge=1, le=200),
    horizon_h:    int = Query(DEFAULT_HORIZON_H),
    time_limit_s: int = Query(120),
    start_seed:   int = Query(0),
):
    """
    Benchmark MILP vs RL vs CMOS vs FCFS across N seeds (paper's rules, clear weather). Returns CSV for download.

    curl "http://localhost:8000/sweep?n_seeds=20" -o sweep.csv
    """
    if not MILP_AVAILABLE:
        raise HTTPException(501, "The MILP is not available, see the message at server start.")

    rows: List[Dict[str, Any]] = []
    for i in range(n_seeds):
        seed = start_seed + i
        try:
            milp_scenario = build_milp_scenario(horizon_h, seed)

            t0   = time.time()
            milp = build_milp(milp_scenario, horizon_h=horizon_h,
                              time_limit_s=time_limit_s)
            t_milp = round(time.time() - t0, 2)
            milp_c = round(milp["shifting"] + milp["fatigue"] + milp["delay"], 2)
            cost   = {k.lower(): r["combined"] for k, r in against_milp(milp_scenario, horizon_h, seed).items()}

            rows.append({
                "seed":           seed,
                "n_vessels":      milp["n_vessels"],
                "milp":           milp_c,
                **cost,
                **{f"{k}_gap_pct": percent(c, milp_c) for k, c in cost.items()},
                "milp_status":    milp["status"],
                "milp_solve_s":   t_milp,
            })
        except Exception as e:
            rows.append({"seed": seed, "error": str(e)})

    buf = io.StringIO()
    if rows:
        writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=milp_gap_sweep.csv"},
    )


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Naval Berth Digital Twin API")
    parser.add_argument("--host",   default="0.0.0.0")
    parser.add_argument("--port",   type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"  Naval Berth Digital Twin API  v2.1.0")
    print(f"  http://localhost:{args.port}")
    print(f"  Docs:  http://localhost:{args.port}/docs")
    print(f"  MILP:  {'enabled' if MILP_AVAILABLE else 'DISABLED'}")
    print(f"{'='*60}\n")

    uvicorn.run(
        "server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )

if __name__ == "__main__":
    from app.Generator import generate_blocks, save_blocks_to_csv, load_bays
    from app.Models import GenerationConfig

    bays = load_bays("bay_data.csv")
    result = generate_blocks(bays, GenerationConfig(n_blocks=50, seed=42))
    save_blocks_to_csv(result.blocks, "output.csv")
    print(f"Generated {result.total_generated} blocks")

    start_server()

    import time
    while True:
        time.sleep(1)
