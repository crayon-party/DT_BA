import contextlib, io
from naval_milp_benchmark import generate_scenario, build_milp
for seed in range(100, 125):
    sc = generate_scenario(240, seed=seed)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        m = build_milp(sc, horizon_h=240, time_limit_s=60)
    print(seed, len(sc), m['status'], m['obj_value'])