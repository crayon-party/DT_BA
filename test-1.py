from naval_milp_benchmark import generate_scenario, build_milp

seed = 130  # any MILP-feasible seed
scen = generate_scenario(240, seed=seed)
milp = build_milp(scen, horizon_h=240, time_limit_s=600, verbose=False)

print(f"seed {seed}: obj={milp['obj_value']}, status={milp['status']}")
print(f"{'id':<14}{'type':>5}{'arr':>6}{'start':>7}{'delay':>7}{'fatigue':>9}")
for a in sorted(milp['assignments'], key=lambda r: r['arr_actual']):
    print(f"{a['id']:<14}{a['type']:>5}{a['arr_sched']:>6}{a['arr_actual']:>7}"
          f"{a['delay']:>7.1f}{a['fatigue']:>9.1f}")
