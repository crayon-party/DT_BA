import glob
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

for d in sorted(glob.glob("runs/PPO_*")):
    acc = EventAccumulator(d, size_guidance={"scalars": 0})
    acc.Reload()
    tags = acc.Tags()["scalars"]
    if "eval/heldout_obj" not in tags:
        print(f"{d}: no eval/heldout_obj")
        continue
    ev = acc.Scalars("eval/heldout_obj")
    best = min(ev, key=lambda e: e.value)
    print(f"{d}: best {best.value:.1f} at step {best.step}, "
          f"last step {ev[-1].step}, n e.vals {len(ev)}")