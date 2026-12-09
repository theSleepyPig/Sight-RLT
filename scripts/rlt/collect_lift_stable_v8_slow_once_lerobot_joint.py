"""Strict-seed three-view slow-once dataset, saved after independent joint replay."""

from collect_lift_stable_v4_lerobot_joint import main

if __name__ == "__main__":
    main(bench_10hz=True, pedestal_v7=True, pedestal_fix1=True, slow_once_threeview=True)
