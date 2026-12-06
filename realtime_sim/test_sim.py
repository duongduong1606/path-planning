"""Verification test for all 9 scenarios, HWA ON/OFF toggle, and ELK/LKA cut-off."""

from realtime_sim.scenarios import SCENARIOS
from realtime_sim.sim_engine import RealtimeSimEngine


def main() -> None:
    eng = RealtimeSimEngine()
    for key in SCENARIOS:
        eng.reset(key)
        modes = set()
        flags = set()
        cutoff_seen = False
        for _ in range(240):  # 6.0 s @ 40 Hz
            s = eng.step()
            modes.add(s["elk_active_mode"])
            flags.update(s["edge_flags"])
            if s["elk_active_mode"] == "CUT_OFF":
                cutoff_seen = True
        print(
            f"{key:22s} | fn={s['active_function']:4s} | d={s['d_center']:+.3f}m "
            f"| vlat={s['v_lat']:+.3f} | modes={sorted(modes)} | cutoff={cutoff_seen} | flags={sorted(flags)[:2]}"
        )

    # Verify HWA ON/OFF toggle
    eng.reset("nominal_highway")
    eng.set_hwa_enabled(False)
    s_off = eng.step()
    assert s_off["active_function"] == "NONE" and s_off["hwa_traj"] == []
    eng.set_hwa_enabled(True)
    s_on = eng.step()
    assert s_on["active_function"] == "HWA" and len(s_on["hwa_traj"]) > 0
    print("HWA ON/OFF toggle verified OK")


if __name__ == "__main__":
    main()
