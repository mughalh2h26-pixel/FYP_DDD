# lockstep_v1/test_fusion.py  -- run: python test_fusion.py
"""Fusion: deterministic tripwire owns hard alarms; AI raises but never clears."""
import _core  # noqa: F401
from _core import SteeringState, VisionEvidence
from alert_tiers import Tier
from behaviour_model import BehaviourScore
from fusion import FusionConfig, fuse

PASS, FAIL = [], []


def check(name, cond, info=''):
    (PASS if cond else FAIL).append(name)
    print(('PASS ' if cond else 'FAIL ') + name + (('   ' + str(info)) if info != '' else ''))


def V(**k):
    d = dict(valid=True, closed_s=0.0, perclos=0.0, severe_votes=0, vote_n=5, yawns_5min=0)
    d.update(k)
    return VisionEvidence(**d)


def S(**k):
    d = dict(valid=True, mode='fused', quiet_s=0.0, srr_per_min=10.0)
    d.update(k)
    return SteeringState(**d)


def B(risk, src='heuristic'):
    return BehaviourScore(risk=risk, microsleep=risk, disengagement=risk, source=src)


def test_fusion():
    cfg = FusionConfig()

    s = fuse(V(closed_s=2.0), S(), B(0.0), cfg)
    check('eyes closed 2 s -> hard alarm even with zero AI risk',
          s.hard_alarm and s.tier == Tier.ALARM, s)
    check('hard alarm cannot be cleared by AI', s.can_clear is False)

    s = fuse(V(severe_votes=3), S(), B(0.0), cfg)
    check('LSTM severe votes raise suspicion above monitor', s.tier >= Tier.NUDGE, s.soft)

    s = fuse(V(), S(), B(0.6), cfg)
    check('high behaviour risk alone -> at least NUDGE', s.tier >= Tier.NUDGE, s.soft)

    s = fuse(V(), S(quiet_s=35.0), B(0.0), cfg)
    check('long steering-quiet raises suspicion', s.soft > 0 and s.tier >= Tier.NUDGE, s.soft)

    s = fuse(V(), S(), B(0.0), cfg)
    check('all calm -> MONITOR', s.tier == Tier.MONITOR and s.soft == 0.0, s.soft)
    check('fuse never exposes a clear path', s.can_clear is False)
    check('drivers broken out for logging', set(s.drivers) >= {'lstm', 'quiet', 'behaviour'}, list(s.drivers))


if __name__ == '__main__':
    test_fusion()
    print(f'\n{len(PASS)} passed, {len(FAIL)} failed')
    if FAIL:
        print('FAILED:', FAIL)
        raise SystemExit(1)
