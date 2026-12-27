# lockstep_v1/test_turn_intent.py  -- run: python test_turn_intent.py
"""Blindspot reminder (turn intent from steering + GPS speed)."""
import _core  # noqa: F401
from _core import SteeringState
from turn_intent import TurnIntentDetector

PASS, FAIL = [], []


def check(name, cond, info=''):
    (PASS if cond else FAIL).append(name)
    print(('PASS ' if cond else 'FAIL ') + name + (('   ' + str(info)) if info != '' else ''))


def run(det, samples, speed=60.0, dt=0.05):
    """samples: list of (angle_deg, rate_dps). Returns (fires, reasons).

    fires: list of (index, direction). reasons: per-sample reason string.
    """
    fires, reasons = [], []
    for i, (a, r) in enumerate(samples):
        rem = det.update(i * dt, SteeringState(valid=True, angle_deg=a, rate_dps=r), speed)
        reasons.append(rem.reason)
        if rem.active:
            fires.append((i, rem.direction))
    return fires, reasons


def ramp(a0, a1, step, rate):
    n = int(round((a1 - a0) / step))
    return [(a0 + step * (i + 1), rate) for i in range(n)]


def test_turn_intent():
    dt = 0.05
    det = TurnIntentDetector()

    straight = [(0.0, 0.0)] * 60                 # 0..59   settle neutral
    right = ramp(0.0, 40.0, 2.0, 45.0)           # 60..79  develop a right turn
    keep = ramp(40.0, 60.0, 2.0, 45.0)           # 80..89  keep turning right
    back = ramp(60.0, 0.0, -2.0, -45.0)          # 90..119 return to neutral
    wait = [(0.0, 0.0)] * 180                    # 120..299 wait out the cooldown
    left = ramp(0.0, -40.0, -2.0, -45.0)         # 300..319 a left turn

    samples = straight + right + keep + back + wait + left
    fires, reasons = run(det, samples)

    b = [d for i, d in fires if 60 <= i < 80]
    c = [d for i, d in fires if 80 <= i < 90]
    f = [d for i, d in fires if 300 <= i < 320]
    check('straight driving -> no reminder', all(r == 'idle' for r in reasons[:60]), reasons[:3])
    check('turn at speed fires exactly once', len(b) == 1, fires)
    check('direction reported (right for +dev)', b == ['right'], b)
    check('kept turning -> cooldown, no repeat', len(c) == 0, c)
    check('re-armed after neutral -> left turn fires', f == ['left'], f)

    # turning but barely moving -> never fires (GPS gate)
    det2 = TurnIntentDetector()
    samples2 = [(0.0, 0.0)] * 40 + ramp(0.0, 40.0, 2.0, 45.0)
    fires2, reasons2 = run(det2, samples2, speed=5.0)
    check('turn at 5 kph -> not_moving, no reminder',
          not fires2 and reasons2[-1] == 'not_moving', reasons2[-1])

    # invalid steering -> no signal
    det3 = TurnIntentDetector()
    r = det3.update(0.0, SteeringState(valid=False, reason='stale'), 60.0)
    check('invalid steering -> no_signal', (not r.valid) and r.reason == 'no_signal', r.reason)


if __name__ == '__main__':
    test_turn_intent()
    print(f'\n{len(PASS)} passed, {len(FAIL)} failed')
    if FAIL:
        print('FAILED:', FAIL)
        raise SystemExit(1)
