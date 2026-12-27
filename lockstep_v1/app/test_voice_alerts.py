# lockstep_v1/test_voice_alerts.py  -- run: python test_voice_alerts.py
"""Voice alert library (variety, formatting) + non-blocking controller."""
import random
import time

from voice_alerts import VoiceAlertController, VoiceAlertLibrary

PASS, FAIL = [], []


def check(name, cond, info=''):
    (PASS if cond else FAIL).append(name)
    print(('PASS ' if cond else 'FAIL ') + name + (('   ' + str(info)) if info != '' else ''))


def test_library():
    lib = VoiceAlertLibrary(rng=random.Random(0))
    a = lib.phrase('distraction_gaze')
    b = lib.phrase('distraction_gaze')
    check('consecutive phrases vary (anti-habituation)', a != b, (a, b))
    check('blindspot fills {dir}', 'left' in lib.phrase('blindspot', {'dir': 'left'}))
    check('ack_prompt fills {code}', '47' in lib.phrase('ack_prompt', {'code': '47'}))
    check('unknown situation passes through', lib.phrase('just some text') == 'just some text')


def test_controller():
    # non-blocking delivery on the worker thread
    seen = []
    ctrl = VoiceAlertController(sink=seen.append, min_gap_s=0.02)
    t0 = time.time()
    ctrl.say('one')
    ctrl.say('two', priority=True)
    ctrl.say('three')
    elapsed = time.time() - t0
    check('say() returns immediately (non-blocking)', elapsed < 0.05, f'{elapsed:.4f}s')
    deadline = time.time() + 2.0
    while len(seen) < 3 and time.time() < deadline:
        time.sleep(0.02)
    check('all lines spoken', sorted(seen) == ['one', 'three', 'two'], seen)
    ctrl.stop()

    # deterministic ordering: priority line drains first (no worker thread)
    seen2 = []
    nb = VoiceAlertController(sink=seen2.append, autostart=False)
    nb.say('low1')
    nb.say('high', priority=True)
    nb.say('low2')
    check('all lines pending', nb.pending == 3, nb.pending)
    nb._drain_once()
    nb._drain_once()
    nb._drain_once()
    check('priority line spoken first', seen2 == ['high', 'low1', 'low2'], seen2)

    # a failing sink must not raise or stall
    bad = VoiceAlertController(sink=lambda t: (_ for _ in ()).throw(RuntimeError('boom')), autostart=False)
    bad.say('x')
    ok = bad._drain_once()
    check('sink error swallowed, drain still completes', ok is True)


if __name__ == '__main__':
    test_library()
    test_controller()
    print(f'\n{len(PASS)} passed, {len(FAIL)} failed')
    if FAIL:
        print('FAILED:', FAIL)
        raise SystemExit(1)
