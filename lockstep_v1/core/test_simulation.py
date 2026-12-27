# lockstep/test_simulation.py  -- run: python test_simulation.py
"""Physics-based IMU simulator + scenario tests for steering_activity and sanity_gate."""
import math, random
import numpy as np
from ble_packet import encode, StreamHealth
from steering_activity import SteeringActivity, SteeringState
from vision_monitor import VisionEvidence
from sanity_gate import SanityGate, extract_digits, Challenge

PASS, FAIL = [], []
def check(name, cond, info=''):
    (PASS if cond else FAIL).append(name)
    print(('PASS ' if cond else 'FAIL ') + name + (('   ' + str(info)) if info != '' else ''))

# ------------------------------------------------------------------ IMU simulator
def rot(axis, ang):
    axis = axis / np.linalg.norm(axis); K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K

class WheelSim:
    def __init__(self, seed=1, bias_dps=(0.6, -0.4, 0.3), bumps_every=None, fs=20, vib_sigma=0.03):
        self.rng = np.random.default_rng(seed)
        phi = math.radians(25); self.c = np.array([-math.cos(phi), 0, math.sin(phi)])
        self.Rm = rot(np.array([0.3, 1.0, 0.5]), 1.1)                      # arbitrary mounting
        self.r0 = np.array([math.sin(phi), 0, math.cos(phi)])               # device 18 cm from axis
        self.bias = np.array(bias_dps); self.fs = fs; self.bumps_every = bumps_every; self.vs = vib_sigma
        self.seq = 0; self.t = 0.0; self.th_prev = 0.0
    def sample(self, theta_deg):
        dt = 1.0 / self.fs
        th, thp = math.radians(theta_deg), math.radians(self.th_prev); w = (th - thp) / dt; self.th_prev = theta_deg
        f_world = rot(self.c, -th) @ np.array([0, 0, 1.0])
        f = self.Rm.T @ f_world - (w * w * 0.18 / 9.81) * (self.Rm.T @ self.r0)
        gyro = (self.Rm.T @ self.c) * math.degrees(w) + self.bias
        f = f + self.rng.normal(0, self.vs, 3); gyro = gyro + self.rng.normal(0, 0.5, 3)
        vib = abs(self.rng.normal(0, 0.006)); bump = False
        if self.bumps_every and self.seq % int(self.bumps_every * self.fs) == int(self.bumps_every * self.fs) - 1:
            f = f + np.array([0.2, -0.3, 0.9]); gyro = gyro + self.rng.normal(0, 60, 3); vib = 0.3; bump = True
        pkt = encode(self.seq, self.t * 1000, *f, *gyro, vib_g=vib)
        self.seq += 1; self.t += dt
        return pkt

def ou(n, sigma, tau, dt, rng):
    x = np.zeros(n); a = math.exp(-dt / tau)
    for i in range(1, n): x[i] = a * x[i - 1] + sigma * math.sqrt(1 - a * a) * rng.normal()
    return x

def scenario(kind, secs, rng, fs=20):
    n = int(secs * fs); t = np.arange(n) / fs
    if kind == 'normal':
        th = ou(n, 1.5, 2.0, 1 / fs, rng)
        for t0 in np.arange(15, secs - 5, 40):                              # lane changes
            m = (t >= t0) & (t < t0 + 3); th[m] += 6 * np.sin(math.pi * (t[m] - t0) / 3)
    elif kind == 'quiet':   th = ou(n, 0.12, 3.0, 1 / fs, rng)
    elif kind == 'still':   th = np.zeros(n)
    elif kind == 'calib':   th = 30 * np.sin(2 * math.pi * 0.3 * np.clip(t - 3, 0, None)) * ((t >= 3) & (t < 13))   # 3 s still (gyro bias), then turn left/right
    return th

def run_imu(sim, st, thetas, t_host0=0.0, fs=20):
    out = []; health = StreamHealth()
    for i, th in enumerate(thetas):
        th_host = t_host0 + i / fs
        s = health.parse(sim.sample(th), th_host); out.append(st.update(s))
    return out

# ------------------------------------------------------------------ steering tests
def test_steering():
    rng = np.random.default_rng(3); sim = WheelSim(seed=2, bumps_every=7.0); st = SteeringActivity()
    thetas = np.concatenate([scenario('calib', 14, rng), scenario('normal', 120, rng)])
    states = run_imu(sim, st, thetas)
    check('axis calibrated from wheel turns', st.axis_cal.axis is not None, st.axis_cal.conf)
    idx = [i for i in range(160, len(states)) if states[i].angle_deg is not None]
    truth = thetas[idx]; est = np.array([states[i].angle_deg for i in idx])
    est = est * np.sign(np.corrcoef(est, truth)[0, 1])      # axis sign is arbitrary (left/right is irrelevant for activity)
    off = np.mean(est - truth); rms = float(np.sqrt(np.mean((est - off - truth) ** 2)))
    check('angle RMS error < 1.5 deg (bias + vibration + bumps + centripetal)', rms < 1.5, f'{rms:.2f} deg')
    q = max(s.quiet_s for s in states[260:] if s.valid)
    check('normal driving: quiet_s stays short', q < 10, f'max quiet {q:.1f}s')
    srr = [s.srr_per_min for s in states[-40:] if s.srr_per_min is not None]
    check('normal driving: reversal rate is healthy', srr and np.mean(srr) > 6, f'{np.mean(srr):.1f}/min' if srr else 'none')

    # drowsy spell, then a big sudden correction
    quiet = scenario('quiet', 40, rng) + thetas[-1]
    quiet_states = run_imu(sim, st, quiet, t_host0=1000)
    check('drowsy spell: quiet_s grows past 30 s', quiet_states[-1].quiet_s > 30, f'{quiet_states[-1].quiet_s:.0f}s')
    jerk = np.concatenate([np.linspace(0, 10, 10), np.linspace(10, 0, 20)]) + quiet[-1]
    sim.bumps_every = None
    js = run_imu(sim, st, jerk, t_host0=1000 + 40)
    check('jerk after long quiet is detected', any(s.jerk_age_s is not None for s in js))
    check('quiet_s resets after the correction', js[-1].quiet_s < 5, f'{js[-1].quiet_s:.1f}s')

    # bumps alone must not look like steering
    sim2 = WheelSim(seed=5, bumps_every=3.0); st2 = SteeringActivity()
    run_imu(sim2, st2, np.concatenate([scenario('calib', 14, rng)]))
    s2 = run_imu(sim2, st2, scenario('still', 60, rng))
    check('bump every 3 s on a still wheel: quiet_s survives > 25 s (slow residual drift ~1.5 deg/30 s is the limit)', s2[-1].quiet_s > 25, f'{s2[-1].quiet_s:.0f}s')

    # link loss / reconnect
    snap = st2.snapshot(now_host=s2[-1].link_age_s + 5000)
    check('stale IMU is INVALID (not "frozen")', (not snap.valid) and snap.reason == 'stale', snap.reason)
    s3 = run_imu(sim2, st2, scenario('still', 6, rng), t_host0=9000)
    sim2.t += 5.0                                                          # device clock jumps (gap)
    s3 = run_imu(sim2, st2, scenario('still', 6, rng), t_host0=9010)
    check('after a gap quiet_s restarts (no stillness claimed across the gap)', s3[-1].quiet_s < 7, f'{s3[-1].quiet_s:.1f}s')

    # boot: gate must not ask during the first minute of normal driving
    sim4 = WheelSim(seed=9); st4 = SteeringActivity(); gate = SanityGate(rng=random.Random(1))
    th = np.concatenate([scenario('calib', 14, rng), scenario('normal', 60, rng)]); acts = []
    for i, x in enumerate(th):
        s = st4.update(StreamHealth().parse(sim4.sample(x), i / 20))
        if i % 10 == 0:
            r = gate.update(i / 20, VisionEvidence(True, baseline_ear=0.3), st4.snapshot(i / 20), 100.0)
            acts += [e['action'] for e in r['events'] if e['action'] != 'notify']
    check('boot + normal driving: zero asks/alarms in 68 s', acts == [], acts)

# ------------------------------------------------------------------ gate tests
def V(**k):
    d = dict(valid=True, closed_s=0.0, perclos=0.0, severe_votes=0, vote_n=5, yawns_5min=0)
    d.update(k); return VisionEvidence(**d)
def S(**k):
    d = dict(valid=True, mode='fused', quiet_s=0.0, srr_per_min=10.0, jerk_age_s=None, engaged=False, moving_proxy=True)
    d.update(k); return SteeringState(**d)
def drive(gate, t0, secs, vis, st, speed=100.0, dt=0.5, quiet_grow=False):
    t = t0; log = []
    q0 = st.quiet_s
    while t < t0 + secs:
        if quiet_grow: st.quiet_s = q0 + (t - t0)
        r = gate.update(t, vis, st, speed); log += [(round(t, 1), e['action']) for e in r['events']]; t += dt
    return t, log
def acts(log): return [a for _, a in log if a != 'notify']

def test_gate():
    G = lambda: SanityGate(rng=random.Random(4))
    g = G(); _, log = drive(g, 0, 60, V(), S()); check('quiet normal driving: nothing happens', acts(log) == [])

    g = G(); _, log = drive(g, 0, 40, V(), S(quiet_s=0), quiet_grow=True)
    check('steering-quiet alone at speed -> ask (not alarm)', acts(log)[:1] == ['ask_driver'], log[:3])
    for sp, nm in ((0.0, 'stopped'), (None, 'unknown speed')):
        g = G(); _, log = drive(g, 0, 60, V(), S(), speed=sp, quiet_grow=True)
        check(f'steering-quiet with {nm} never triggers alone', acts(log) == [], log[:2])

    g = G(); _, log = drive(g, 0, 60, V(), S(quiet_s=0), quiet_grow=True)
    t_ask = next(t for t, a in log if a == 'ask_driver'); t_al = next(t for t, a in log if a == 'alarm'); t_es = next(t for t, a in log if a == 'escalate')
    check('ladder timing ask -> alarm (6 s) -> escalate (10 s)', abs(t_al - t_ask - 6) <= 1 and abs(t_es - t_al - 10) <= 1, (t_ask, t_al, t_es))
    check('alarm repeats while unresolved', sum(1 for _, a in log if a in ('alarm_repeat', 'escalate_repeat')) >= 2)

    g = G(); _, log = drive(g, 0, 5, V(closed_s=1.7), S(quiet_s=0)); check('eyes closed 1.7 s -> immediate alarm, no ask', acts(log)[:1] == ['alarm'], log[:2])
    g = G(); t, log = drive(g, 0, 2, V(closed_s=0.9), S()); t, log2 = drive(g, t, 20, V(), S())
    check('one slow blink (0.9 s) does nothing', acts(log + log2) == [], log + log2)

    g = G(); _, log = drive(g, 0, 8, V(severe_votes=4), S(quiet_s=12.0))
    check('vision suspicious + steering corroborates -> alarm (skips ask)', acts(log)[:1] == ['alarm'], log[:3])
    g = G(); _, log = drive(g, 0, 8, V(severe_votes=4), S(quiet_s=0.0))
    check('vision suspicious alone -> ask only', acts(log)[:1] == ['ask_driver'], log[:3])

    # clearing rules
    g = G(); st = S(); t, _ = drive(g, 0, 3, V(closed_s=1.7), st)
    g.driver_response(t, 'wrong 12'); r = g.update(t + .5, V(), st, 100); check('wrong number is not an acknowledgement', r['state'] == 'alarming')
    g.driver_response(t + 1, f'it is {" ".join(g.challenge.code)}'); r = g.update(t + 1.5, V(), st, 100)
    check('verified ack alone does NOT clear an alarm', r['state'] != 'idle', r['state'])
    st.engaged = True; r = g.update(t + 2, V(), st, 100)
    check('verified ack + deliberate steering clears', r['state'] == 'idle', r['reason'])

    g = G(); st = S(); t, _ = drive(g, 0, 40, V(closed_s=1.7), st); r = g.update(t, V(), st, 100)
    t, log = drive(g, t, 120, V(), S(engaged=False))
    check('2 minutes of perfect "alert" vision never clears an alarm', g.state in ('alarming', 'escalated'), g.state)
    t, _ = drive(g, t, 3, V(), S(), speed=0.0); t, _ = drive(g, t, 12, V(), S(), speed=0.0)
    check('vehicle stopped (safe stop) clears', g.state == 'idle', g.state)

    # crying wolf protection
    g = G(); st = S(quiet_s=0)
    t, log = drive(g, 0, 22, V(), st, quiet_grow=True)
    assert g.state == 'asking'
    g.driver_response(t, ' '.join(g.challenge.code))
    st2 = S(quiet_s=30); t, log2 = drive(g, t, 30, V(), st2)
    check('after a verified answer the same evidence does not re-ask for 90 s', 'ask_driver' not in acts(log2), log2[:3])
    t, log3 = drive(g, t, 10, V(), S(quiet_s=45))
    check('...but clearly worsening evidence bypasses the suppression', 'ask_driver' in acts(log3), log3[:3])

    # degraded modes
    g = G(); t, log = drive(g, 0, 12, V(), S(valid=False, reason='stale'))
    check('IMU lost: no false ask or alarm', acts(log) == [], log)
    g = G(); t = 0; seen = []
    while t < 12:
        r = g.update(t, V(), S(valid=False, reason='stale'), 100.0); seen += [e['reason'] for e in r['events']]; t += .5
    check('IMU lost -> "imu_lost" notification (vision-only mode)', 'imu_lost' in seen, seen)
    g = G(); seen = []; t = 0
    while t < 12:
        r = g.update(t, VisionEvidence(False, 'face_lost'), S(valid=False), 100.0); seen += [e['reason'] for e in r['events']]; t += .5
    check('both sensors down -> "blind" notification, blue LED', 'blind' in seen and r['led'] == 'blue', seen)

    check('digit extraction ("four seven", "4 7", "47")', extract_digits('four seven') == extract_digits('4 7') == extract_digits('47') == '47')

    g = G(); n_ask = 0; t = 0
    for rep in range(10):
        st = S(quiet_s=0); t, log = drive(g, t, 25, V(), st, quiet_grow=True)
        if g.state == 'asking': g.driver_response(t, ' '.join(g.challenge.code))
        t += 200; g._suppress_until = -1; n_ask += acts(log).count('ask_driver')
    check('ask budget caps asks at 6/hour (tier 2 unaffected)', n_ask <= 7, n_ask)

if __name__ == '__main__':
    test_steering(); test_gate()
    print(f'\n{len(PASS)} passed, {len(FAIL)} failed'); 
    if FAIL: print('FAILED:', FAIL); raise SystemExit(1)
