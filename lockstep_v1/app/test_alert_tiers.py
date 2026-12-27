# lockstep_v1/test_alert_tiers.py  -- run: python test_alert_tiers.py
"""Tiered alert policy -> channels (retrofit: voice/buzzer/LED/phone/fleet only)."""
from alert_tiers import (Tier, plan_for_gate_event, plan_for_nudge, tier_for_evidence)

PASS, FAIL = [], []


def check(name, cond, info=''):
    (PASS if cond else FAIL).append(name)
    print(('PASS ' if cond else 'FAIL ') + name + (('   ' + str(info)) if info != '' else ''))


def test_tiers():
    ask = plan_for_gate_event('ask_driver', 'Are you alert? Say 47.', '47', 'vision suspicious')
    check('ask -> WARN / chime / amber / challenge', ask.tier == Tier.WARN and ask.buzzer == 'chime'
          and ask.led == 'amber' and ask.challenge == '47', ask)

    alarm = plan_for_gate_event('alarm', 'Wake up. Say 47.', '47')
    check('alarm -> ALARM / double buzzer / red / phone push',
          alarm.tier == Tier.ALARM and alarm.buzzer == 'double' and alarm.led == 'red'
          and alarm.phone_push and not alarm.fleet_alert, alarm)

    rep = plan_for_gate_event('alarm_repeat', 'Wake up. Say 47.', '47')
    check('alarm_repeat maps like alarm', rep.tier == Tier.ALARM, rep.tier)

    esc = plan_for_gate_event('escalate', 'Pull over. Say 47.', '47')
    check('escalate -> ESCALATE / continuous / phone + fleet',
          esc.tier == Tier.ESCALATE and esc.buzzer == 'continuous' and esc.led == 'red_fast'
          and esc.phone_push and esc.fleet_alert, esc)

    clr = plan_for_gate_event('clear', '', None, 'driver confirmed')
    check('clear -> MONITOR / silent / green',
          clr.tier == Tier.MONITOR and clr.buzzer == 'off' and clr.led == 'green' and clr.voice_text == '', clr)

    ntf = plan_for_gate_event('notify', 'Camera blocked. Steering watch only.', reason='vision_lost')
    check('degraded notify -> NUDGE', ntf.tier == Tier.NUDGE, ntf.tier)

    nudge = plan_for_nudge('Check your left blindspot.')
    check('blindspot/gaze nudge -> NUDGE / off / green_dim',
          nudge.tier == Tier.NUDGE and nudge.buzzer == 'off' and nudge.led == 'green_dim', nudge)

    check('hard alarm -> ALARM', tier_for_evidence(vision_crit=False, vision_susp=True, steer_solo=True,
                                                   hard_alarm=True) == Tier.ALARM)
    check('vision + steering -> WARN', tier_for_evidence(vision_crit=False, vision_susp=True,
                                                         steer_solo=True) == Tier.WARN)
    check('vision alone -> NUDGE', tier_for_evidence(vision_crit=False, vision_susp=True,
                                                     steer_solo=False) == Tier.NUDGE)
    check('nothing -> MONITOR', tier_for_evidence(vision_crit=False, vision_susp=False,
                                                  steer_solo=False) == Tier.MONITOR)


if __name__ == '__main__':
    test_tiers()
    print(f'\n{len(PASS)} passed, {len(FAIL)} failed')
    if FAIL:
        print('FAILED:', FAIL)
        raise SystemExit(1)
