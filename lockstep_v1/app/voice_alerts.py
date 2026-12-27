# lockstep_v1/voice_alerts.py
"""
Driver-facing voice alerts — varied, tiered, and non-blocking.

Two pieces:

  VoiceAlertLibrary     picks a phrase for a situation, avoiding immediate
                        repetition so the driver does not habituate to one line.
  VoiceAlertController  owns the audio thread. say() enqueues and returns at
                        once; the sink (real TTS, or a mock in tests) is called
                        from the worker, never from the camera/gate loop.

The actual TTS backend (espeak-ng / Piper) is injected as `sink`; this module
has no audio dependency, so it is testable and importable anywhere.
"""
from __future__ import annotations

import queue
import random
import threading
from typing import Callable, Dict, List, Optional

# situation -> list of templates. {code} = random challenge, {dir} = left/right.
PHRASES: Dict[str, List[str]] = {
    "ack_prompt": [
        "Are you alert? Say the number {code}.",
        "Quick check — say the number {code}.",
        "Still with me? Repeat {code}.",
    ],
    "microsleep_eyes": [
        "Wake up. Eyes on the road.",
        "You closed your eyes. Look ahead.",
        "Open your eyes and take the wheel.",
    ],
    "microsleep_quiet": [
        "Hold the wheel. Steer.",
        "Your hands are still. Steer the car.",
        "Wake up and correct your lane.",
    ],
    "yawn": [
        "You are yawning a lot. Consider a break.",
        "Tired signs building — plan a stop soon.",
    ],
    "distraction_gaze": [
        "Eyes on the road.",
        "Look forward, please.",
        "Keep your eyes ahead.",
    ],
    "distraction_phone": [
        "Put the phone down.",
        "Phone away, eyes on the road.",
    ],
    "blindspot": [
        "Check your {dir} blindspot.",
        "{dir} turn ahead — glance at your {dir} mirror.",
        "Blindspot check, {dir} side.",
    ],
    "sensors_degraded": [
        "Camera blocked. Steering watch only.",
        "Steering sensor lost. Camera only.",
        "Monitoring reduced. Stay alert.",
    ],
    "escalate": [
        "Pull over as soon as it is safe. Say the number {code}.",
        "You are not responding. Stop safely. Say {code}.",
    ],
    "all_clear": [
        "Good. Keep going.",
        "Thanks — monitoring.",
    ],
}


class VoiceAlertLibrary:
    def __init__(self, rng: Optional[random.Random] = None, avoid_repeat: bool = True):
        self.rng = rng or random.Random()
        self.avoid_repeat = avoid_repeat
        self._last: Dict[str, str] = {}

    def phrase(self, situation: str, ctx: Optional[dict] = None) -> str:
        """Return a filled phrase for `situation`. Unknown situations pass through."""
        options = PHRASES.get(situation)
        if not options:
            return situation
        choice = self.rng.choice(options)
        if self.avoid_repeat and len(options) > 1 and choice == self._last.get(situation):
            choice = next(o for o in options if o != choice)
        self._last[situation] = choice
        return choice.format(**(ctx or {}))


class VoiceAlertController:
    """
    Non-blocking voice output.

    say(text, priority=False): priority lines jump the queue (used for alarms).
    The sink is called on a daemon worker thread; if it raises, we swallow it so
    the safety loop never dies because audio failed.
    """

    def __init__(self, sink: Callable[[str], None],
                 min_gap_s: float = 1.5, log: Optional[Callable[[str], None]] = None,
                 autostart: bool = True):
        self._sink = sink
        self.min_gap_s = min_gap_s
        self._log = log
        self._high: "queue.Queue[str]" = queue.Queue()   # alarms jump the queue
        self._low: "queue.Queue[str]" = queue.Queue()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        if autostart:
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    def say(self, text: str, priority: bool = False):
        if text:
            (self._high if priority else self._low).put(text)

    def _drain_once(self) -> bool:
        """One worker iteration: speak the highest-priority pending line."""
        try:
            text = self._high.get_nowait()
        except queue.Empty:
            try:
                text = self._low.get(timeout=0.2)
            except queue.Empty:
                return False
        try:
            self._sink(text)
        except Exception as e:                           # never let audio kill the loop
            if self._log:
                self._log(f"voice sink error: {e!r}")
        return True

    def _worker(self):
        import time
        while not self._stop.is_set():
            if self._drain_once():
                time.sleep(self.min_gap_s)               # simple spacing between lines

    def stop(self, timeout: float = 1.0):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    @property
    def pending(self) -> int:
        return self._high.qsize() + self._low.qsize()
