#!/usr/bin/env python3
"""Start, stop and test the local perception stack.

Put this file in the hri_perception_platform folder (next to docker-compose.local.yml)
and run it with the CLIENT virtual environment's Python:

    client\\.venv\\Scripts\\python perception_ctl.py up        start Docker + camera + mic senders
    client\\.venv\\Scripts\\python perception_ctl.py check      run every check, one by one
    client\\.venv\\Scripts\\python perception_ctl.py check video face   run only some checks
    client\\.venv\\Scripts\\python perception_ctl.py watch      print live events (what the study sees)
    client\\.venv\\Scripts\\python perception_ctl.py down       stop senders and containers

Needs: pip install requests websockets   (inside client\\.venv)
"""
import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
COMPOSE_FILE = ROOT / "docker-compose.local.yml"
CLIENT_DIR = ROOT / "client"
PID_FILE = ROOT / ".perception_pids.json"
BASE = os.getenv("PERCEPTION_URL", "http://127.0.0.1:8000").rstrip("/")
WS_URL = BASE.replace("https://", "wss://").replace("http://", "ws://") + "/ws/events"
CONTAINERS = ["orchestrator", "affect_hse_va", "gesture_recognition", "asr_whisper"]

try:
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass


def say(msg=""):
    print(msg, flush=True)


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def get_json(path, timeout=3):
    r = requests.get(BASE + path, timeout=timeout)
    r.raise_for_status()
    return r.json()


def emotion_state():
    return get_json("/state/emotion").get("emotion_state")


def gesture_state():
    return get_json("/state/gesture").get("gesture_state")


def asr_state():
    return get_json("/state/asr").get("asr_state")


def poll(fn, timeout, interval=0.5):
    """Call fn() until it returns something truthy or the time runs out."""
    end = time.time() + timeout
    while time.time() < end:
        try:
            value = fn()
            if value:
                return value
        except Exception:
            pass
        time.sleep(interval)
    return None


def docker(*args, capture=False):
    try:
        return subprocess.run(["docker", *args], capture_output=capture, text=True)
    except FileNotFoundError:
        return None


def docker_running():
    r = docker("info", capture=True)
    return r is not None and r.returncode == 0


# ----------------------------------------------------------------------------
# start / stop
# ----------------------------------------------------------------------------
def kill_pid(pid):
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        else:
            os.kill(pid, signal.SIGTERM)
    except Exception:
        pass


def stop_senders():
    if PID_FILE.exists():
        try:
            for pid in json.loads(PID_FILE.read_text()).values():
                kill_pid(pid)
        except Exception:
            pass
        PID_FILE.unlink(missing_ok=True)


def start_sender(mode):
    """Open the camera/mic sender in its own console window that stays open on errors."""
    if os.name == "nt":
        command = f'cmd.exe /k ""{sys.executable}" -m app.main {mode}"'
        return subprocess.Popen(command, cwd=str(CLIENT_DIR), creationflags=subprocess.CREATE_NEW_CONSOLE)
    return subprocess.Popen([sys.executable, "-m", "app.main", mode], cwd=str(CLIENT_DIR))


def cmd_up(args):
    if not docker_running():
        say("Docker is not running. Start Docker Desktop, wait until it says it is running, then try again.")
        return 1
    if not COMPOSE_FILE.exists():
        say(f"Cannot find {COMPOSE_FILE}. Put perception_ctl.py in the hri_perception_platform folder.")
        return 1

    stop_senders()  # clear out senders from an earlier run

    say("1/3  Starting the containers (the first run can take several minutes)...")
    r = docker("compose", "-f", str(COMPOSE_FILE), "up", "-d")
    if r is None or r.returncode != 0:
        say("docker compose failed - read the messages above.")
        return 1

    say("2/3  Waiting for the orchestrator to answer ", )
    end = time.time() + 300
    while time.time() < end:
        try:
            if requests.get(BASE + "/health", timeout=2).ok:
                break
        except Exception:
            pass
        print(".", end="", flush=True)
        time.sleep(2)
    else:
        say("\nTimed out. Run: docker compose -f docker-compose.local.yml logs --tail 50")
        return 1
    say("\n     orchestrator is up.")

    say("3/3  Starting the senders (each opens its own window)...")
    pids = {}
    if not args.no_video:
        pids["video"] = start_sender("video").pid
    if not args.no_audio:
        pids["audio"] = start_sender("audio").pid
    PID_FILE.write_text(json.dumps(pids))

    if not args.no_browser:
        webbrowser.open(BASE + "/debug/live")

    say("")
    say("Perception is running. Next, in a new window, run the checks:")
    say("    check_perception.cmd")
    return 0


def cmd_down(args):
    stop_senders()
    say("Senders stopped.")
    if not args.keep_backend:
        say("Stopping containers...")
        docker("compose", "-f", str(COMPOSE_FILE), "down")
    return 0


# ----------------------------------------------------------------------------
# checks: each returns (status, detail) or (status, detail, hint)
# status is PASS, FAIL or INFO
# ----------------------------------------------------------------------------
def check_docker():
    if not docker_running():
        return "FAIL", "Docker is not running", "Start Docker Desktop and wait until it says it is running."
    bad = []
    for name in CONTAINERS:
        r = docker("inspect", "-f", "{{.State.Health.Status}}", name, capture=True)
        status = r.stdout.strip() if r is not None and r.returncode == 0 else "missing"
        if status != "healthy":
            bad.append(f"{name}={status}")
    if bad:
        return ("FAIL", ", ".join(bad),
                "Run: docker compose -f docker-compose.local.yml logs --tail 50 <service name>")
    return "PASS", f"all {len(CONTAINERS)} containers are healthy"


def check_health():
    data = get_json("/health")
    if data.get("status") == "ok":
        return "PASS", f"orchestrator answers at {BASE}"
    return "FAIL", f"unexpected answer: {data}"


def check_video():
    first = poll(emotion_state, 10)
    if not first:
        return ("FAIL", "no video frame has been processed yet",
                "Is the video sender window open and printing response_status 200? Is another app using the camera?")
    time.sleep(2.5)
    second = emotion_state() or {}
    a, b = first.get("frame_id"), second.get("frame_id")
    if a is not None and b is not None and b > a:
        return "PASS", f"frames are flowing (about {(b - a) / 2.5:.1f} frames/s processed)"
    return ("FAIL", "the frame counter is not increasing",
            "The video sender may have stopped. Look at its window.")


def _face():
    s = emotion_state()
    return s if s and s.get("face_detected") else None


def check_face():
    s = poll(_face, 10)
    if not s:
        return ("FAIL", "no face detected",
                "Face the camera with good light. Set HRI_DEBUG_IMAGES to 1 in the compose file to see what the camera sees.")
    return "PASS", f"face found, box {s.get('bbox_xyxy')}"


def _emotion_pred():
    s = emotion_state()
    pred = (s or {}).get("prediction") or {}
    return pred if pred.get("dominant_label") else None


def check_emotion():
    p = poll(_emotion_pred, 10)
    if not p:
        return ("FAIL", "a face is seen but no emotion prediction came back",
                "Run: docker compose -f docker-compose.local.yml logs --tail 50 affect_hse_va")
    extra = ""
    if p.get("valence") is not None:
        extra = f", valence {p['valence']:.2f}, arousal {p['arousal']:.2f}, {p.get('quadrant')}"
    return "PASS", f"{p['dominant_label']} (confidence {p.get('confidence', 0):.2f}){extra}"


def _gesture_pred():
    s = gesture_state()
    pred = (s or {}).get("prediction")
    return pred if pred else None


def check_gesture_backend():
    p = poll(_gesture_pred, 10)
    if not p:
        return ("FAIL", "the gesture service has not answered",
                "Run: docker compose -f docker-compose.local.yml logs --tail 50 gesture_recognition")
    if p.get("error"):
        return "FAIL", f"gesture service error: {p['error']}"
    warn = p.get("warnings") or []
    note = f" (warning: {warn[0]})" if warn else ""
    return "PASS", f"gesture service answers, body found = {p.get('face_detected')}{note}"


def _wait_gesture_clear():
    end = time.time() + 3
    while time.time() < end:
        try:
            pred = (gesture_state() or {}).get("prediction") or {}
            if pred.get("detected_gesture") in (None, "none"):
                return
        except Exception:
            return
        time.sleep(0.2)


def make_gesture_check(expected, prompt):
    def run():
        _wait_gesture_clear()
        say(f"      >>> {prompt} (you have 10 seconds)")
        seen = []
        end = time.time() + 10
        while time.time() < end:
            try:
                pred = (gesture_state() or {}).get("prediction") or {}
                g = pred.get("detected_gesture")
                if g and g != "none":
                    if g == expected:
                        return "PASS", f"{expected} detected (confidence {pred.get('confidence')})"
                    if g not in seen:
                        seen.append(g)
            except Exception:
                pass
            time.sleep(0.1)
        detail = "not detected"
        if seen:
            detail += f" (saw {', '.join(seen)} instead)"
        return ("FAIL", detail,
                "Keep head and shoulders in view and make the movement quick. If nods and shakes never trigger, "
                "set target_fps back to 8 in client/app/config/client_config.yaml and restart the video sender.")
    return run


def check_audio():
    first = poll(asr_state, 10)
    if not first:
        return ("FAIL", "no audio chunk has been processed yet",
                "Is the audio sender window open and printing response_status 200? Is the right microphone the Windows default?")
    time.sleep(3.5)
    second = asr_state() or {}
    a, b = first.get("chunk_id"), second.get("chunk_id")
    if a is None or b is None or b <= a:
        return "FAIL", "the audio chunk counter is not increasing", "The audio sender may have stopped. Look at its window."
    br = second.get("backend_result")
    if br is None:
        return ("FAIL", "audio arrives but the speech recognizer did not answer",
                "The first request after a fresh start loads the Whisper model and can time out. "
                "Wait about 30 seconds and run this check again. Otherwise: docker compose -f docker-compose.local.yml logs --tail 50 asr_whisper")
    if br.get("error"):
        return "FAIL", f"speech recognizer error: {br['error']}"
    return "PASS", f"audio is flowing ({b - a} chunks in 3.5 s) and the recognizer answers"


def check_speech():
    start = (asr_state() or {}).get("chunk_id", -1)
    say("      >>> Say a full sentence now, for example: 'Hello, this is a test.' (15 seconds)")

    def heard():
        s = asr_state() or {}
        br = s.get("backend_result") or {}
        if s.get("chunk_id", -1) > start and br.get("transcript"):
            return br["transcript"]
        return None

    text = poll(heard, 15, 0.3)
    if text:
        return "PASS", f'heard: "{text}"'
    return ("FAIL", "no words were recognized",
            "Speak louder or closer. List microphones with: client\\.venv\\Scripts\\python -m sounddevice")


async def _collect(seconds):
    import websockets
    counts = {}
    async with websockets.connect(WS_URL) as ws:
        end = time.time() + seconds
        while True:
            left = end - time.time()
            if left <= 0:
                break
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=left)
            except asyncio.TimeoutError:
                break
            kind = json.loads(msg).get("event_type", "?")
            counts[kind] = counts.get(kind, 0) + 1
    return counts


def check_events():
    try:
        import websockets  # noqa: F401
    except ImportError:
        return "FAIL", "the 'websockets' package is not installed", "Run: client\\.venv\\Scripts\\pip install websockets"
    seconds = 8
    counts = asyncio.run(_collect(seconds))
    summary = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())) or "no events"
    if counts.get("emotion_update", 0) > 0 and counts.get("gesture_update", 0) > 0:
        extra = "" if counts.get("asr_update") else " (no asr_update yet - run the speech check)"
        return "PASS", f"WebSocket delivers events in {seconds} s -> {summary}{extra}"
    return ("FAIL", f"WebSocket connected but events are missing -> {summary}",
            "Make sure the video sender is running and you are in front of the camera.")


def check_latency():
    parts = []
    for name in ("emotion", "gesture", "asr"):
        m = get_json(f"/metrics/live/{name}").get("metrics") or {}
        fields = []
        for key, label in (("backend_inference_latency_ms", "model"),
                           ("server_pipeline_latency_ms", "pipeline"),
                           ("worker_queue_delay_ms", "queue")):
            v = m.get(key)
            if v is not None:
                fields.append(f"{label} {v:.0f} ms")
        parts.append(f"{name}: " + (", ".join(fields) if fields else "no data"))
    return "INFO", " | ".join(parts)


CHECKS = [
    # name, function, needs you to do something
    ("docker", check_docker, False),
    ("health", check_health, False),
    ("video", check_video, False),
    ("face", check_face, False),
    ("emotion", check_emotion, False),
    ("gesture", check_gesture_backend, False),
    ("audio", check_audio, False),
    ("events", check_events, False),
    ("latency", check_latency, False),
    ("nod", make_gesture_check("nod", "Nod your head: down, then up, quickly"), True),
    ("shake", make_gesture_check("shake_head", "Shake your head left and right, quickly"), True),
    ("handup", make_gesture_check("one_hand_up", "Raise one hand above your head and hold it"), True),
    ("speech", check_speech, True),
]


def cmd_check(args):
    wanted = [n.lower() for n in args.names]
    known = [c[0] for c in CHECKS]
    unknown = [n for n in wanted if n not in known]
    if unknown:
        say(f"Unknown check(s): {', '.join(unknown)}")
        say(f"Available: {', '.join(known)}")
        return 2

    # If the orchestrator is not reachable, say so once instead of failing every check.
    reachable = True
    try:
        requests.get(BASE + "/health", timeout=3).raise_for_status()
    except Exception:
        reachable = False
    needs_server = [n for n in (wanted or known) if n != "docker"]
    if not reachable and needs_server:
        say(f"Cannot reach the orchestrator at {BASE}.")
        say("Start it with start_perception.cmd (or: perception_ctl.py up), wait for it to finish, then run the checks again.")
        if not wanted or "docker" in wanted:
            status, detail, *hint = check_docker()
            say(f"[{status}] docker: {detail}")
            if hint:
                say(f"       what to try: {hint[0]}")
        return 1

    results = []
    for name, fn, interactive in CHECKS:
        if wanted and name not in wanted:
            continue
        if not wanted and interactive and args.skip_interactive:
            continue
        try:
            out = fn()
        except Exception as e:
            out = ("FAIL", f"could not run: {e!r}", "Is the orchestrator running? Start it with start_perception.cmd")
        status, detail = out[0], out[1]
        hint = out[2] if len(out) > 2 else None
        say(f"[{status}] {name}: {detail}")
        if status == "FAIL" and hint:
            say(f"       what to try: {hint}")
        results.append(status)

    passed, failed = results.count("PASS"), results.count("FAIL")
    say("")
    say(f"Summary: {passed} passed, {failed} failed")
    return 1 if failed else 0


# ----------------------------------------------------------------------------
# watch
# ----------------------------------------------------------------------------
async def _watch():
    import websockets
    last_label = None
    say(f"Connected to {WS_URL}. Press Ctrl+C to stop.")
    async with websockets.connect(WS_URL) as ws:
        async for msg in ws:
            e = json.loads(msg)
            kind = e.get("event_type")
            payload = e.get("payload") or {}
            pred = payload.get("prediction") or {}
            if kind == "emotion_update":
                label = pred.get("dominant_label") or ("no face" if not payload.get("face_detected") else None)
                if label and label != last_label:
                    say(f"EMOTION  {label}")
                    last_label = label
            elif kind == "gesture_update":
                g = pred.get("instant_gesture")
                if g and g != "none":
                    say(f"GESTURE  {g}")
            elif kind == "asr_update":
                text = payload.get("transcript")
                if text:
                    say(f"SPEECH   {text}")


def cmd_watch(args):
    try:
        import websockets  # noqa: F401
    except ImportError:
        say("Run first: client\\.venv\\Scripts\\pip install websockets")
        return 1
    try:
        asyncio.run(_watch())
    except KeyboardInterrupt:
        pass
    return 0


# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="Start, stop and test the local perception stack.")
    sub = p.add_subparsers(dest="command", required=True)

    up = sub.add_parser("up", help="start containers and the camera/mic senders")
    up.add_argument("--no-video", action="store_true")
    up.add_argument("--no-audio", action="store_true")
    up.add_argument("--no-browser", action="store_true")
    up.set_defaults(fn=cmd_up)

    down = sub.add_parser("down", help="stop the senders and the containers")
    down.add_argument("--keep-backend", action="store_true", help="leave the containers running")
    down.set_defaults(fn=cmd_down)

    chk = sub.add_parser("check", help="run the checks")
    chk.add_argument("names", nargs="*", help="check names (default: all)")
    chk.add_argument("--skip-interactive", action="store_true", help="skip the checks that need you to nod, speak, etc.")
    chk.set_defaults(fn=cmd_check)

    w = sub.add_parser("watch", help="print live events")
    w.set_defaults(fn=cmd_watch)

    args = p.parse_args()
    sys.exit(args.fn(args))


if __name__ == "__main__":
    main()
