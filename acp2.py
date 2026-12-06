# 10-Second Challenge: STARTER (Codingal AI Expert, Module 6 Lesson 2 assignment)
# Lines marked (given) are done for you. Your job is PART 1 to PART 3. Do them in order and run with --test after each.
# Stop: press q in the window (or close it). Errors appear in this terminal.
# Put this file in your Smart Recorder folder, next to test_shoutout.wav (the model is already in models/ after class).
# Run: python ten_second_challenge.py  (microphone)  or  python ten_second_challenge.py --file test_shoutout.wav  (add --test: no window)
import os, subprocess, sys

# (given) A. Installs and loads the packages, and downloads the model if it is not there yet (the same as Smart Recorder).
PACKAGES = ["numpy", "onnxruntime", "opencv-python", "soundfile", "sounddevice"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *PACKAGES])
import queue, threading, time, urllib.request, zipfile
import cv2, numpy as np, onnxruntime, soundfile
MODEL_URL = "https://codingal.s3.ap-south-1.amazonaws.com/media/blackops/lesson-plan-assets/M6_model_silero_vad-3183.zip"   # the shared Module 6 model download (1.9 MB), set once it is on S3
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "silero_vad", "silero_vad.onnx")
if not os.path.exists(MODEL):                       # first run only: download the model once (it is already there after class)
    zipfile.ZipFile(urllib.request.urlretrieve(MODEL_URL)[0]).extractall(os.path.join(HERE, "models"))

# (given) B. Settings: Smart Recorder's frame, START, STOP and HOLD; the goal (10 s of real speech) and the radio's
#    limit for a silent gap (DEAD_AIR, 2 s). The notes: the timers, the current gap and the longest gap so far.
RATE, FRAME, START, STOP, HOLD, GOAL, DEAD_AIR = 16000, 512, 0.5, 0.35, 6, 10.0, 2.0   # Smart Recorder's settings; 10 s goal; 2 s gap limit
FILE = sys.argv[sys.argv.index("--file") + 1] if "--file" in sys.argv else None
TEST = "--test" in sys.argv                         # --test: no window; the whole file is one try
vad = onnxruntime.InferenceSession(MODEL)
state = {"memory": np.zeros((2, 1, 128), np.float32), "before": np.zeros(64, np.float32), "speaking": False, "hold": 0, "frames": 0,
         "on": TEST, "speech": 0.0, "clock": 0.0, "quiet": 0.0, "longest": 0.0, "result": "", "running": True}

# (given) C. The sound one frame at a time, the speech chance and the yes-or-no decision: all as in Smart Recorder.
def sounds(path):                                   # the microphone, or a recording (--file): one frame at a time
    if path:
        audio, rate = soundfile.read(path, dtype="float32", always_2d=True)
        audio = np.interp(np.arange(0, len(audio), rate / RATE), np.arange(len(audio)), audio.mean(1)).astype(np.float32)
        for i in range(0, len(audio) - FRAME + 1, FRAME):
            yield audio[i:i + FRAME]
            time.sleep(0 if TEST else FRAME / RATE)
        return
    import sounddevice
    heard = queue.Queue()
    with sounddevice.InputStream(samplerate=RATE, channels=1, blocksize=FRAME, callback=lambda data, *rest: heard.put(data[:, 0].copy())):
        while state["running"]:
            yield heard.get()

def speech_chance(frame):                           # as in Smart Recorder: the chance that this frame is speech
    x = np.concatenate([state["before"], frame])[None]
    state["before"] = frame[-64:]
    chance, state["memory"] = vad.run(None, {"input": x, "state": state["memory"], "sr": np.array(RATE, np.int64)})
    return float(chance[0][0])
def decide(chance, was_speaking):                   # as in Smart Recorder: two thresholds and a short hold
    voice = chance > START or (was_speaking and chance > STOP)
    state["hold"] = HOLD if voice else state["hold"] - 1
    return state["hold"] > 0

def count(speaking):
    # PART 1: Run the two timers. Every frame lasts FRAME / RATE seconds (0.032 s).
    #   Add that to state["clock"] for every frame. Add it to state["speech"] only when speaking is True.
    #   Check: with --test and test_shoutout.wav, the first line says Speech 9.7 s and clock 13.0 s (not 0.0).
    dt = FRAME / RATE
    state["clock"] += dt
    if speaking:
        state["speech"] += dt

def track_pause(speaking):
    # PART 2: Find the longest silent gap between your words.
    #   state["quiet"] is how long the current gap has lasted. When speaking is True, the gap (if any) is over:
    #   keep the bigger of state["longest"] and state["quiet"] in state["longest"], then set state["quiet"] to 0.0.
    #   When speaking is False, add FRAME / RATE to state["quiet"], but only once you have started talking
    #   (state["speech"] is above 0), so the wait before your first word is not a pause.
    #   Check: with --test and test_shoutout.wav, the first line says longest pause 1.5 s.
    if speaking:
        if state["quiet"] > state["longest"]:
            state["longest"] = state["quiet"]
        state["quiet"] = 0.0
    elif state["speech"] > 0:
        state["quiet"] += FRAME / RATE

def result():
    # PART 3: Score the try. Make off: how far state["speech"] is from GOAL, always as a positive number (abs()).
    #   Stars: 3 if off is 0.5 s or less, 2 if 1.5 s or less, 1 if 3 s or less, otherwise 0.
    #   Return the text "Off by %.1f s: " followed by one * per star, or "try again!" when there are no stars.
    #   Check: with --test and test_shoutout.wav, the last line says Off by 0.3 s: ***
    off = abs(state["speech"] - GOAL)
    if off <= 0.5:
        stars = 3
    elif off <= 1.5:
        stars = 2
    elif off <= 3.0:
        stars = 1
    else:
        stars = 0
    suffix = "*" * stars if stars > 0 else "try again!"
    return "Off by %.1f s: %s" % (off, suffix)

# (given) D. Runs in the background: decides for every frame, prints when your voice starts and stops (--test),
#    and runs PART 1 and PART 2 while a try is on. report() gives the numbers, then PART 3's result.
def listen():                                       # runs in the background: decides for every frame, counts while "on"
    try:
        for frame in sounds(FILE):
            was_speaking = state["speaking"]
            state["speaking"] = decide(speech_chance(frame), was_speaking)
            state["frames"] += 1
            if TEST and state["speaking"] != was_speaking:
                print("%5.1f s  voice %s" % (state["frames"] * FRAME / RATE, "starts" if state["speaking"] else "stops"))
            if state["on"]:
                count(state["speaking"])
                track_pause(state["speaking"])
    finally:
        state["running"] = False

def report():                                       # the numbers behind the result, then the result
    return "Speech %.1f s   clock %.1f s   longest pause %.1f s (radio limit %.1f s)\n%s" % (state["speech"], state["clock"], state["longest"], DEAD_AIR, result())

# (given) E. --test runs the whole file as one try and prints the report. Otherwise the window: SPACE starts a try,
#    SPACE again stops it and shows the report. The timer stays hidden: you must feel 10 seconds of speech.
if TEST:
    listen()
    sys.exit(print(report()))
threading.Thread(target=listen, daemon=True).start()
FONT, WHITE, YELLOW = cv2.FONT_HERSHEY_SIMPLEX, (255, 255, 255), (0, 255, 255)
while state["running"]:
    view = np.full((360, 760, 3), 30, np.uint8)
    cv2.putText(view, "10-Second Challenge: a radio shout-out of exactly 10 s of real speech", (20, 40), FONT, 0.65, YELLOW, 2)
    cv2.putText(view, "SPACE start/stop   q quit   (pauses do not count!)", (20, 75), FONT, 0.5, WHITE, 1)
    cv2.circle(view, (60, 160), 35, (60, 200, 60) if state["on"] and state["speaking"] else (90, 90, 90), -1)
    cv2.putText(view, "Timer hidden... stop at 10 s of speech!" if state["on"] else "Press SPACE, then talk", (120, 172), FONT, 1.0, WHITE, 2)
    for i, text in enumerate(state["result"].split("\n")):
        cv2.putText(view, text, (20, 260 + 35 * i), FONT, 0.6, YELLOW, 2)
    cv2.imshow("10-Second Challenge", view)
    key = cv2.waitKey(33) & 255
    if key in (ord("q"), 27) or cv2.getWindowProperty("10-Second Challenge", cv2.WND_PROP_VISIBLE) < 1:
        break
    if key == ord(" ") and state["on"]:             # stop: show how close you got
        state["on"], state["result"] = False, report()
    elif key == ord(" "):                           # start a new try
        state.update(on=True, speech=0.0, clock=0.0, quiet=0.0, longest=0.0, result="")
state["running"] = False
cv2.destroyAllWindows()