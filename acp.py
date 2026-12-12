# Talking Quiz Host: STARTER (Codingal AI Expert, Module 6 Lesson 4 assignment)
# Lines marked (given) are done for you. Your job is PART 1 to PART 3. Do them in order and run with --auto after each.
# Keep this file in your Story Narrator folder (if the "models" folder is missing, the voice model downloads by itself).
# Run: python quiz_host.py  (listen, then type a, b, c or d)   or, to test: python quiz_host.py --auto ba-dc  (no sound)
# Stop: press Ctrl+C. Errors appear in this terminal.
import os, subprocess, sys

# (given) A. Installs and loads the packages (the same ones as Story Narrator).
PACKAGES = ["numpy", "onnxruntime", "soundfile", "sounddevice", "phonemizer", "espeakng-loader"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *PACKAGES])

import json, queue, re, threading, time, urllib.request, zipfile
import espeakng_loader, numpy as np, onnxruntime, soundfile
from phonemizer.backend import EspeakBackend
from phonemizer.backend.espeak.wrapper import EspeakWrapper

# (given) B. Settings: the shared voice model, the breath, 15 seconds to answer, END, the quiz (question, 4 choices, answer).
MODEL_URL = "https://codingal.s3.ap-south-1.amazonaws.com/media/blackops/lesson-plan-assets/M6_model_kitten-tts-micro-ee18.zip"    # the same shared voice model as Story Narrator
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("M6_MODELS", os.path.join(HERE, "models"))
MODEL = os.path.join(MODELS, "kitten-tts-micro")
RATE, PAUSE, SECONDS, END = 24000, 0.4, 15, r"(?<=[.!?])\s+"   # sample rate, breath, seconds to answer, where a sentence ends
QUIZ = [("Which animal says moo?", ["A cat", "A cow", "A duck", "A dog"], "b"),
        ("How many legs does a spider have?", ["Eight", "Six", "Four", "Two"], "a"),
        ("Which animal has a very long neck?", ["A mouse", "A frog", "A giraffe", "A snail"], "c"),
        ("What do bees make?", ["Milk", "Bread", "Juice", "Honey"], "d"),
        ("Which animal can fly?", ["A fish", "An owl", "A cat", "A horse"], "b")]
AUTO = sys.argv[sys.argv.index("--auto") + 1] if "--auto" in sys.argv else None   # test mode: one answer per question, "-" = none

# (given) C. Downloads the model if needed, then loads the phonemizer, the symbol numbers, the voices and Kitten TTS.
if not os.path.exists(os.path.join(MODEL, "config.json")):      # first run only: download the model, then work offline
    print("First run: downloading the voice model (36 MB). Please wait...")
    zipfile.ZipFile(urllib.request.urlretrieve(MODEL_URL)[0]).extractall(MODELS)
EspeakWrapper.set_library(espeakng_loader.get_library_path())
EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
PHONEMES = EspeakBackend(language="en-us", preserve_punctuation=True, with_stress=True)
SYMBOLS = "$;:,.!?¡¿—…\"«»\"\" ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz" \
          "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"
TOKEN = {symbol: number for number, symbol in enumerate(SYMBOLS)}
CONFIG = json.load(open(os.path.join(MODEL, "config.json")))
VOICES = np.load(os.path.join(MODEL, "voices.npz"))
kitten = onnxruntime.InferenceSession(os.path.join(MODEL, CONFIG["model_file"]))


# (given) D. One sentence -> a sound wave: your four TODOs from Story Narrator, in one function.
def speak(sentence, voice):                         # one sentence -> a sound wave, exactly as in Story Narrator
    sounds = " ".join(re.findall(r"\w+|[^\w\s]", PHONEMES.phonemize([sentence])[0]))
    ids = [0] + [TOKEN[s] for s in sounds if s in TOKEN] + [0]
    style = VOICES[CONFIG["voice_aliases"][voice]][min(len(sentence), 399)][None]
    return kitten.run(None, {"input_ids": np.array([ids], np.int64), "style": style, "speed": np.array([1.0], np.float32)})[0][:-5000]


def question_line(number, question, choices):
    parts = [f"Question {number}. {question}"]
    for letter, choice in zip("ABCD", choices):
        parts.append(f"{letter}: {choice}.")
    return " ".join(parts)


def host(text, voice):
    breath = np.zeros(int(RATE * PAUSE), np.float32)
    waves = []
    for sentence in re.split(END, text):
        sentence = sentence.strip()
        if sentence:
            waves.append(speak(sentence, voice))
            waves.append(breath)
    return np.concatenate(waves) if waves else np.zeros(RATE, np.float32)


def reply(answer, right, choices):
    if answer == right:
        return "Correct! Well done.", 1
    prefix = "Time is up!" if answer is None else "Not quite."
    right_choice = choices["abcd".index(right)]
    return f"{prefix} The answer was {right.upper()}, {right_choice}.", 0


# (given) E. Keeps every line for quiz_show.wav and plays it; reads the keyboard in the background.
def say(wave, show):                                # keeps every line for quiz_show.wav, and plays it (not in --auto tests)
    show.append(wave)
    if AUTO is None:
        import sounddevice
        sounddevice.play(wave, RATE)
        sounddevice.wait()


def keyboard(typed):                                # answers typed on the keyboard arrive in the background
    while True:
        typed.put(input().strip().lower()[:1] or None)


# (given) F. The quiz show: each question, a 15-second countdown, the host's reply, the final score, quiz_show.wav.
typed, show, score = queue.Queue(), [], 0
if AUTO is None:
    threading.Thread(target=keyboard, args=(typed,), daemon=True).start()
print("TALKING QUIZ HOST: listen, then type a, b, c or d and press Enter. You have %d seconds!" % SECONDS)
for number, (question, choices, right) in enumerate(QUIZ, 1):
    line = question_line(number, question, choices)
    print("\n" + line)
    say(host(line, "Hugo"), show)
    answer, deadline = None, time.time() + SECONDS
    while AUTO is None and answer is None and time.time() < deadline:
        print("\r   %2d seconds left... " % (deadline - time.time()), end="", flush=True)
        try:
            answer = typed.get(timeout=1)
        except queue.Empty:
            pass
    answer = (None if AUTO[number - 1] == "-" else AUTO[number - 1]) if AUTO else answer   # --auto: the test answer
    text, points = reply(answer, right, choices)
    score += points
    print("\n   You: %s   Host: %s" % (answer or "(no answer)", text))
    say(host(text, "Kiki"), show)
final = "You scored %d out of %d. Great listening!" % (score, len(QUIZ))
print("\n" + final)
say(host(final, "Kiki"), show)
soundfile.write(os.path.join(HERE, "quiz_show.wav"), np.concatenate(show), RATE)
print("Saved quiz_show.wav: %.1f s of quiz show" % (sum(len(w) for w in show) / RATE))


