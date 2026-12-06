# Debate Warm-Up Coach: STARTER (Codingal AI Expert, Module 6 Lesson 3 assignment)
# Lines marked (given) are done for you. Your job is PART 1 to PART 3. Do them in order and run with --file after each.
# Stop: it ends by itself after the last round, or press Ctrl+C. Errors appear in this terminal.
# Put this file in your Live Captions folder, next to the "test_clips" folder (and "models", if it is there already).
# Run: python warmup_coach.py  (microphone)  or  python warmup_coach.py --file test_clips/twister_seashells.wav  (more clips allowed)
import os, subprocess, sys

# (given) A. Installs and loads the packages (the same ones as Live Captions).
PACKAGES = ["numpy", "sounddevice", "faster-whisper"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *PACKAGES])

import random, urllib.request, zipfile
import numpy as np
from faster_whisper import WhisperModel, decode_audio

# (given) B. Settings: the model (the same one as Live Captions), 16,000 numbers a second, the twisters, --file.
MODEL_ZIP = "https://codingal.s3.ap-south-1.amazonaws.com/media/blackops/lesson-plan-assets/M6_model_whisper-base-int8-c7f5.zip"   # <<< S3 LINK: the same model as Live Captions (64 MB, once)
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "models", "whisper-base-int8")       # already there if Live Captions has run in this folder
RATE = 16000
TWISTERS = ["She sells seashells by the seashore.", "Peter Piper picked a peck of pickled peppers.",
            "How much wood would a woodchuck chuck if a woodchuck could chuck wood?", "Red lorry, yellow lorry.",
            "Six slippery snails slid slowly seaward.", "Fred fed Ted bread, and Ted fed Fred bread."]
FILES = [a for a in sys.argv[sys.argv.index("--file") + 1:] if not a.startswith("--")] if "--file" in sys.argv else []

# (given) C. Downloads the model the first time only (skipped when Live Captions already did it), then loads Whisper.
if not os.path.isdir(MODEL):                        # first run only: download the model once, then work offline
    print("First run: downloading the Whisper model (64 MB). This happens only once...")
    urllib.request.urlretrieve(MODEL_ZIP, os.path.join(HERE, "model.zip"))
    with zipfile.ZipFile(os.path.join(HERE, "model.zip")) as pack:
        pack.extractall(os.path.join(HERE, "models"))
    os.remove(os.path.join(HERE, "model.zip"))
whisper = WhisperModel(MODEL, device="cpu", compute_type="int8", cpu_threads=max(1, (os.cpu_count() or 2) // 2))


# (given) D. The microphone: Enter to start, Enter to stop (the same as Live Captions).
def record():                                       # the microphone: Enter to start, Enter to stop
    import sounddevice
    chunks = []
    input("Press Enter, then say it as fast and as clearly as you can...")
    with sounddevice.InputStream(samplerate=RATE, channels=1, dtype="float32", callback=lambda data, *rest: chunks.append(data[:, 0].copy())):
        input("Listening... press Enter when you finish.")
    return np.concatenate(chunks) if chunks else np.zeros(RATE, np.float32)


def listen(audio):
    # PART 1: Return what Whisper heard in audio, as one line of text.
    #   Run whisper.transcribe() on audio as in Live Captions: English, beam size 1, and the VAD filter switched on.
    #   Then join the text of every segment (strip each one) into one string, with a space between them.
    #   Check: with --file test_clips/twister_peter_piper.wav, "AI heard" shows "Peter Piper picked a pack of pickled peppers."
    segments, _ = whisper.transcribe(audio, language="en", beam_size=1, vad_filter=True)
    return " ".join(seg.text.strip() for seg in segments if seg.text.strip())


def words(text):
    # PART 2: Return the list of words in text, cleaned for comparing: all small letters, no punctuation.
    #   Make text lower case, keep only the letters and the spaces (ch.isalpha() tells you if ch is a letter), then split().
    #   Example: "Sea shells!" gives ["sea", "shells"].
    #   Check: "AI heard" now ends with the number of words, for example (8 words) for Peter Piper.
    cleaned = "".join(ch for ch in text.lower() if ch.isalpha() or ch.isspace())
    return cleaned.split()


def score(target, heard):
    # PART 3: Return two things: the score (0 to 100) and the list of the twister's words the AI missed.
    #   Make said = the words of target and got = the words of heard (use PART 2).
    #   A word of said is missed when it is not in got AND not inside all of got joined with no spaces
    #   (so "woodchuck" still counts when Whisper writes "wood chuck"). Make the list missed.
    #   The score is the share of said that was not missed, times 100, rounded to a whole number.
    #   Check: the four test clips score 100%, 88% (tricky: peck), 100% and 83% (tricky: seashore); average 92%.
    said = words(target)
    got = words(heard)
    if not said:
        return 100, []
    joined = "".join(got)
    missed = [w for w in said if w not in got and w not in joined]
    percent = round(((len(said) - len(missed)) / len(said)) * 100)
    return percent, missed


# (given) E. One round per clip (or 3 random twisters with the microphone): listen (PART 1), score (PART 3), print.
rounds = FILES or random.sample(TWISTERS, 3)        # test mode: one round per clip; microphone: 3 random twisters
total = 0
print("DEBATE WARM-UP COACH: say each tongue twister. Whisper writes what it heard and scores how clear you were.")
for number, item in enumerate(rounds, 1):
    if FILES:
        audio = decode_audio(item, sampling_rate=RATE)
    else:
        print("\nRound %d:  >>> %s <<<" % (number, item))
        audio = record()
    heard = listen(audio)
    target = max(TWISTERS, key=lambda t: score(t, heard)[0]) if FILES else item   # a clip: the twister it matches best
    percent, missed = score(target, heard)
    total += percent
    print("\nRound %d  Twister : %s\n         AI heard: %s  (%d words)" % (number, target, heard or "(nothing)", len(words(heard))))
    print("         Score   : %d%%  %s" % (percent, "*" * (percent // 10)))
    print("         " + ("Tricky words: " + ", ".join(missed) if missed else "Every word was clear!"))
print("\nWARM-UP SCORE: %d%% average over %d rounds" % (total / len(rounds), len(rounds)))