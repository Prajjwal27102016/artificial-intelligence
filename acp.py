# Road-Trip Quiz: STARTER (Codingal AI Expert, Module 6 Lesson 6 assignment)
# Put this file in your Desk Buddy folder, next to quiz_answers/ (the models download there on the first run, about 97 MB).
#     python road_trip_quiz.py            play with your voice: listen to each question, then answer out loud
#     python road_trip_quiz.py --test     uses the 5 recorded answers in quiz_answers/ (no microphone needed)
# Lines marked (given) are done for you. Your job is PART 1 to PART 3. Do them in order and run --test after each one.
# Stop: press Ctrl+C. Errors appear in this terminal.
import os, subprocess, sys

# (given) A. Installs and loads the packages, downloads the models once (the same as Desk Buddy), and the quiz questions.
PACKAGES = ["numpy", "onnxruntime", "sherpa-onnx", "faster-whisper", "soundfile", "sounddevice", "phonemizer", "espeakng-loader"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *PACKAGES])
import glob, io, random, re, urllib.request, zipfile
import espeakng_loader, faster_whisper, numpy as np, onnxruntime, sherpa_onnx, soundfile
from phonemizer.backend import EspeakBackend
from phonemizer.backend.espeak.wrapper import EspeakWrapper

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_LINK = {"silero_vad": "https://codingal.s3.ap-south-1.amazonaws.com/media/blackops/lesson-plan-assets/M6_model_silero_vad-3183.zip", "whisper-base-int8": "https://codingal.s3.ap-south-1.amazonaws.com/media/blackops/lesson-plan-assets/M6_model_whisper-base-int8-c7f5.zip", "kitten-tts-micro": "https://codingal.s3.ap-south-1.amazonaws.com/media/blackops/lesson-plan-assets/M6_model_kitten-tts-micro-ee18.zip"}     # <-- the same Module 6 model download as Desk Buddy
MODELS = os.environ.get("M6_MODELS", os.path.join(HERE, "models"))
for name in ("silero_vad", "whisper-base-int8", "kitten-tts-micro"):   # already there if Desk Buddy has run in this folder
    if not os.path.isdir(os.path.join(MODELS, name)):
        print("First run: downloading the %s model..." % name)
        zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(MODEL_LINK[name]).read())).extractall(MODELS)
TEST = "--test" in sys.argv                         # --test: the answers come from quiz_answers/ instead of the microphone
RECORDED = iter(sorted(glob.glob(os.path.join(HERE, "quiz_answers", "*.wav"))))
if not TEST: import sounddevice
QUIZ = [("How many days are there in a week?", ["7", "seven"]), ("What is the biggest planet in our solar system?", ["jupiter"]),
        ("What colour is the sky on a sunny day?", ["blue"]), ("How many months are there in a year?", ["12", "twelve"]),
        ("What is the capital city of France?", ["paris"]), ("How many legs does a spider have?", ["8", "eight"]),
        ("Which animal is called the king of the jungle?", ["lion"]), ("What do bees make?", ["honey"])]
ROUNDS = 5                                          # questions per game

# (given) B. The same three models as Desk Buddy: Silero VAD and Whisper (ears), Kitten TTS (mouth).
vad = sherpa_onnx.VoiceActivityDetector(sherpa_onnx.VadModelConfig(silero_vad=sherpa_onnx.SileroVadModelConfig(
    model=os.path.join(MODELS, "silero_vad", "silero_vad.onnx"), min_silence_duration=0.8), sample_rate=16000), buffer_size_in_seconds=30)
ears = faster_whisper.WhisperModel(os.path.join(MODELS, "whisper-base-int8"), device="cpu", compute_type="int8")
EspeakWrapper.set_library(espeakng_loader.get_library_path()); EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
PHONEMES = EspeakBackend(language="en-us", preserve_punctuation=True, with_stress=True)
SYMBOLS = "$;:,.!?¡¿—…\"«»\"\" ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"
VOICES = np.load(os.path.join(MODELS, "kitten-tts-micro", "voices.npz"))
mouth = onnxruntime.InferenceSession(os.path.join(MODELS, "kitten-tts-micro", "kitten_tts_micro_v0_8.onnx"))
tidy = lambda words: " ".join(re.findall(r"[a-z0-9]+", words.lower()))   # "12." -> "12", "It's Paris!" -> "it s paris"


# (given) C. The ears and the mouth, as in Desk Buddy: listen() records an answer, hear() writes it down, say() speaks.
def listen():                                       # the player's answer: until Silero hears them stop (or a recording)
    if TEST:
        return soundfile.read(next(RECORDED), dtype="float32")[0]
    vad.reset()
    with sounddevice.InputStream(samplerate=16000, channels=1, dtype="float32", blocksize=512) as mic:
        while vad.empty():
            vad.accept_waveform(mic.read(512)[0][:, 0])
    return np.array(vad.front.samples, np.float32)


def hear(sound):                                    # Whisper writes down the answer
    parts, info = ears.transcribe(sound, language="en", beam_size=1)
    text = " ".join(part.text.strip() for part in parts)
    print("Player: %s" % text)
    return text


def say(text, voice="expr-voice-4-f"):              # Kitten TTS reads it out (voice Rosie, the quiz host)
    phonemes = " ".join(re.findall(r"\w+|[^\w\s]", PHONEMES.phonemize([text])[0]))
    ids = [0] + [SYMBOLS.index(c) for c in phonemes if c in SYMBOLS] + [10, 0]
    sound = mouth.run(None, {"input_ids": np.array([ids], np.int64), "style": VOICES[voice][min(len(text), 399)][None], "speed": np.array([1.0], np.float32)})[0].reshape(-1)[:-5000]
    print("Host: %s" % text)
    if TEST: return soundfile.write(os.path.join(HERE, "quiz_reply.wav"), sound, 24000)
    sounddevice.play(sound, 24000, blocking=True)


def play_round(number, question, good):
    # PART 1: Play one question through the whole voice pipeline and return 1 for a right answer, 0 for a wrong one.
    #   Say "Question <number>. <question>" with say(). Then listen() for the answer, give it to hear(), and give
    #   what hear() writes down, with good, to is_right(). If it is right, say "Correct!" and return 1. Otherwise say
    #   "Not quite. The answer is <the last good answer>." (good[-1], with .title() for a capital letter) and return 0.
    #   Check: with --test the host asks 5 questions and you see 5 "Player:" lines; every answer is "Not quite" for now.
    say("Question %d. %s" % (number, question))
    sound = listen()
    heard = hear(sound)
    if is_right(heard, good):
        say("Correct!")
        return 1
    say("Not quite. The answer is %s." % good[-1].title())
    return 0


def is_right(heard, good):
    # PART 2: Return True if any word the player said is one of the good answers, otherwise False.
    #   tidy(heard) makes the words lower case with no punctuation ("12." becomes "12"); .split() makes a list of words.
    #   Use any(): is any word in that list also in good?
    #   Check: with --test, questions 1, 3 and 4 are "Correct!" and the score is 3 out of 5.
    words = tidy(heard).split()
    return any(word in good for word in words)


def final_words(score):
    # PART 3: Return something kind to say for the score. All ROUNDS right: "A perfect score! You are the road-trip champion!"
    #   3 or more: "Well played! You know a lot."   Fewer: "Good try! Let's play again after the next stop."
    #   Check: with --test the last line is "Host: You scored 3 out of 5. Well played! You know a lot."
    if score == ROUNDS:
        return "A perfect score! You are the road-trip champion!"
    if score >= 3:
        return "Well played! You know a lot."
    return "Good try! Let's play again after the next stop."


# (given) D. The game: 5 questions (the first 5 in --test, random ones otherwise), the score, and the goodbye.
questions = QUIZ[:ROUNDS] if TEST else random.sample(QUIZ, ROUNDS)
say("Welcome to the Road-Trip Quiz! Answer out loud after each question.")
score = sum(play_round(number, question, good) for number, (question, good) in enumerate(questions, 1))
say("You scored %d out of %d. %s" % (score, ROUNDS, final_words(score)))