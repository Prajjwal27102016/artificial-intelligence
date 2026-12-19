
import os, subprocess, sys
PACKAGES = ["numpy", "onnxruntime", "sherpa-onnx", "faster-whisper", "soundfile", "sounddevice", "phonemizer", "espeakng-loader"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *PACKAGES])
import datetime, glob, io, random, re, threading, time, urllib.parse, urllib.request, webbrowser, zipfile
from pathlib import Path
import espeakng_loader, faster_whisper, numpy as np, onnxruntime, sherpa_onnx, soundfile
from phonemizer.backend import EspeakBackend
from phonemizer.backend.espeak.wrapper import EspeakWrapper
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_LINK = {"silero_vad": "https://codingal.s3.ap-south-1.amazonaws.com/media/blackops/lesson-plan-assets/M6_model_silero_vad-3183.zip", "whisper-base-int8": "https://codingal.s3.ap-south-1.amazonaws.com/media/blackops/lesson-plan-assets/M6_model_whisper-base-int8-c7f5.zip", "kitten-tts-micro": "https://codingal.s3.ap-south-1.amazonaws.com/media/blackops/lesson-plan-assets/M6_model_kitten-tts-micro-ee18.zip"}     # <-- Codingal's download link for the Module 6 models (set before upload)
MODELS = os.environ.get("M6_MODELS", os.path.join(HERE, "models"))
for name in ("silero_vad", "whisper-base-int8", "kitten-tts-micro"):   # 1.8 + 60.9 + 34.5 MB: downloaded once, then offline
    if not os.path.isdir(os.path.join(MODELS, name)):
        print("First run: downloading the %s model..." % name)
        zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(MODEL_LINK[name]).read())).extractall(MODELS)
TEST = "--test" in sys.argv                         # --test: answer recorded questions, search test_desk/, open nothing
HOME = Path(HERE, "test_desk") if TEST else Path.home()
ONEDRIVE = HOME / "OneDrive" if TEST else Path(os.environ.get("OneDrive", HOME / "OneDrive"))   # Windows may move them here
FOLDERS = [HOME / "Desktop", HOME / "Documents", ONEDRIVE / "Desktop", ONEDRIVE / "Documents"]  # the only places it looks
NEVER_OPEN = (".exe", ".msi", ".bat", ".cmd", ".com", ".lnk", ".ps1", ".vbs", ".js", ".sh", ".command", ".py", ".jar")
if not TEST: import sounddevice                     # the microphone and speakers (not needed in test mode)

vad = sherpa_onnx.VoiceActivityDetector(sherpa_onnx.VadModelConfig(silero_vad=sherpa_onnx.SileroVadModelConfig(   # EARS, part 1
    model=os.path.join(MODELS, "silero_vad", "silero_vad.onnx"), min_silence_duration=0.8), sample_rate=16000), buffer_size_in_seconds=30)
ears = faster_whisper.WhisperModel(os.path.join(MODELS, "whisper-base-int8"), device="cpu", compute_type="int8")   # EARS, part 2
EspeakWrapper.set_library(espeakng_loader.get_library_path()); EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
PHONEMES = EspeakBackend(language="en-us", preserve_punctuation=True, with_stress=True)   # letters -> speech sounds
SYMBOLS = "$;:,.!?¡¿—…\"«»\"\" ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyzɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"
VOICES = np.load(os.path.join(MODELS, "kitten-tts-micro", "voices.npz"))
mouth = onnxruntime.InferenceSession(os.path.join(MODELS, "kitten-tts-micro", "kitten_tts_micro_v0_8.onnx"))   # MOUTH
tidy = lambda words: " ".join(re.findall(r"[a-z0-9]+", words.lower()))   # "Science_Notes!" -> "science notes"

def listen():                                       # EARS, part 1: record until Silero hears you stop talking
    vad.reset()
    with sounddevice.InputStream(samplerate=16000, channels=1, dtype="float32", blocksize=512) as mic:
        while vad.empty():                          # nothing finished yet: keep feeding Silero 512 numbers at a time
            vad.accept_waveform(mic.read(512)[0][:, 0])
    return np.array(vad.front.samples, np.float32)  # the sentence, from when you started to when you stopped

def hear(sound):                                    # EARS, part 2: Whisper turns the sound into words
    start = time.time()
    parts, info = ears.transcribe(sound, language="en", beam_size=1)
    text = " ".join(part.text.strip() for part in parts)
    print("You: %s   (%.1f s to understand)" % (text, time.time() - start))
    return text

def find_files(name):                               # files on the Desktop or in Documents (or one folder down) that match
    paths = [path for folder in FOLDERS for path in sorted(folder.glob("*")) + sorted(folder.glob("*/*"))]
    return [path for path in paths if path.is_file() and tidy(name) in tidy(path.stem) and not path.name.startswith((".", "~"))]

def go(target):                                     # opens a web link or a file in its own app; --test only prints it
    print("  Opening:", target if isinstance(target, str) else target.name)
    if TEST: return                                 # test mode: nothing really opens
    if isinstance(target, str): return webbrowser.open(target)   # a link: the default web browser
    if sys.platform == "win32": return os.startfile(target)      # Windows: like double-clicking the file
    subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", target])   # macOS: open, Linux: xdg-open

def brain(heard):                                   # BRAIN: simple rules turn the words into a reply (and maybe an action)
    text = tidy(heard.replace("+", " plus ").replace(" - ", " minus ").replace("×", " times ").replace("/", " divided by "))
    search = re.search(r"search (?:google )?for (.+)", text)
    if search:
        go("https://www.google.com/search?q=" + urllib.parse.quote_plus(search[1]))
        return "Searching Google for %s." % search[1]
    file = re.search(r"(open|find) (?:the |my )?files? (?:called |named )?(.+)", text)
    if file:
        found = [path for path in find_files(file[2]) if file[1] == "find" or path.suffix.lower() not in NEVER_OPEN]
        print("  Found:", ", ".join("%s (in %s)" % (path.name, path.parent.name) for path in found) or "nothing")
        if file[1] == "open" and found:
            go(found[0])
            return "Opening %s." % found[0].stem
        return "I found %d file%s called %s." % (len(found), "" if len(found) == 1 else "s", file[2])
    maths = re.search(r"(\d+) (plus|minus|times|multiplied by|divided by) (\d+)", text)
    if maths:
        a, b = int(maths[1]), int(maths[3])
        value = {"plus": a + b, "minus": a - b, "times": a * b, "multiplied by": a * b, "divided by": a / b if b else None}[maths[2]]
        return "Nobody can divide by zero!" if value is None else "%s is %g." % (maths[0], round(value, 2))
    timer = re.search(r"timer for (\d+) (second|minute)", text)
    if timer:
        threading.Timer(int(timer[1]) * (60 if timer[2] == "minute" else 1), say, ["Ding ding! Your timer is done."]).start()
        return "Timer set for %s %ss." % (timer[1], timer[2])
    if "time" in text.split(): return "It is %s." % datetime.datetime.now().strftime("%I:%M %p").lstrip("0")
    if "date" in text.split() or "day" in text.split(): return datetime.date.today().strftime("Today is %A, %d %B %Y.").replace(" 0", " ")
    if "joke" in text.split(): return random.choice(["Why was the maths book sad? It had too many problems.", "What do computers eat? Microchips!"])
    return "Sorry, I can tell the time, the date or a joke, set a timer, do maths, search Google, or find and open files."

def say(text, voice="expr-voice-2-m"):              # MOUTH: Kitten TTS turns the reply into speech (24,000 numbers a second)
    phonemes = " ".join(re.findall(r"\w+|[^\w\s]", PHONEMES.phonemize([text])[0]))
    ids = [0] + [SYMBOLS.index(c) for c in phonemes if c in SYMBOLS] + [10, 0]
    sound = mouth.run(None, {"input_ids": np.array([ids], np.int64), "style": VOICES[voice][min(len(text), 399)][None], "speed": np.array([1.0], np.float32)})[0].reshape(-1)[:-5000]
    print("Buddy: %s   (%.1f s of speech)" % (text, len(sound) / 24000))
    if TEST: return soundfile.write(os.path.join(HERE, "reply.wav"), sound, 24000)   # test mode: save the last reply instead
    sounddevice.play(sound, 24000, blocking=True)

if TEST:
    for path in sys.argv[sys.argv.index("--test") + 1:] or sorted(glob.glob(os.path.join(HERE, "test_questions", "*.wav"))):
        say(brain(hear(soundfile.read(path, dtype="float32")[0])))
    sys.exit()
while input("\nPress Enter, then talk (q to quit) > ").strip().lower() != "q":
    say(brain(hear(listen())))

