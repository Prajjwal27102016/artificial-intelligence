import argparse
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import zipfile

# ---------------------------------------------------------------- packages
REQUIRED = {"numpy": "numpy", "onnxruntime": "onnxruntime", "soundfile": "soundfile",
            "sounddevice": "sounddevice", "phonemizer": "phonemizer", "espeakng_loader": "espeakng-loader"}


def pip_install(names):
    print("Installing", ", ".join(names), "...")
    result = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *names])
    importlib.invalidate_caches()
    return result.returncode == 0


def ensure_packages():
    """Install only what is missing, so normal runs start instantly."""
    missing = [pip_name for module, pip_name in REQUIRED.items() if importlib.util.find_spec(module) is None]
    if missing and not pip_install(missing):
        sys.exit("Could not install the packages. Try by hand:  python -m pip install -r requirements.txt")


ensure_packages()
import espeakng_loader                                           # noqa: E402  (imported after the install check on purpose)
import numpy as np                                               # noqa: E402
import onnxruntime                                               # noqa: E402
import soundfile                                                 # noqa: E402
from phonemizer.backend import EspeakBackend                     # noqa: E402
from phonemizer.backend.espeak.wrapper import EspeakWrapper      # noqa: E402

# ---------------------------------------------------------------- settings
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.environ.get("M6_MODELS", os.path.join(HERE, "models"))
MODEL = os.path.join(MODELS, "kitten-tts-micro")                 # Kitten TTS micro 0.8: 8 voices, 24,000 numbers a second
MODEL_URL = "https://codingal.s3.ap-south-1.amazonaws.com/media/blackops/lesson-plan-assets/M6_model_kitten-tts-micro-ee18.zip"   # Codingal's shared Module 6 voice model (36 MB, first run only)
FALLBACK_REPO = "KittenML/kitten-tts-micro-0.8"                  # used if the Codingal link is dead (Hugging Face)
RATE = 24000                                                     # the voice's sample rate
PAUSE, PARAGRAPH_PAUSE = 0.4, 0.8                                # a breath after each sentence; a longer one after each paragraph
MAX_CHARS = 400                                                  # longest piece sent to the voice at once (Kitten TTS's own limit)
TRIM = 5000                                                      # Kitten ends every wave with 5,000 numbers of quiet: cut them
SPEEDS = {"slow": 0.8, "normal": 1.0, "fast": 1.3}
DEFAULT_VOICE = "Luna"
TEST_STORY = 'Mr. Smith has 3 cats. "Come here!" he said. The cats did not move, so he waited until 5 p.m. and tried again'
# Words that end in a full stop without ending the sentence ("Mr. Smith", "Dr. Rao", "Jan. 5")
ABBREVIATIONS = {"dr", "prof", "mr", "mrs", "ms", "jr", "sr", "vs", "mt", "fig", "figs", "pp", "ch", "sec",
                 "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "al"}
# What the voice should say instead (the dot after an abbreviation would otherwise become a stray pause)
SPOKEN = {"dr": "Doctor", "prof": "Professor", "mr": "Mister", "mrs": "Misses", "ms": "Ms", "jr": "Junior", "sr": "Senior",
          "vs": "versus", "mt": "Mount", "fig": "Figure", "figs": "Figures", "pp": "pages", "ch": "chapter", "sec": "section",
          "jan": "January", "feb": "February", "mar": "March", "apr": "April", "jun": "June", "jul": "July", "aug": "August",
          "sep": "September", "sept": "September", "oct": "October", "nov": "November", "dec": "December"}
# Kitten TTS 0.8's list: every symbol has a number (identical to the official table)
SYMBOLS = "$;:,.!?¡¿—…\"«»\"\" ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz" \
          "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ"
TOKEN = {symbol: number for number, symbol in enumerate(SYMBOLS)}
END_TOKEN = TOKEN["…"]                                           # token 10: the official program ends every input with it, then 0


# ---------------------------------------------------------------- model files
def model_files():
    """Return (config, model path, voices path) when the model folder is complete, otherwise None."""
    try:
        with open(os.path.join(MODEL, "config.json"), encoding="utf-8") as file:
            config = json.load(file)
    except (OSError, ValueError):
        return None
    onnx_path = os.path.join(MODEL, config.get("model_file", ""))
    voices_path = os.path.join(MODEL, config.get("voices", "voices.npz"))
    if os.path.isfile(onnx_path) and os.path.isfile(voices_path):
        return config, onnx_path, voices_path
    return None


def show_progress(blocks, block_size, total):
    if total > 0:
        print("\r  %3d%%" % min(100, blocks * block_size * 100 // total), end="", flush=True)


def download_fallback():
    print(f"Trying the public model {FALLBACK_REPO} from Hugging Face instead...")
    try:
        try:
            from huggingface_hub import snapshot_download
        except ImportError:
            if not pip_install(["huggingface-hub"]):
                raise
            from huggingface_hub import snapshot_download
        snapshot_download(repo_id=FALLBACK_REPO, local_dir=MODEL)
    except Exception as err:
        sys.exit(f"Could not download the voice model ({err}).\nCheck your internet connection and run again.")
    found = model_files()
    if not found:
        sys.exit(f"The download finished but the model files are not complete in {MODEL}.\nDelete that folder and run again.")
    return found


def ensure_model():
    """Return the model files. Downloads them once, then everything works offline."""
    found = model_files()
    if found:
        return found
    print("First run: downloading the voice model (36 MB). Please wait...")
    os.makedirs(MODELS, exist_ok=True)
    zip_path = os.path.join(HERE, "model.zip")
    try:
        urllib.request.urlretrieve(MODEL_URL, zip_path, show_progress)
        print()
        with zipfile.ZipFile(zip_path) as pack:
            pack.extractall(MODELS)
    except (OSError, zipfile.BadZipFile) as err:                 # URLError is a kind of OSError
        print(f"\nCould not get the Codingal model ({err}).")
    finally:
        if os.path.exists(zip_path):
            os.remove(zip_path)
    return model_files() or download_fallback()


# ---------------------------------------------------------------- the AI part
class Narrator:
    def __init__(self, config, onnx_path, voices_path):
        EspeakWrapper.set_library(espeakng_loader.get_library_path())   # espeak-ng: installed by pip, it knows how English words sound
        os.environ["ESPEAK_DATA_PATH"] = espeakng_loader.get_data_path()
        if hasattr(EspeakWrapper, "set_data_path"):                     # newer phonemizer versions only
            EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        self.phonemes = EspeakBackend(language="en-us", preserve_punctuation=True, with_stress=True)
        self.voices = np.load(voices_path)                              # each voice: 400 style vectors of 256 numbers
        self.aliases = config.get("voice_aliases", {})                  # "Luna" -> the model's own voice name
        self.priors = config.get("speed_priors", {})                    # some voices need a speed correction
        self.names = list(self.aliases) or list(self.voices.files)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)   # the AI uses half the cores
        options.log_severity_level = 3
        self.session = onnxruntime.InferenceSession(onnx_path, options)

    def speak(self, piece, voice, speed):
        """One piece of text in; its speech sounds, their numbers and a sound wave out."""
        sounds = self.phonemes.phonemize([piece])[0]                    # letters -> speech sounds, e.g. "tough" -> tˈʌf
        sounds = " ".join(re.findall(r"\w+|[^\w\s]", sounds))           # one space around every word and mark, as Kitten TTS does
        ids = [0] + [TOKEN[s] for s in sounds if s in TOKEN] + [END_TOKEN, 0]   # speech sounds -> numbers, with start and end tokens
        key = self.aliases.get(voice, voice)
        styles = self.voices[key]
        style = styles[min(len(piece), len(styles) - 1)][None]          # the voice: 256 numbers
        speed = speed * self.priors.get(key, 1.0)
        outputs = self.session.run(None, {"input_ids": np.array([ids], np.int64), "style": style,
                                          "speed": np.array([speed], np.float32)})
        wave = np.asarray(outputs[0], np.float32).reshape(-1)[:-TRIM]
        return sounds, ids, wave


# ---------------------------------------------------------------- cutting the story into pieces
def tidy(text):
    """Straight quotes and plain spaces, so the voice never meets a symbol it does not know."""
    for old, new in (("\u201c", '"'), ("\u201d", '"'), ("\u2018", "'"), ("\u2019", "'"), ("\u00a0", " ")):
        text = text.replace(old, new)
    return text


def split_sentences(paragraph):
    """Cut a paragraph after . ! or ?, but not after Mr. / Dr. / 5 p.m. or inside "Come here!" he said."""
    sentences, start = [], 0
    for match in re.finditer(r"[.!?]+[\"')\]]*(?=\s|$)", paragraph):
        mark = match.group()
        before = paragraph[start:match.start()]
        after = paragraph[match.end():].lstrip()
        word = re.search(r"([A-Za-z]+)$", before)
        if mark == "." and word and word.group(1).lower() in ABBREVIATIONS:
            continue                                                    # Mr. Smith: keep going
        if mark == "." and re.search(r"\b[ap]\.m$", before, re.IGNORECASE) and after[:1].islower():
            continue                                                    # 5 p.m. to fly: keep going
        if mark[-1] in "\"')]" and after[:1].islower():
            continue                                                    # "Come here!" he said.: one sentence
        sentences.append(paragraph[start:match.end()].strip())
        start = match.end()
    if paragraph[start:].strip():
        sentences.append(paragraph[start:].strip())
    return sentences


def expand(sentence):
    """Mr. -> Mister, Dr. -> Doctor, 5 p.m. -> 5 PM: written out, so the voice reads them cleanly."""
    sentence = re.sub(r"\b([ap])\.m\.?", lambda m: m.group(1).upper() + "M", sentence, flags=re.IGNORECASE)
    pattern = r"\b(%s)\." % "|".join(SPOKEN)
    return re.sub(pattern, lambda m: SPOKEN[m.group(1).lower()], sentence, flags=re.IGNORECASE)


def finish(piece, carries_on):
    """Every piece ends with a mark the voice knows: a full stop, or a comma when the sentence carries on in the next piece."""
    if piece.rstrip("\"')]")[-1:] in ".!?,;:…":
        return piece
    return piece + ("," if carries_on else ".")


def cut_long(sentence):
    """A sentence longer than MAX_CHARS is cut at word boundaries."""
    if len(sentence) <= MAX_CHARS:
        return [sentence]
    parts, current = [], ""
    for word in sentence.split():
        if current and len(current) + len(word) + 1 > MAX_CHARS:
            parts.append(current)
            current = word
        else:
            current = current + " " + word if current else word
    return parts + [current]


def story_to_pieces(story):
    """The story as a list of (piece, ends_a_paragraph). Paragraphs are separated by a blank line."""
    pieces = []
    for paragraph in re.split(r"\n\s*\n", tidy(story)):
        paragraph = " ".join(paragraph.split())                         # lines of one paragraph become one line
        sentences = split_sentences(paragraph)
        for sentence_number, sentence in enumerate(sentences):
            parts = cut_long(expand(sentence))
            for part_number, part in enumerate(parts):
                carries_on = part_number < len(parts) - 1               # only a piece cut from a long sentence
                ends_paragraph = sentence_number == len(sentences) - 1 and not carries_on
                pieces.append((finish(part, carries_on), ends_paragraph))
    return pieces


def narrate(narrator, story, voice, speed):
    """Reads the story piece by piece, with a breath after each."""
    book = []
    pieces = story_to_pieces(story)
    for number, (piece, ends_paragraph) in enumerate(pieces, 1):
        sounds, ids, wave = narrator.speak(piece, voice, speed)
        book += [wave, np.zeros(int(RATE * (PARAGRAPH_PAUSE if ends_paragraph else PAUSE)), np.float32)]
        print("[%d] %s\n    speech sounds: %s\n    %d tokens -> %.1f s of speech" % (number, piece, sounds[:70], len(ids), len(wave) / RATE))
    return np.concatenate(book) if book else np.zeros(RATE, np.float32)


# ---------------------------------------------------------------- questions and story
def parse_args():
    parser = argparse.ArgumentParser(description="Story Narrator: reads a story aloud and saves it as an audiobook (works offline after the first run).")
    parser.add_argument("--file", metavar="TEXT_FILE", help="read the story from this text file instead of typing it")
    parser.add_argument("--voice", help="voice name, e.g. Luna (skips the question)")
    parser.add_argument("--speed", choices=list(SPEEDS), help="slow, normal or fast (skips the question)")
    parser.add_argument("--test", action="store_true", help="no questions and no sound: narrate and save only")
    return parser.parse_args()


def choose(args, names):
    lookup = {name.lower(): name for name in names}
    default = lookup.get(DEFAULT_VOICE.lower(), names[0])
    voice, pace = args.voice, args.speed
    if voice is None:
        voice = default if args.test else input("Pick a voice (Enter = %s): " % default).strip()
    voice = lookup.get(voice.lower(), None) if voice else default
    if voice is None:
        print("That voice is not in the list, so I will use %s." % default)
        voice = default
    if pace is None:
        pace = "normal" if args.test else input("Speed: slow, normal or fast (Enter = normal): ").strip().lower()
    if pace not in SPEEDS:
        pace = "normal"
    return voice, pace


def get_story(args):
    if args.file:
        try:
            with open(args.file, encoding="utf-8-sig") as file:
                return file.read()
        except (OSError, UnicodeDecodeError) as err:
            sys.exit(f"Could not read {args.file}: {err}")
    if args.test:
        return TEST_STORY
    print("Type or paste your story. Press Enter on an empty line when you finish:")
    return " ".join(iter(input, ""))


def main():
    args = parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")                        # stops speech-sound symbols crashing a redirected Windows console

    print("Loading the voice model...")
    narrator = Narrator(*ensure_model())
    print("STORY NARRATOR  voices:", ", ".join(narrator.names))
    try:
        voice, pace = choose(args, narrator.names)
        story = get_story(args)
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nBye!")
    if not story.strip():
        sys.exit("There is no story to read.")

    print("Voice %s, speed %s (%.1f)" % (voice, pace, SPEEDS[pace]))
    start = time.time()
    audio = narrate(narrator, story, voice, SPEEDS[pace])
    name = "audiobook_%s.wav" % voice.lower()
    soundfile.write(os.path.join(HERE, name), audio, RATE)
    print("Made %.1f s of audio in %.1f s. Saved %s" % (len(audio) / RATE, time.time() - start, name))

    if not args.test:
        try:
            import sounddevice
            print("Playing it now...")
            sounddevice.play(audio, RATE)
            sounddevice.wait()
        except Exception as err:                                        # no speakers, no PortAudio, and so on
            print(f"Could not play the sound ({err}). The audiobook file is saved, so open it from the folder.")


if __name__ == "__main__":
    main()

