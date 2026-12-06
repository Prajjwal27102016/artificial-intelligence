import argparse
import os
import sys
import time
import urllib.request
import zipfile

try:
    import numpy as np
    from faster_whisper import WhisperModel, decode_audio
except ImportError as err:
    sys.exit(f"Missing library: {err.name}\nInstall everything with:  pip install -r requirements.txt")

# ---------------------------------------------------------------- settings
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")
MODEL = os.path.join(MODEL_DIR, "whisper-base-int8")   # OpenAI Whisper base (MIT licence), int8, about 80 MB on disk
MODEL_ZIP = "https://codingal.s3.ap-south-1.amazonaws.com/media/blackops/lesson-plan-assets/M6_model_whisper-base-int8-c7f5.zip"
FALLBACK_MODEL = "base"                                 # used if the Codingal link is dead (downloads from Hugging Face)
RATE = 16000                                            # Whisper listens at 16,000 numbers a second
USE_VAD = True                                          # Silero VAD cuts out non-speech before Whisper runs
CAPTIONS = os.path.join(HERE, "captions.txt")


def parse_args():
    parser = argparse.ArgumentParser(description="Live captions with faster-whisper (works offline after the first run).")
    parser.add_argument("--file", nargs="+", metavar="AUDIO", help="caption these audio files instead of using the microphone")
    parser.add_argument("--test", action="store_true", help="no timings in the output, so every run prints exactly the same")
    parser.add_argument("--language", default="en", help="language code, default: en")
    return parser.parse_args()


# ---------------------------------------------------------------- model
def model_ready():
    return os.path.isfile(os.path.join(MODEL, "model.bin"))   # checks the real model file, not just the folder


def show_progress(blocks, block_size, total):
    if total > 0:
        print("\r  %3d%%" % min(100, blocks * block_size * 100 // total), end="", flush=True)


def ensure_model():
    """Return the model to load. Downloads it once, then everything works offline."""
    if model_ready():
        return MODEL
    print("First run: downloading the Whisper model (64 MB). This happens only once...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    zip_path = os.path.join(HERE, "model.zip")
    try:
        urllib.request.urlretrieve(MODEL_ZIP, zip_path, show_progress)
        print()
        with zipfile.ZipFile(zip_path) as pack:
            pack.extractall(MODEL_DIR)
    except (OSError, zipfile.BadZipFile) as err:        # URLError is a kind of OSError
        print(f"\nCould not get the Codingal model ({err}).")
        print(f"Trying the public '{FALLBACK_MODEL}' model from Hugging Face instead...")
        return FALLBACK_MODEL
    finally:
        if os.path.exists(zip_path):
            os.remove(zip_path)
    if not model_ready():
        print("The zip did not contain model.bin where expected. Using the public model instead.")
        return FALLBACK_MODEL
    return MODEL


# ---------------------------------------------------------------- audio sources
def from_files(paths):
    for path in paths:
        if not os.path.isfile(path):
            print(f"\nSkipping, file not found: {path}")
            continue
        print("\nFile:", os.path.basename(path))
        try:
            audio = decode_audio(path, sampling_rate=RATE)
        except Exception as err:
            print(f"Skipping, could not read this audio file ({err})")
            continue
        yield audio


def from_microphone():
    try:
        import sounddevice
    except (ImportError, OSError) as err:
        sys.exit(f"Microphone library problem: {err}\nTry:  pip install sounddevice")

    while input("\nPress Enter and start talking (or type q and Enter to stop): ").strip().lower() != "q":
        chunks = []

        def on_audio(data, frames, time_info, status):
            chunks.append(data[:, 0].copy())

        try:
            with sounddevice.InputStream(samplerate=RATE, channels=1, dtype="float32", callback=on_audio):
                input("Listening... press Enter when you finish.")
        except sounddevice.PortAudioError as err:
            print(f"Could not use the microphone: {err}")
            print("Windows: Settings > Privacy & security > Microphone > allow desktop apps.")
            continue
        yield np.concatenate(chunks) if chunks else np.zeros(RATE, np.float32)


# ---------------------------------------------------------------- the AI part
def caption(whisper, audio, language):
    """Sound in, caption lines out."""
    segments, info = whisper.transcribe(audio, language=language, beam_size=1, vad_filter=USE_VAD)
    segments = list(segments)                           # segments is a generator: Whisper does its work here
    lines = ["[%5.1f s - %5.1f s] %s" % (s.start, s.end, s.text.strip()) for s in segments]
    note = "Whisper heard %.1f s of the %.1f s recording" % (info.duration_after_vad, info.duration)
    return segments, lines, note


def show(segments, lines, note, seconds, test):
    """Print the captions and append them to captions.txt."""
    print("=" * 72)
    print("\n".join(lines) or "(no words heard: nothing to caption)")
    print("-" * 72)
    print("%d segment(s) | %s" % (len(segments), note) + ("" if test else " | written in %.1f s" % seconds))
    print("=" * 72)
    with open(CAPTIONS, "a", encoding="utf-8") as file:
        file.write(time.strftime("%H:%M:%S  ") + note + "\n" + "".join(line + "\n" for line in lines) + "\n")


# ---------------------------------------------------------------- main
def main():
    args = parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")        # stops odd characters crashing the Windows console

    print("Loading the model...")
    whisper = WhisperModel(ensure_model(), device="cpu", compute_type="int8",
                           cpu_threads=max(1, (os.cpu_count() or 2) // 2), download_root=MODEL_DIR)

    print("LIVE CAPTIONS: you talk, the computer writes. Every caption is also saved in captions.txt")
    source = from_files(args.file) if args.file else from_microphone()
    try:
        for audio in source:
            start = time.time()
            segments, lines, note = caption(whisper, audio, args.language)
            show(segments, lines, note, time.time() - start, args.test)
    except (KeyboardInterrupt, EOFError):
        print()
    print("Bye! Your captions are in captions.txt")


if __name__ == "__main__":
    main()


