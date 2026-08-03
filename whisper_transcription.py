"""
LAB | Whisper STT (Speech-to-Text) Implementation
Transcribe meeting audio with OpenAI's Whisper API: basic transcription,
prompted vs. unprompted comparison, chunking for long files, timestamp
extraction, and export to TXT / SRT / JSON.

Author: Nnanyelugo Ahukannah

This single file implements all 8 steps of the lab. It is written to be read
top-to-bottom: each section is one lab step, and the comments explain *why*
each choice is made, not just what the code does. If you are new to Whisper,
read the comments as a mini-tutorial.

Usage (run the whole lab end-to-end):
    python whisper_transcription.py                       # uses audio/ (auto-makes a sample if empty)
    python whisper_transcription.py --audio audio/my.mp3  # use your own recording
    python whisper_transcription.py --make-sample         # just generate a test clip, no API calls
    python whisper_transcription.py --chunk-minutes 5     # change chunk size for long files

Run a single step for learning/debugging:
    python whisper_transcription.py --only basic          # step 3 only
    python whisper_transcription.py --only compare        # steps 4-5 (prompted vs unprompted)
    python whisper_transcription.py --only chunked        # steps 6-7 (chunk + timestamps)

Everything it produces lands in output/. Nothing here ever prints or commits
your API key.
"""

# Lets the `str | None` style type hints work on Python 3.9+ too (they are
# treated as strings and only evaluated by tools, never at runtime).
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Third-party imports are wrapped so a missing package gives a friendly,
# actionable message instead of a raw traceback (idiot-proofing rule #1:
# never make the user decode a stack trace to learn they forgot `pip install`).
try:
    from dotenv import load_dotenv
    from openai import (
        APIConnectionError,
        APIStatusError,
        AuthenticationError,
        OpenAI,
        RateLimitError,
    )
    from pydub import AudioSegment
except ModuleNotFoundError as exc:
    print(f"ERROR: missing package '{exc.name}'.")
    print("Fix it with:  pip install -r requirements.txt")
    sys.exit(1)


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

ROOT = Path(__file__).parent
AUDIO_DIR = ROOT / "audio"
OUTPUT_DIR = ROOT / "output"

# WHY whisper-1 and not the newer gpt-4o-transcribe models?
# Only `whisper-1` returns *segment-level timestamps* through the
# `verbose_json` response format. The lab is all about timestamps, so this is
# the correct model. gpt-4o-transcribe / gpt-4o-mini-transcribe are cheaper and
# more accurate on words, but (as of this writing) they cannot give you the
# start/end times this lab requires.
MODEL = "whisper-1"

# Whisper's hard API limit is 25 MB per request. Anything bigger MUST be
# chunked. We chunk by *time* (minutes) because that is easy to reason about
# and keeps each chunk comfortably under the size limit for normal speech.
MAX_UPLOAD_MB = 25
DEFAULT_CHUNK_MINUTES = 10

MAX_RETRIES = 3  # per-request retry budget for transient (rate-limit / network) errors

# A "guiding prompt". Whisper uses the prompt as a spelling/context hint: it
# nudges the model toward these exact spellings for names, acronyms and jargon.
# Swap this for terms that appear in YOUR audio.
DEFAULT_PROMPT = (
    "This is a business meeting. Attendees discuss the Q3 roadmap, KPIs, "
    "the Whisper API, OpenAI, Ironhack, and stakeholder alignment. "
    "Speakers include Nnaa and Priya."
)


# --------------------------------------------------------------------------
# Step 1: Environment & client setup
# --------------------------------------------------------------------------

def get_client() -> OpenAI:
    """Build an OpenAI client from OPENAI_API_KEY in the shared key store.

    We fail early and loudly if the key is missing, because every later step
    needs it — better to stop here with a clear message than 3 API calls in.
    """
    # Shared Ironhack key store first — one file for every lab, kept outside any
    # repo so it cannot be committed. A per-lab .env is an optional override and
    # is not expected to exist; override=True on it so that if one DOES exist it
    # wins over a stale OPENAI_API_KEY already exported in the shell.
    load_dotenv(Path.home() / ".config/ironhack/.env.local")
    load_dotenv(ROOT / ".env", override=True)
    key = os.getenv("OPENAI_API_KEY")
    if not key or key.startswith("sk-your-key"):
        print("ERROR: no usable OPENAI_API_KEY found.")
        print("Fix it:  add OPENAI_API_KEY to ~/.config/ironhack/.env.local")
        sys.exit(1)
    return OpenAI(api_key=key)


def require_ffmpeg() -> None:
    """pydub can't open/split audio without ffmpeg. Check once, up front."""
    if shutil.which("ffmpeg") is None:
        print("ERROR: ffmpeg is not installed (pydub needs it to read/split audio).")
        print("  macOS:    brew install ffmpeg")
        print("  Windows:  choco install ffmpeg   (or download from ffmpeg.org)")
        print("  Linux:    sudo apt-get install ffmpeg")
        sys.exit(1)


# --------------------------------------------------------------------------
# Step 2: Get some audio (bring your own, or generate a test clip)
# --------------------------------------------------------------------------

# A tiny fake "meeting" so the whole pipeline is runnable with zero downloads.
# On macOS we synthesise it with the built-in `say` command; elsewhere we tell
# you how to drop in your own file. This keeps the lab self-contained.
_SAMPLE_SCRIPT = (
    "Good morning everyone, thanks for joining the Q3 roadmap sync. "
    "Priya, can you walk us through the KPIs? "
    "Sure. Sign-ups are up twelve percent and churn is down. "
    "Great. Our next milestone is the Whisper API integration for meeting transcription. "
    "Let's align with stakeholders before Friday. Thanks all."
)


def make_sample_audio(dest: Path) -> Path:
    """Generate a ~20s spoken meeting clip for testing (macOS `say` + ffmpeg).

    This is only a convenience for testing the pipeline. For the real lab you
    would use the provided 'Meeting Sample' or your own recording.
    """
    require_ffmpeg()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform != "darwin" or shutil.which("say") is None:
        print("Automatic sample generation only works on macOS (uses `say`).")
        print(f"Please drop an .mp3/.wav/.m4a file into {AUDIO_DIR}/ and re-run.")
        sys.exit(1)

    aiff = dest.with_suffix(".aiff")
    print("Generating a test meeting clip with the macOS `say` voice...")
    subprocess.run(["say", "-o", str(aiff), _SAMPLE_SCRIPT], check=True)
    # Convert AIFF -> MP3 so it looks like a real recording and is small.
    AudioSegment.from_file(aiff).export(dest, format="mp3")
    aiff.unlink(missing_ok=True)
    print(f"  wrote {dest}  ({dest.stat().st_size/1024:.0f} KB)")
    return dest


def resolve_audio(explicit: str | None) -> Path:
    """Return an audio file to work with, generating a sample if none exists."""
    if explicit:
        p = Path(explicit)
        if not p.exists():
            print(f"ERROR: audio file not found: {p}")
            sys.exit(1)
        return p

    # No file given: use the first audio file in audio/, or make a sample.
    AUDIO_DIR.mkdir(exist_ok=True)
    existing = sorted(
        f for f in AUDIO_DIR.iterdir()
        if f.suffix.lower() in {".mp3", ".wav", ".m4a", ".mp4", ".mpeg", ".webm", ".flac"}
    )
    if existing:
        print(f"Using audio: {existing[0].name}")
        return existing[0]

    print("No audio found in audio/ — generating a sample so you can see it work.")
    return make_sample_audio(AUDIO_DIR / "sample_meeting.mp3")


def audio_info(path: Path) -> AudioSegment:
    """Load audio and print its basic properties (Step 2 checkpoint)."""
    require_ffmpeg()
    seg = AudioSegment.from_file(path)
    size_mb = path.stat().st_size / 1_000_000
    print(f"  duration : {len(seg)/1000:.1f} s")
    print(f"  channels : {seg.channels}   frame rate: {seg.frame_rate} Hz")
    print(f"  size     : {size_mb:.2f} MB   (Whisper limit is {MAX_UPLOAD_MB} MB)")
    return seg


# --------------------------------------------------------------------------
# Core transcription call (shared by every step, with retry logic)
# --------------------------------------------------------------------------

def transcribe_file(client: OpenAI, path: Path, prompt: str | None = None):
    """Transcribe one audio file and return the verbose_json response object.

    `verbose_json` is the key choice: unlike plain text, it includes a
    `segments` list where each segment has `start`, `end` and `text`. That is
    where timestamps come from. `prompt` is optional context (Step 4).

    Transient failures (rate limits, dropped connections, 5xx) are retried with
    exponential backoff; a bad key or bad request fails fast — retrying those
    would just waste time and money.
    """
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with path.open("rb") as fh:
                return client.audio.transcriptions.create(
                    model=MODEL,
                    file=fh,
                    response_format="verbose_json",
                    timestamp_granularities=["segment"],
                    prompt=prompt or "",  # "" == unguided
                )
        except AuthenticationError:
            print("ERROR: the API rejected your key. Check OPENAI_API_KEY in .env.")
            sys.exit(1)
        except (RateLimitError, APIConnectionError, APIStatusError) as err:
            if attempt == MAX_RETRIES:
                raise
            wait = 2 ** attempt
            print(f"  transient error ({type(err).__name__}); retrying in {wait}s...")
            time.sleep(wait)


# --------------------------------------------------------------------------
# Step 3: Basic transcription (no chunking)
# --------------------------------------------------------------------------

def step_basic(client: OpenAI, audio: Path) -> dict:
    print("\n[Step 3] Basic transcription")
    result = transcribe_file(client, audio)
    print(f"  detected language: {result.language}")
    print(f"  text: {result.text[:200]}{'...' if len(result.text) > 200 else ''}")
    save_json(result, OUTPUT_DIR / "basic_transcription.json")
    return result.model_dump()


# --------------------------------------------------------------------------
# Steps 4 & 5: Prompted (guided) vs unprompted (unguided) comparison
# --------------------------------------------------------------------------

def step_compare(client: OpenAI, audio: Path, prompt: str) -> dict:
    """Transcribe the same clip twice — with and without a guiding prompt.

    A prompt won't change much on clean speech, but it steers spelling of
    names/acronyms/jargon (e.g. "KPIs", "Whisper API"). We save both so the
    difference is visible and reviewable.
    """
    print("\n[Steps 4-5] Prompted vs. unprompted")

    print("  transcribing WITHOUT prompt (unguided)...")
    unguided = transcribe_file(client, audio, prompt=None)

    print("  transcribing WITH prompt (guided)...")
    guided = transcribe_file(client, audio, prompt=prompt)

    comparison = {
        "prompt_used": prompt,
        "unguided_text": unguided.text,
        "guided_text": guided.text,
        "identical": unguided.text.strip() == guided.text.strip(),
    }
    write_text(
        OUTPUT_DIR / "prompt_comparison.txt",
        "PROMPTED vs UNPROMPTED TRANSCRIPTION\n"
        "===================================\n\n"
        f"Guiding prompt:\n{prompt}\n\n"
        f"--- UNGUIDED (no prompt) ---\n{unguided.text}\n\n"
        f"--- GUIDED (with prompt) ---\n{guided.text}\n\n"
        f"Identical output? {comparison['identical']}\n",
    )
    with (OUTPUT_DIR / "prompt_comparison.json").open("w") as fh:
        json.dump(comparison, fh, indent=2)
    print(f"  identical output? {comparison['identical']}")
    return comparison


# --------------------------------------------------------------------------
# Step 6: Chunk long audio into pieces under the size limit
# --------------------------------------------------------------------------

def chunk_audio(audio: Path, chunk_minutes: float) -> list[tuple[Path, float]]:
    """Split audio into time-based chunks.

    Returns a list of (chunk_path, offset_seconds). The OFFSET is the crucial
    bit for Step 7: chunk #2's internal timestamps all start at 0, so to get
    the real meeting time we add the offset (how far into the meeting the chunk
    began). We compute offsets from *actual* chunk lengths so the last (short)
    chunk lines up perfectly.

    `chunk_minutes` is a float, so you can use fractions (e.g. 0.5 = 30s) to
    demonstrate chunking on a short clip, or 15 for a real 2-hour meeting.
    """
    print(f"\n[Step 6] Chunking into {chunk_minutes}-minute pieces")
    seg = AudioSegment.from_file(audio)
    chunk_ms = int(chunk_minutes * 60 * 1000)

    chunk_dir = OUTPUT_DIR / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    # Clear stale chunks from a previous run so counts don't get confusing.
    for old in chunk_dir.glob("chunk_*.mp3"):
        old.unlink()

    chunks: list[tuple[Path, float]] = []
    offset_ms = 0
    index = 0
    while offset_ms < len(seg):
        piece = seg[offset_ms:offset_ms + chunk_ms]
        out = chunk_dir / f"chunk_{index:03d}.mp3"
        piece.export(out, format="mp3")
        chunks.append((out, offset_ms / 1000.0))
        print(f"  chunk {index:03d}: {len(piece)/1000:.1f}s  (offset {offset_ms/1000:.1f}s)")
        offset_ms += chunk_ms
        index += 1

    print(f"  created {len(chunks)} chunk(s)")
    return chunks


# --------------------------------------------------------------------------
# Step 7: Transcribe each chunk and stitch timestamps back together
# --------------------------------------------------------------------------

def transcribe_chunks(client: OpenAI, chunks, prompt: str | None) -> list[dict]:
    """Transcribe every chunk and return one flat, time-correct segment list.

    Each Whisper segment is {start, end, text} relative to its chunk. We add
    the chunk's offset to both start and end so every timestamp is relative to
    the WHOLE meeting, then concatenate. This is the heart of Step 7.
    """
    print("\n[Step 7] Transcribing chunks with corrected timestamps")
    all_segments: list[dict] = []
    for i, (chunk_path, offset_s) in enumerate(chunks):
        print(f"  transcribing chunk {i:03d} (offset {offset_s:.1f}s)...")
        result = transcribe_file(client, chunk_path, prompt=prompt)
        for seg in result.segments or []:
            all_segments.append({
                "start": round(seg.start + offset_s, 3),
                "end": round(seg.end + offset_s, 3),
                "text": seg.text.strip(),
            })
        # Be a good API citizen on long files: small gap between calls.
        if i < len(chunks) - 1:
            time.sleep(0.5)

    print(f"  combined {len(all_segments)} segment(s) across {len(chunks)} chunk(s)")
    return all_segments


# --------------------------------------------------------------------------
# Step 8: Export in three human/machine-friendly formats
# --------------------------------------------------------------------------

def _fmt_timestamp(seconds: float, srt: bool = False) -> str:
    """Format seconds as HH:MM:SS (plain) or HH:MM:SS,mmm (SRT needs commas)."""
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    if srt:
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    return f"{h:02d}:{m:02d}:{s:02d}"


def export_all(segments: list[dict], base: str = "meeting_transcript") -> None:
    """Write TXT (readable), SRT (subtitles) and JSON (machine) versions."""
    print("\n[Step 8] Exporting transcripts")

    # 1) Human-readable text with [HH:MM:SS] prefixes.
    txt_lines = [f"[{_fmt_timestamp(s['start'])}] {s['text']}" for s in segments]
    write_text(OUTPUT_DIR / f"{base}.txt", "\n".join(txt_lines) + "\n")

    # 2) SRT subtitle format: index, "start --> end", text, blank line.
    srt_blocks = []
    for i, s in enumerate(segments, start=1):
        srt_blocks.append(
            f"{i}\n"
            f"{_fmt_timestamp(s['start'], srt=True)} --> {_fmt_timestamp(s['end'], srt=True)}\n"
            f"{s['text']}\n"
        )
    write_text(OUTPUT_DIR / f"{base}.srt", "\n".join(srt_blocks))

    # 3) JSON: the raw segments, for programmatic use / re-processing.
    with (OUTPUT_DIR / f"{base}.json").open("w") as fh:
        json.dump({"segments": segments}, fh, indent=2)

    for ext in ("txt", "srt", "json"):
        print(f"  wrote output/{base}.{ext}")


# --------------------------------------------------------------------------
# Small shared helpers
# --------------------------------------------------------------------------

def save_json(obj, path: Path) -> None:
    """Persist an OpenAI response object (or plain dict) as pretty JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = obj.model_dump() if hasattr(obj, "model_dump") else obj
    with path.open("w") as fh:
        json.dump(data, fh, indent=2, default=str)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Whisper STT lab — transcribe, compare, chunk, timestamp, export."
    )
    parser.add_argument("--audio", help="Path to an audio file (default: first file in audio/).")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Guiding prompt for Step 4.")
    parser.add_argument("--chunk-minutes", type=float, default=DEFAULT_CHUNK_MINUTES,
                        help="Chunk length in minutes, fractions allowed e.g. 0.5 (Step 6).")
    parser.add_argument("--make-sample", action="store_true",
                        help="Only generate a test audio clip (no API calls).")
    parser.add_argument("--only", choices=["basic", "compare", "chunked"],
                        help="Run a single step group instead of the whole lab.")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(exist_ok=True)

    # --make-sample is offline: no key needed, just build a clip and stop.
    if args.make_sample:
        make_sample_audio(AUDIO_DIR / "sample_meeting.mp3")
        return

    client = get_client()
    audio = resolve_audio(args.audio)

    print("\n[Step 2] Audio properties")
    audio_info(audio)

    if args.only == "basic":
        step_basic(client, audio)
    elif args.only == "compare":
        step_compare(client, audio, args.prompt)
    elif args.only == "chunked":
        chunks = chunk_audio(audio, args.chunk_minutes)
        segments = transcribe_chunks(client, chunks, args.prompt)
        export_all(segments)
    else:
        # Full lab, in order.
        step_basic(client, audio)
        step_compare(client, audio, args.prompt)
        chunks = chunk_audio(audio, args.chunk_minutes)
        segments = transcribe_chunks(client, chunks, args.prompt)
        export_all(segments)

    print("\nDone. See the output/ folder for all results.")


if __name__ == "__main__":
    main()
