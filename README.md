# LAB | Whisper STT Implementation

Transcribe meeting audio with OpenAI's **Whisper** API. One script takes a recording and produces:
a basic transcription, a prompted-vs-unprompted comparison, chunking for long files, timestamps
stitched back together across chunks, and exports to **TXT / SRT / JSON**.

**Author:** Nnanyelugo Ahukannah

## Setup (3 steps)

```bash
# 1. Install Python packages
pip install -r requirements.txt        # openai, pydub, python-dotenv

# 2. Install ffmpeg (pydub needs it to read/split audio)
brew install ffmpeg                    # macOS
# Windows: choco install ffmpeg    |    Linux: sudo apt-get install ffmpeg

# 3. Add your OpenAI key
cp .env.example .env                   # then paste your real key into .env
```

`.env` is git-ignored and must **never** be committed. `pip install` needs step 2 done first or
audio calls will fail with an "ffmpeg not found" error.

## Running it

```bash
python whisper_transcription.py                       # full lab; auto-makes a test clip if audio/ is empty
python whisper_transcription.py --audio audio/my.mp3  # use your own recording
python whisper_transcription.py --make-sample         # just build a test clip, no API calls (free)
python whisper_transcription.py --chunk-minutes 5     # smaller chunks for very long files
python whisper_transcription.py --only compare        # run one step group only (basic|compare|chunked)
```

Or double-click `run_whisper_transcription.command` (macOS) / `run_whisper_transcription.bat` (Windows).

> **Cost note:** every run that isn't `--make-sample` calls the paid Whisper API
> (~$0.006 per audio-minute). The tiny sample clip costs a fraction of a cent.

## What's here

| File | |
|---|---|
| `whisper_transcription.py` | **Main deliverable.** All 8 lab steps, self-contained, heavily commented. |
| `stt.ipynb` | Executed notebook walking through all 8 steps interactively. |
| `requirements.txt` | Python dependencies. |
| `.env.example` | Template for your API key. Copy to `.env`. |
| `run_whisper_transcription.command` / `.bat` | Double-click launchers (macOS / Windows). |
| `audio/` | Put your recordings here (git-ignored; a sample is generated if empty). |
| `output/` | All generated results land here (see below). |
| `REPORT.md` | The 1-page lab report: prompted vs unprompted, chunking, challenges, improvements. |

### What lands in `output/`

| File | Format | Purpose |
|---|---|---|
| `basic_transcription.json` | JSON | Raw Whisper response for the whole file (Step 3). |
| `prompt_comparison.txt` / `.json` | text / JSON | Guided vs unguided, side by side (Steps 4-5). |
| `meeting_transcript.txt` | text | Human-readable, `[HH:MM:SS] line` per segment (Step 8). |
| `meeting_transcript.srt` | SubRip | Subtitles for video players (Step 8). |
| `meeting_transcript.json` | JSON | Time-corrected segments for programmatic use (Step 8). |
| `screenshot_full_run.png` | PNG | Screenshot of a full successful pipeline run. |
| `screenshot_prompt_comparison.png` | PNG | Screenshot of the prompted vs. unprompted comparison. |
| `screenshot_chunked_timestamps.png` | PNG | Screenshot of chunked transcription + offset timestamps (SRT). |
| `chunks/` | mp3 | Intermediate audio chunks (git-ignored; regenerated each run). |

## How it works (the 8 steps)

1. **Environment** — load the key from `.env`, verify `ffmpeg` is present. Fails early with a fix-it message if not.
2. **Audio** — use your file, or synthesise a ~20s test "meeting" with the macOS `say` voice so the pipeline runs with zero downloads.
3. **Basic transcription** — one call with `response_format="verbose_json"`, which returns per-segment `start`/`end`/`text` (that's where timestamps come from).
4. **Guided** — the same call plus a `prompt` that lists names/acronyms/jargon, nudging Whisper's spelling.
5. **Unguided** — the same call with no prompt; we save both so the difference is reviewable.
6. **Chunking** — long files exceed Whisper's 25 MB limit, so we split by time (default 10-min pieces) and record each chunk's **offset**.
7. **Timestamp stitching** — each chunk's timestamps start at 0, so we add its offset to every segment, then concatenate into one meeting-wide transcript.
8. **Export** — write TXT (readable), SRT (subtitles) and JSON (machine).

### The one thing people get wrong: timestamps after chunking

Chunk #2 doesn't know it's the second chunk — its segments start at `0.0` again. If you export
those directly, every chunk overlaps at the start of the meeting. The fix (Step 7) is to add each
chunk's **start offset** to its segment times. This script computes offsets from *actual* chunk
lengths, so the final short chunk still lines up.

### Why `whisper-1` and not `gpt-4o-transcribe`?

Only `whisper-1` returns segment-level timestamps via `verbose_json`. The newer models are cheaper
and more accurate but (currently) don't emit the start/end times this lab is built around.
