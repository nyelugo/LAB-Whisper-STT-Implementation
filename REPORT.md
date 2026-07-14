# Whisper STT — Lab Report

**Author:** Nnanyelugo Ahukannah
**Model:** `whisper-1` · `response_format="verbose_json"` (segment timestamps)
**Test audio:** a ~19s synthetic "meeting" (macOS `say` voice) so the pipeline is reproducible with no downloads.

All results below come from real API runs; the raw evidence is in
`output/run_output.txt` (full pipeline) and `output/chunked_demo_output.txt` (multi-chunk).

## 1. Prompted vs. unprompted transcription

Both approaches transcribed the same clip. The full text is in
`output/prompt_comparison.txt`. Key observations:

| | Unguided (no prompt) | Guided (with prompt) |
|---|---|---|
| "Q3 roadmap sync" | **"Q3 Roadmap Sync"** ✅ | "Q3 Roadmaps Inc." ❌ |
| Hyphenation | "Sign ups" | "Sign-ups" |
| Punctuation | "Priya. Can you..." | "Priya, can you..." |
| Technical terms (KPIs, Whisper API, churn, 12%) | correct | correct |

**The honest finding:** the prompt did **not** uniformly improve accuracy. On this already-clean
audio the unguided run actually got "Roadmap Sync" right, while the prompt (which mentioned "Q3
roadmap") biased the decoder toward a *different* wrong phrase, "Roadmaps Inc." A separate chunked
run *with* the same prompt transcribed it correctly — so the effect is also **non-deterministic**.

**Takeaway:** a Whisper prompt is a soft spelling/style hint, not a correction rule. It reliably
influences *formatting* (hyphens, punctuation, casing) and helps most on **noisy audio or rare
jargon the model wouldn't otherwise know**. On clean audio with common words it can be a wash — or
occasionally nudge a word the wrong way.

## 2. Benefits of chunking for long audio

Whisper rejects any upload over **25 MB** — roughly 20–30 minutes of compressed speech — so a
2-hour meeting *cannot* be sent in one request. Chunking solves this and adds benefits:

- **Fits the size limit** — each piece stays well under 25 MB.
- **Resilience** — one failed chunk can be retried without re-sending the whole meeting.
- **Parallelism potential** — chunks are independent and could be processed concurrently.
- **Bounded memory** — never holds a multi-GB file in one buffer.

Demonstrated live: the 19s clip split into 3 pieces (9s + 9s + 0.9s), each transcribed separately,
then re-joined (`output/chunked_demo_output.txt`).

## 3. The chunking gotcha: timestamps

Each chunk's timestamps restart at `0.0` — chunk #2 has no idea it's the second chunk. Exporting
those directly would pile every chunk onto the start of the meeting. The fix is to add each chunk's
**start offset** to its segment times. Proof from the exported SRT:

```
2   00:00:05,400 --> 00:00:09,000   through the KPIs? ...
4   00:00:18,000 --> 00:00:20,000   Thanks all.
```

Segment 4 lands at **00:00:18** — chunk #3's offset — not at 0. Offsets are computed from *actual*
chunk lengths, so the final short chunk still aligns.

## 4. Challenges faced

- **Model choice for timestamps** — the newer `gpt-4o-transcribe` models are cheaper/sharper but
  don't return segment timestamps; had to use `whisper-1` + `verbose_json`.
- **ffmpeg dependency** — `pydub` silently fails without ffmpeg. Added an explicit up-front check
  with per-OS install instructions rather than letting it crash mid-run.
- **Reproducibility** — rather than depend on a downloaded sample, the script synthesises a clip so
  anyone can run it immediately.
- **Prompt expectations** — assumed prompts would only ever help; the data showed otherwise.

## 5. Recommendations for improving accuracy

1. **Use prompts for jargon, not everything** — list product names, acronyms and speaker names;
   don't paraphrase the expected content, which can bias decoding.
2. **Feed good audio** — mono, 16 kHz+, minimal noise; denoise before transcribing if needed.
3. **Set `language`** explicitly when known, to skip (occasionally wrong) auto-detection.
4. **Overlap chunks slightly** (e.g. 2–5s) so words split across a boundary aren't lost, then
   de-duplicate — a natural next improvement to this script.
5. **Keep a human in the loop** for high-stakes transcripts; Whisper is excellent but not perfect
   on names and numbers.
