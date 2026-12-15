# 🎙️ Speech-to-Text with Speaker Identification

Upload an audio or video file → get a timeline of **timestamp · speaker · what they said**.

- **Transcription (default):** [Qwen3-ASR 1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) + [Qwen3-ForcedAligner 0.6B](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) — strong accuracy on **Cantonese, HK Cantonese–English code-switching (中英夾雜)**, Mandarin, English, and 50+ languages/dialects, with word/character-level timestamps.
- **Alternative engines:** `qwen3-asr-0.6b` (faster, lower RAM) and `faster-whisper` (`tiny` → `large-v3` / `turbo`) are also selectable in the UI.
- **Speaker diarization:** [SpeechBrain ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) voice embeddings + agglomerative clustering (no HuggingFace token needed).
- **Web UI:** drag-and-drop upload, progress bar, media player synced with the transcript (click a line to jump), rename speakers, Traditional (HK) / Simplified conversion, export **TXT / SRT / JSON**.
- Runs fully offline after the first model download.

## Quick start (on your local computer)

Make sure [Docker Desktop](https://www.docker.com/products/docker-desktop/) (macOS / Windows) or Docker Engine + Compose (Linux) is installed, and allocate at least **8 GB RAM** to Docker if you use `qwen3-asr-1.7b` (or use `qwen3-asr-0.6b` on 4–6 GB).

```bash
# CPU (Mac / Windows / Linux)
docker compose up -d --build

# Or with an NVIDIA GPU (much faster)
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

Open **http://localhost:8000**.

The first job downloads the selected model into the `models` volume (`qwen3-asr-1.7b` + forced aligner is ~4.7 GB total), so the first run takes longer. On CPU, the model is quantized to `int8` once on load and stays warm in memory for subsequent jobs.

## Options

In the UI:
| Option | Meaning |
|---|---|
| Model | `qwen3-asr-1.7b` (default, most accurate — best for HK Cantonese + English), `qwen3-asr-0.6b` (faster, less RAM), or `Whisper` models |
| Language | Auto-detect, **Cantonese / HK Mixed (廣東話 + Eng)**, English, Mandarin, etc. |
| Chinese script | `Traditional (HK 繁體)` (default), `Simplified (簡體)`, or `Original` (leaves English unchanged) |
| Speakers | Leave empty to auto-detect, or set the exact number of speakers for best results |

In `docker-compose.yml`:
| Env var | Default | Meaning |
|---|---|---|
| `DEFAULT_MODEL` | `qwen3-asr-1.7b` | Default model selected in the UI |
| `DEVICE` | `cpu` | `cpu` or `cuda` |
| `QWEN_DTYPE` | `auto` | `auto` uses `int8` on CPU (fast + lower RAM) and `bfloat16` on CUDA GPU; also accepts `float32` |
| `DIARIZATION_THRESHOLD` | `0.5` | Auto speaker detection sensitivity. Lower → more speakers, higher → fewer |
| `COMPUTE_TYPE` | `int8` | CTranslate2 compute type (Whisper models only) |

## API

```bash
# submit
curl -F file=@meeting.mp4 -F model=qwen3-asr-1.7b -F language=yue -F script=hk -F num_speakers=2 http://localhost:8000/api/jobs
# -> {"id":"abc123..."}

# poll status / get result
curl http://localhost:8000/api/jobs/abc123...
```

Result format:
```json
{
  "language": "Cantonese",
  "duration": 63.2,
  "model": "qwen3-asr-1.7b",
  "speakers": ["Speaker 1", "Speaker 2"],
  "segments": [
    {"start": 0.0, "end": 4.1, "speaker": "Speaker 1", "text": "我哋聽日要開個 meeting，個 deadline 好 tight。"},
    {"start": 4.5, "end": 7.9, "speaker": "Speaker 2", "text": "冇問題，我今晚 send 份 report 畀你。"}
  ]
}
```

## Notes
- Any format ffmpeg understands works (mp3, wav, m4a, mp4, mkv, mov, webm, …).
- `qwen3-asr-1.7b` needs roughly 6 GB of RAM on CPU (use `qwen3-asr-0.6b` if your machine has less RAM or you want faster CPU runs).
- Jobs run one at a time; uploads and results are kept in the `data` volume.
- `docker compose down -v` removes all stored jobs and cached models.
