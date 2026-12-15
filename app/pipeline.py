"""Speech-to-text + speaker diarization pipeline.

1. ffmpeg -> 16 kHz mono audio
2. ASR -> words with timestamps
     * Qwen3-ASR (default, best for Cantonese / Chinese / mixed Cantonese-English)
       + Qwen3-ForcedAligner for word/character timestamps
     * faster-whisper (fallback / other languages)
3. SpeechBrain ECAPA speaker embeddings on sliding windows over speech
4. Agglomerative clustering -> speaker labels
5. Words are assigned to speakers and merged into timeline utterances
"""
import gc
import os
import subprocess
import threading

import numpy as np
import soundfile as sf

SR = 16000
MODELS_DIR = os.getenv("MODELS_DIR", "/models")
DEVICE = os.getenv("DEVICE", "cpu")
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "int8")              # faster-whisper
QWEN_DTYPE = os.getenv("QWEN_DTYPE", "auto")                  # auto | int8 | float32 | bfloat16
QWEN_CHUNK_SEC = float(os.getenv("QWEN_CHUNK_SEC", "60"))
DIARIZATION_THRESHOLD = float(os.getenv("DIARIZATION_THRESHOLD", "0.5"))

QWEN_MODELS = {
    "qwen3-asr-1.7b": "Qwen/Qwen3-ASR-1.7B",
    "qwen3-asr-0.6b": "Qwen/Qwen3-ASR-0.6B",
}
QWEN_ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B"
WHISPER_MODELS = ["tiny", "base", "small", "medium", "large-v3", "turbo"]
MODEL_LABELS = {
    "qwen3-asr-1.7b": "Qwen3-ASR 1.7B — most accurate, Cantonese/中英夾雜",
    "qwen3-asr-0.6b": "Qwen3-ASR 0.6B — faster",
    **{m: f"Whisper {m}" for m in WHISPER_MODELS},
}
ALL_MODELS = list(QWEN_MODELS) + WHISPER_MODELS

# UI language codes -> Qwen language names
QWEN_LANG = {"yue": "Cantonese", "zh": "Chinese", "en": "English", "ja": "Japanese",
             "ko": "Korean", "es": "Spanish", "fr": "French", "de": "German"}

_engine = {"name": None, "model": None}   # only one ASR model in memory at a time
_encoder = None
_model_lock = threading.Lock()


def fmt_time(t: float) -> str:
    t = int(t)
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def _quantize_cpu_int8(module):
    """Quantize Linear layers in-place (bfloat16 -> int8) so CPU inference is
    fast (avoiding slow emulated bf16 on AVX2 CPUs) while keeping RAM low."""
    import torch
    from torch.ao.nn.quantized.dynamic import Linear as QLinear

    qcfg = torch.ao.quantization.default_dynamic_qconfig

    def _convert(mod):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, torch.nn.Linear):
                child.float()
                child.qconfig = qcfg
                setattr(mod, child_name, QLinear.from_float(child))
                del child
            else:
                _convert(child)
        for p in mod.parameters(recurse=False):
            if p.dtype == torch.bfloat16:
                p.data = p.data.float()
        for b in mod.buffers(recurse=False):
            if b.dtype == torch.bfloat16:
                b.data = b.data.float()

    _convert(module)
    gc.collect()


# --------------------------------------------------------------------------- #
# Model loading (cached, downloaded to the /models volume on first use)
# --------------------------------------------------------------------------- #
def _load_engine(name: str):
    with _model_lock:
        if _engine["name"] == name:
            return _engine["model"]
        # free the previous model first (Qwen 1.7B needs several GB of RAM)
        _engine.update(name=None, model=None)
        gc.collect()

        if name in QWEN_MODELS:
            import torch
            from qwen_asr import Qwen3ASRModel

            use_cuda = DEVICE == "cuda" and torch.cuda.is_available()
            dev = "cuda:0" if use_cuda else "cpu"
            mode = ("bfloat16" if use_cuda else "int8") if QWEN_DTYPE == "auto" else QWEN_DTYPE
            load_dtype = torch.bfloat16 if mode in ("bfloat16", "int8") else getattr(torch, mode)
            model = Qwen3ASRModel.from_pretrained(
                QWEN_MODELS[name], dtype=load_dtype, device_map=dev, low_cpu_mem_usage=True,
                max_inference_batch_size=1, max_new_tokens=2048,
                forced_aligner=QWEN_ALIGNER,
                forced_aligner_kwargs=dict(dtype=load_dtype, device_map=dev, low_cpu_mem_usage=True),
            )
            if mode == "int8" and not use_cuda:
                try:
                    _quantize_cpu_int8(model.model)
                    _quantize_cpu_int8(model.forced_aligner.model)
                except Exception:
                    model.model.float()
                    model.forced_aligner.model.float()
        else:
            from faster_whisper import WhisperModel

            model = WhisperModel(
                name, device=DEVICE, compute_type=COMPUTE_TYPE,
                download_root=os.path.join(MODELS_DIR, "whisper"),
            )
        _engine.update(name=name, model=model)
        return model


def get_encoder():
    global _encoder
    from speechbrain.inference.speaker import EncoderClassifier

    with _model_lock:
        if _encoder is None:
            _encoder = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir=os.path.join(MODELS_DIR, "spkrec-ecapa-voxceleb"),
                run_opts={"device": "cuda" if DEVICE == "cuda" else "cpu"},
            )
        return _encoder


# --------------------------------------------------------------------------- #
# Steps
# --------------------------------------------------------------------------- #
def extract_audio(src: str, dst: str) -> np.ndarray:
    cmd = ["ffmpeg", "-y", "-i", src, "-vn", "-ac", "1", "-ar", str(SR), "-f", "wav", dst]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("Could not decode media file (ffmpeg): " + r.stderr[-400:])
    audio, _ = sf.read(dst, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio


def transcribe_whisper(audio, model_name, language, cb):
    model = _load_engine(model_name)
    if language == "yue" and model_name not in ("large-v3", "turbo"):
        language = "zh"  # only large-v3 / turbo have a Cantonese token
    segments, info = model.transcribe(
        audio, language=language or None, word_timestamps=True, vad_filter=True, beam_size=5
    )
    duration = info.duration or len(audio) / SR
    words = []
    for seg in segments:
        if seg.words:
            for w in seg.words:
                words.append({"start": w.start, "end": w.end, "text": w.word})
        elif seg.text.strip():
            words.append({"start": seg.start, "end": seg.end, "text": seg.text})
        cb(0.10 + 0.60 * min(seg.end / duration, 1.0),
           f"Transcribing… {fmt_time(seg.end)} / {fmt_time(duration)}")
    return words, info.language


def _align_items_to_text(text, items, offset):
    """The forced aligner returns tokens stripped of punctuation/spaces.
    Map them back onto the original text so each word keeps its trailing
    punctuation and spacing."""
    starts, pos = [], 0
    for it in items:
        idx = text.find(it.text, pos)
        starts.append(idx if idx >= 0 else None)
        if idx >= 0:
            pos = idx + len(it.text)
    first_found = next((i for i, s in enumerate(starts) if s is not None), None)

    words = []
    for k, it in enumerate(items):
        s = starts[k]
        if s is None:
            piece = it.text + " "
        else:
            nxt = next((starts[j] for j in range(k + 1, len(items)) if starts[j] is not None), len(text))
            piece = text[0 if k == first_found else s:nxt]
        words.append({"start": float(it.start_time) + offset,
                      "end": float(it.end_time) + offset, "text": piece})
    return words


def transcribe_qwen(audio, model_name, language, cb):
    from qwen_asr.inference.utils import split_audio_into_chunks

    model = _load_engine(model_name)
    duration = len(audio) / SR
    lang = QWEN_LANG.get(language) if language else None
    parts = split_audio_into_chunks(wav=audio, sr=SR, max_chunk_sec=QWEN_CHUNK_SEC)

    words, langs = [], []
    for i, (wav, offset) in enumerate(parts):
        cb(0.10 + 0.60 * i / len(parts),
           f"Transcribing… {fmt_time(offset)} / {fmt_time(duration)}")
        if np.abs(wav).max() < 1e-4:  # pure silence
            continue
        r = model.transcribe(audio=(wav, SR), language=lang, return_time_stamps=True)[0]
        if r.language:
            langs.extend(x for x in r.language.split(",") if x and x not in langs)
        if r.text.strip() and r.time_stamps is not None and r.time_stamps.items:
            words.extend(_align_items_to_text(r.text, r.time_stamps.items, offset))
    return words, ",".join(langs) or (lang or "unknown")


def speech_regions(words, max_gap=0.5):
    regions = []
    for w in words:
        if regions and w["start"] - regions[-1][1] <= max_gap:
            regions[-1][1] = max(regions[-1][1], w["end"])
        else:
            regions.append([w["start"], w["end"]])
    return regions


def make_windows(speech, win=1.5, hop=0.75, min_len=0.4):
    windows = []
    for s, e in speech:
        if e - s < min_len:
            continue
        if e - s <= win:
            windows.append((s, e))
            continue
        t = s
        while t + win < e:
            windows.append((t, t + win))
            t += hop
        windows.append((max(s, e - win), e))
    return windows


def embed_windows(audio, windows, cb, batch_size=32):
    import torch

    enc = get_encoder()
    out = []
    for i in range(0, len(windows), batch_size):
        chunk = windows[i:i + batch_size]
        clips = [audio[int(s * SR):int(e * SR)] for s, e in chunk]
        maxlen = max(len(c) for c in clips)
        batch = np.zeros((len(clips), maxlen), dtype=np.float32)
        lens = np.zeros(len(clips), dtype=np.float32)
        for j, c in enumerate(clips):
            batch[j, :len(c)] = c
            lens[j] = len(c) / maxlen
        with torch.no_grad():
            e = enc.encode_batch(torch.from_numpy(batch), torch.from_numpy(lens))
        out.append(e.squeeze(1).float().cpu().numpy())
        cb(0.75 + 0.20 * min((i + batch_size) / len(windows), 1.0), "Identifying speakers…")
    X = np.concatenate(out)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)


def cluster(X, num_speakers=None):
    from sklearn.cluster import AgglomerativeClustering

    n = len(X)
    if n < 2 or num_speakers == 1:
        return np.zeros(n, dtype=int)
    if num_speakers:
        return AgglomerativeClustering(
            n_clusters=min(num_speakers, n), metric="cosine", linkage="average"
        ).fit_predict(X)

    labels = AgglomerativeClustering(
        n_clusters=None, distance_threshold=DIARIZATION_THRESHOLD,
        metric="cosine", linkage="average",
    ).fit_predict(X)

    # Re-assign tiny clusters (noise) to the closest large cluster.
    counts = np.bincount(labels)
    min_size = max(2, int(0.03 * n))
    big = [c for c in range(len(counts)) if counts[c] >= min_size]
    if big and len(big) < len(counts):
        cents = np.stack([X[labels == c].mean(0) for c in big])
        cents /= np.linalg.norm(cents, axis=1, keepdims=True)
        for i in range(n):
            if counts[labels[i]] < min_size:
                labels[i] = big[int(np.argmax(cents @ X[i]))]
    return labels


def assign_words(words, windows, labels):
    if not windows:
        return [0] * len(words)
    starts = np.array([w[0] for w in windows])
    ends = np.array([w[1] for w in windows])
    centers = (starts + ends) / 2
    out = []
    for w in words:
        mid = (w["start"] + w["end"]) / 2
        inside = np.where((starts <= mid) & (ends >= mid))[0]
        if len(inside):
            idx = inside[np.argmin(np.abs(centers[inside] - mid))]
        else:
            idx = int(np.argmin(np.abs(centers - mid)))
        out.append(int(labels[idx]))
    return out


def smooth(words, spk, min_dur=0.6):
    """Relabel very short speaker flips sandwiched between the same speaker."""
    runs, i = [], 0
    while i < len(spk):
        j = i
        while j + 1 < len(spk) and spk[j + 1] == spk[i]:
            j += 1
        runs.append([i, j, spk[i]])
        i = j + 1
    for k in range(1, len(runs) - 1):
        a, b, _ = runs[k]
        if words[b]["end"] - words[a]["start"] < min_dur and runs[k - 1][2] == runs[k + 1][2]:
            for x in range(a, b + 1):
                spk[x] = runs[k - 1][2]
    return spk


def _join(a: str, b: str) -> str:
    # add a space between two Latin words coming from different chunks
    if a and b and a[-1].isascii() and a[-1].isalnum() and b[0].isascii() and b[0].isalnum():
        return a + " " + b
    return a + b


def build_utterances(words, spk, max_gap=1.5, max_len=25.0):
    utts, cur = [], None
    for w, s in zip(words, spk):
        if cur is not None:
            gap = w["start"] - cur["end"]
            long_and_sentence_end = (cur["end"] - cur["start"] > max_len
                                     and cur["text"].rstrip()[-1:] in ".?!。？！")
            if s != cur["spk"] or gap > max_gap or long_and_sentence_end:
                utts.append(cur)
                cur = None
        if cur is None:
            cur = {"start": w["start"], "end": w["end"], "spk": s, "text": ""}
        cur["end"] = w["end"]
        cur["text"] = _join(cur["text"], w["text"])
    if cur:
        utts.append(cur)

    names = {}
    for u in utts:
        if u["spk"] not in names:
            names[u["spk"]] = f"Speaker {len(names) + 1}"
    return [
        {"start": round(u["start"], 2), "end": round(u["end"], 2),
         "speaker": names[u["spk"]], "text": u["text"].strip()}
        for u in utts if u["text"].strip()
    ], list(names.values())


def convert_script(segments, script):
    """Optionally convert Chinese characters: 'hk' = Traditional (HK), 's' = Simplified."""
    if script not in ("hk", "s"):
        return segments
    from opencc import OpenCC

    cc = OpenCC("s2hk" if script == "hk" else "t2s")
    for s in segments:
        s["text"] = cc.convert(s["text"])
    return segments


# --------------------------------------------------------------------------- #
def process(media_path, work_dir, model_name, language=None, num_speakers=None,
            script="", cb=lambda p, m: None):
    cb(0.02, "Extracting audio…")
    audio = extract_audio(media_path, os.path.join(work_dir, "audio.wav"))
    if len(audio) < SR * 0.5:
        raise RuntimeError("Audio is too short or empty.")
    duration = len(audio) / SR

    cb(0.05, f"Loading {MODEL_LABELS.get(model_name, model_name)} (first run downloads it)…")
    if model_name in QWEN_MODELS:
        words, lang = transcribe_qwen(audio, model_name, language, cb)
    else:
        words, lang = transcribe_whisper(audio, model_name, language, cb)
    words = [w for w in words if w["text"]]
    if not words:
        return {"language": lang, "duration": round(duration, 2), "speakers": [], "segments": []}

    cb(0.72, "Loading speaker model…")
    windows = make_windows(speech_regions(words))
    labels = cluster(embed_windows(audio, windows, cb), num_speakers) if windows else np.array([], int)

    cb(0.97, "Building timeline…")
    spk = smooth(words, assign_words(words, windows, labels))
    segments, speakers = build_utterances(words, spk)
    segments = convert_script(segments, script)
    return {"language": lang, "duration": round(duration, 2), "model": model_name,
            "speakers": speakers, "segments": segments}
