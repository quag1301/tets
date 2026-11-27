"""Estimate whether a video's narration is AI-generated (synthetic) speech.

Usage: python analyze_voice.py <work_dir> <results_dir>

Expects <work_dir>/audio.wav (and optionally meta.info.json). Writes
results.json, transcript.txt and report.md to <results_dir>.

Steps:
  1. Separate the voice from background music (Demucs), if possible.
  2. Run several open-source deepfake-speech classifiers on 6 s windows.
  3. Measure how natural the delivery is (pitch variation, pause rhythm).
  4. Transcribe with Whisper (helps spot scripted / templated narration).
No single signal is proof; the report says so.
"""

import json
import os
import subprocess
import sys
import traceback

import librosa
import numpy as np
import soundfile as sf

SR = 16000
MAX_SECONDS = 600          # analyse at most the first 10 minutes
WINDOW = 6.0               # seconds per detector window
MAX_WINDOWS = 40

# Public Hugging Face audio-classification models trained to tell real
# speech from synthetic/deepfake speech. Any that fail to load are skipped.
DETECTORS = [
    "MelodyMachine/Deepfake-audio-detection-V2",
    "mo-thecreator/Deepfake-audio-detection",
    "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification",
    "garystafford/wav2vec2-deepfake-voice-detector",
]

FAKE_WORDS = ("fake", "spoof", "synthetic", "ai", "deepfake", "generated")
REAL_WORDS = ("real", "bonafide", "bona-fide", "bona_fide", "human", "genuine")


def label_kind(label):
    low = label.lower()
    if any(w == low or w in low.split("_") or w in low.split("-") or w in low.split()
           for w in FAKE_WORDS) or "fake" in low or "spoof" in low:
        return "fake"
    if any(w in low for w in REAL_WORDS):
        return "real"
    return None


def separate_vocals(wav_path, work):
    out_dir = os.path.join(work, "sep")
    try:
        subprocess.run(
            ["python", "-m", "demucs", "--two-stems", "vocals", "-n", "htdemucs",
             "-o", out_dir, wav_path],
            check=True, timeout=1800,
        )
        stem = os.path.join(out_dir, "htdemucs",
                            os.path.splitext(os.path.basename(wav_path))[0], "vocals.wav")
        if os.path.exists(stem):
            return stem
    except Exception:
        traceback.print_exc()
    return None


def run_detectors(y):
    from transformers import pipeline

    n = int(WINDOW * SR)
    starts = list(range(0, max(len(y) - n, 1), n))
    if len(starts) > MAX_WINDOWS:
        idx = np.linspace(0, len(starts) - 1, MAX_WINDOWS).astype(int)
        starts = [starts[i] for i in idx]
    # skip near-silent windows
    windows = []
    for s in starts:
        seg = y[s:s + n]
        if np.sqrt(np.mean(seg ** 2)) > 0.01:
            windows.append((s / SR, seg))

    results = {}
    for name in DETECTORS:
        try:
            clf = pipeline("audio-classification", model=name, device=-1)
            fake_scores, per_window = [], []
            for t, seg in windows:
                out = clf({"raw": seg.astype(np.float32), "sampling_rate": SR}, top_k=None)
                scores = {o["label"]: float(o["score"]) for o in out}
                fake = sum(v for k, v in scores.items() if label_kind(k) == "fake")
                real = sum(v for k, v in scores.items() if label_kind(k) == "real")
                p_fake = fake / (fake + real) if (fake + real) > 0 else None
                per_window.append({"t": round(t, 1), "scores": scores, "p_fake": p_fake})
                if p_fake is not None:
                    fake_scores.append(p_fake)
            results[name] = {
                "labels": list(clf.model.config.id2label.values()),
                "windows": len(per_window),
                "mean_p_fake": float(np.mean(fake_scores)) if fake_scores else None,
                "median_p_fake": float(np.median(fake_scores)) if fake_scores else None,
                "share_windows_fake": float(np.mean([s > 0.5 for s in fake_scores])) if fake_scores else None,
                "per_window": per_window,
            }
            print(f"[{name}] mean p_fake={results[name]['mean_p_fake']}")
        except Exception as e:
            traceback.print_exc()
            results[name] = {"error": repr(e)[:500]}
    return results


def prosody(y):
    out = {}
    f0, voiced, _ = librosa.pyin(y[: SR * 180], fmin=60, fmax=400, sr=SR,
                                 frame_length=1024)
    f0v = f0[voiced & ~np.isnan(f0)]
    if len(f0v) > 50:
        semis = 12 * np.log2(f0v / np.median(f0v))
        out["f0_median_hz"] = float(np.median(f0v))
        out["f0_std_semitones"] = float(np.std(semis))
        out["f0_range_p5_p95_semitones"] = float(np.percentile(semis, 95) - np.percentile(semis, 5))
    intervals = librosa.effects.split(y, top_db=35, frame_length=1024, hop_length=256)
    gaps = [(intervals[i + 1][0] - intervals[i][1]) / SR for i in range(len(intervals) - 1)]
    gaps = [g for g in gaps if g >= 0.15]
    if gaps:
        out["pauses_count"] = len(gaps)
        out["pause_mean_s"] = float(np.mean(gaps))
        out["pause_cv"] = float(np.std(gaps) / np.mean(gaps))
        out["pauses_per_minute"] = float(len(gaps) / (len(y) / SR / 60))
    # energy in the very top band: many TTS vocoders leave little or odd HF content
    S = np.abs(librosa.stft(y[: SR * 120], n_fft=1024))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=1024)
    total = S.sum() + 1e-9
    out["energy_share_above_6khz"] = float(S[freqs > 6000].sum() / total)
    return out


def transcribe(path):
    from faster_whisper import WhisperModel

    model = WhisperModel("small", device="cpu", compute_type="int8")
    segments, info = model.transcribe(path, vad_filter=True)
    lines = [f"[{s.start:7.1f}] {s.text.strip()}" for s in segments]
    return info.language, "\n".join(lines)


def main():
    work, res = sys.argv[1], sys.argv[2]
    os.makedirs(res, exist_ok=True)
    src = os.path.join(work, "audio.wav")

    y_full, _ = librosa.load(src, sr=SR, mono=True, duration=MAX_SECONDS)
    clip = os.path.join(work, "clip.wav")
    sf.write(clip, y_full, SR)

    meta = {}
    mpath = os.path.join(work, "meta.info.json")
    if os.path.exists(mpath):
        m = json.load(open(mpath))
        meta = {k: m.get(k) for k in ("title", "channel", "channel_url", "uploader_id",
                                      "upload_date", "duration", "description", "tags",
                                      "view_count", "channel_follower_count")}

    vocals = separate_vocals(clip, work)
    y = librosa.load(vocals, sr=SR, mono=True)[0] if vocals else y_full

    results = {
        "meta": meta,
        "analysed_seconds": round(len(y) / SR, 1),
        "vocals_separated": bool(vocals),
        "detectors": run_detectors(y),
    }
    if vocals:
        results["detectors_on_original_mix"] = {
            k: {kk: v.get(kk) for kk in ("mean_p_fake", "share_windows_fake", "error")}
            for k, v in run_detectors(y_full).items()
        }
    try:
        results["prosody"] = prosody(y)
    except Exception as e:
        results["prosody"] = {"error": repr(e)}
    try:
        lang, text = transcribe(vocals or clip)
        results["language"] = lang
        open(os.path.join(res, "transcript.txt"), "w").write(text)
    except Exception as e:
        results["transcript_error"] = repr(e)

    json.dump(results, open(os.path.join(res, "results.json"), "w"), indent=2)

    # Markdown report
    r = ["# AI voice check", ""]
    if meta:
        r += [f"**Video:** {meta.get('title')}  ",
              f"**Channel:** {meta.get('channel')} ({meta.get('channel_url')})  ",
              f"**Uploaded:** {meta.get('upload_date')}, duration {meta.get('duration')} s", ""]
    r += [f"Analysed {results['analysed_seconds']} s; voice separated from music: "
          f"{results['vocals_separated']}", "",
          "| Detector | mean P(fake) | windows judged fake | windows |", "|---|---|---|---|"]
    for k, v in results["detectors"].items():
        if "error" in v:
            r.append(f"| {k} | error | | |")
        else:
            mp = v["mean_p_fake"]
            sw = v["share_windows_fake"]
            r.append(f"| {k} | {mp:.2f} | {sw:.0%} | {v['windows']} |" if mp is not None
                     else f"| {k} | labels not recognised: {v['labels']} | | |")
    r += ["", "## Delivery measurements", "```", json.dumps(results.get("prosody"), indent=2), "```",
          "", "Detectors are imperfect, especially on compressed YouTube audio. Treat these as "
          "likelihoods, not proof."]
    open(os.path.join(res, "report.md"), "w").write("\n".join(r) + "\n")
    print("\n".join(r))


if __name__ == "__main__":
    main()
