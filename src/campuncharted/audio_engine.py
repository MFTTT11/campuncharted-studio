"""Edge-TTS WordBoundary synthesizer, tight silence trimmer, and procedural stereo nature ambience."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import edge_tts
import numpy as np

from .config import (
    DOC_CHAPTER_GAP_SECONDS,
    DOC_TTS_PITCH,
    DOC_TTS_RATE,
    SHORTS_BEAT_GAP_SECONDS,
    SHORTS_TTS_PITCH,
    SHORTS_TTS_RATE,
)


@dataclass
class WordTiming:
    word: str
    start: float  # seconds on global video timeline
    end: float    # seconds on global video timeline


@dataclass
class BeatAudio:
    index: int
    text: str
    audio_path: Path
    start: float
    duration: float
    words: list[WordTiming]


def prepare_tts_spoken_text(text: str) -> str:
    """Strip trailing ellipses/em-dashes before Edge-TTS so loop-connector beats keep energetic forward pitch."""
    cleaned = " ".join(str(text or "").split()).strip()
    if not cleaned:
        return ""
    cleaned = re.sub(r"(?:\.{2,}|…|[—–-])+\s*$", "", cleaned).strip()
    return cleaned or " ".join(str(text or "").split()).strip()


def probe_audio_duration(path: Path) -> float:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    return max(0.05, float(proc.stdout.strip()))


async def _synthesize_one(
    text: str,
    out_mp3: Path,
    voices: tuple[str, ...],
    *,
    rate: str,
    pitch: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Synthesize text via Edge-TTS using WordBoundary events, falling back smoothly across voices."""
    spoken_text = prepare_tts_spoken_text(text)
    last_error: Exception | None = None
    for voice in voices:
        for attempt in range(2):
            try:
                if out_mp3.exists():
                    out_mp3.unlink()
                comm = edge_tts.Communicate(
                    spoken_text,
                    voice,
                    rate=rate,
                    pitch=pitch,
                    boundary="WordBoundary",
                )
                boundaries: list[dict[str, Any]] = []
                audio_bytes = bytearray()
                async for chunk in comm.stream():
                    ctype = chunk.get("type")
                    if ctype == "audio":
                        audio_bytes.extend(chunk["data"])
                    elif ctype in ("WordBoundary", "SentenceBoundary"):
                        boundaries.append(
                            {
                                "type": ctype,
                                "offset_sec": float(chunk.get("offset", 0)) / 10_000_000.0,
                                "duration_sec": float(chunk.get("duration", 0)) / 10_000_000.0,
                                "text": str(chunk.get("text", "")),
                            }
                        )
                if len(audio_bytes) < 512:
                    raise RuntimeError("Empty TTS output")
                out_mp3.write_bytes(bytes(audio_bytes))
                return voice, boundaries
            except Exception as err:
                last_error = err
                await asyncio.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Edge-TTS failed across all voices: {last_error}")


def _trim_silence_and_convert(
    src_mp3: Path,
    dst_wav: Path,
    *,
    tight_tail: bool = False,
) -> tuple[float, float]:
    """Trim leading/trailing dead silence tightly so Shorts have zero awkward pauses.

    Returns (new_duration_sec, estimated_leading_trim_sec).
    """
    raw_dur = probe_audio_duration(src_mp3)
    tail_thresh = "-35dB" if tight_tail else "-42dB"
    # Trim leading silence gently and trailing silence tightly while converting to 44.1kHz stereo WAV
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_mp3),
            "-af",
            f"silenceremove=start_periods=1:start_duration=0.02:start_threshold=-42dB,"
            f"areverse,silenceremove=start_periods=1:start_duration=0.015:start_threshold={tail_thresh},areverse,"
            "highpass=f=75,equalizer=f=2800:width_type=o:width=1.5:g=1.8",
            "-ar",
            "44100",
            "-ac",
            "2",
            str(dst_wav),
        ],
        check=True,
        timeout=45,
    )
    new_dur = probe_audio_duration(dst_wav)
    lead_shift = max(0.0, min(0.12, (raw_dur - new_dur) * 0.35))
    return new_dur, lead_shift


def build_word_timings(
    text: str,
    boundaries: list[dict[str, Any]],
    *,
    timeline_offset: float,
    clip_duration: float,
    lead_shift: float = 0.0,
) -> list[WordTiming]:
    """Map Edge-TTS WordBoundary events onto the trimmed beat timeline (with proportional fallback)."""
    word_events = [b for b in boundaries if b.get("type") == "WordBoundary" and b.get("text", "").strip()]
    timings: list[WordTiming] = []
    if word_events:
        max_start = max(0.0, clip_duration - 0.08)
        for ev in word_events:
            s = min(max_start, max(0.0, ev["offset_sec"] - lead_shift))
            d = max(0.08, ev["duration_sec"])
            e = min(clip_duration, s + d)
            if e <= s:
                e = min(clip_duration, s + 0.08)
            timings.append(WordTiming(word=ev["text"].strip(), start=timeline_offset + s, end=timeline_offset + e))
        # Ensure strictly monotonic non-overlapping times
        for i in range(len(timings) - 1):
            if timings[i].end > timings[i + 1].start:
                timings[i].end = max(timings[i].start + 0.04, timings[i + 1].start)
        return timings

    # Clean proportional fallback if voice emitted only SentenceBoundary or synthetic audio was used
    words = [w for w in str(text).split() if w.strip()]
    if not words:
        return []
    weights = [max(2, len(w)) for w in words]
    total_w = float(sum(weights))
    cursor = timeline_offset
    for word, weight in zip(words, weights):
        dur = clip_duration * (weight / total_w)
        timings.append(WordTiming(word=word, start=cursor, end=cursor + dur))
        cursor += dur
    return timings


def synthesize_narration_beats(
    texts: list[str],
    work_dir: Path,
    *,
    voices: tuple[str, ...],
    rate: str = SHORTS_TTS_RATE,
    pitch: str = SHORTS_TTS_PITCH,
    gap_seconds: float = SHORTS_BEAT_GAP_SECONDS,
) -> tuple[Path, list[BeatAudio], float]:
    """Synthesize all narration beats with consistent voice, trim silence, and concat into narration.wav."""
    audio_dir = work_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    async def _run_all() -> list[tuple[Path, list[dict[str, Any]]]]:
        results: list[tuple[Path, list[dict[str, Any]]]] = []
        locked_voice: tuple[str, ...] = voices
        for idx, text in enumerate(texts):
            mp3 = audio_dir / f"beat_{idx:02d}.mp3"
            used_voice, bounds = await _synthesize_one(text, mp3, locked_voice, rate=rate, pitch=pitch)
            locked_voice = (used_voice,) + tuple(v for v in voices if v != used_voice)
            results.append((mp3, bounds))
        return results

    raw_results = asyncio.run(_run_all())

    beats: list[BeatAudio] = []
    concat_parts: list[Path] = []
    gap_wav = audio_dir / "gap.wav"
    _write_silence_wav(gap_wav, gap_seconds)

    timeline = 0.0
    for idx, (text, (mp3, bounds)) in enumerate(zip(texts, raw_results)):
        wav = audio_dir / f"beat_{idx:02d}.wav"
        is_loop_tail = idx == len(texts) - 1 and gap_seconds <= 0.08
        dur, lead_shift = _trim_silence_and_convert(mp3, wav, tight_tail=is_loop_tail)
        words = build_word_timings(
            text,
            bounds,
            timeline_offset=timeline,
            clip_duration=dur,
            lead_shift=lead_shift,
        )
        beats.append(BeatAudio(index=idx, text=text, audio_path=wav, start=timeline, duration=dur, words=words))
        concat_parts.append(wav)
        timeline += dur
        if idx < len(texts) - 1 and gap_seconds > 0.01:
            concat_parts.append(gap_wav)
            timeline += gap_seconds

    concat_list = audio_dir / "narration_concat.txt"
    concat_list.write_text("\n".join(f"file '{p.resolve()}'" for p in concat_parts) + "\n", encoding="utf-8")
    narration_wav = audio_dir / "narration_full.wav"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c:a",
            "pcm_s16le",
            "-ar",
            "44100",
            "-ac",
            "2",
            str(narration_wav),
        ],
        check=True,
        timeout=120,
    )
    actual_dur = probe_audio_duration(narration_wav)
    return narration_wav, beats, actual_dur


def _write_silence_wav(path: Path, seconds: float, sample_rate: int = 44100) -> None:
    n = max(1, int(sample_rate * max(0.01, seconds)))
    data = np.zeros((n, 2), dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(data.tobytes())


SUPPORTED_MUSIC_EXTENSIONS = (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac")

MOOD_MUSIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "ALPINE_WIND": ("alpine", "mountain", "wind", "peak", "snow", "winter"),
    "FOREST_RAIN": ("forest", "rain", "wood", "mist", "storm", "river"),
    "CAMPFIRE_NIGHT": ("campfire", "night", "fire", "cozy", "dark", "stars"),
    "CANYON_BREEZE": ("canyon", "desert", "breeze", "dune", "sand", "coast"),
    "EPIC_DISCOVERY": ("epic", "discovery", "cinematic", "doc", "documentary", "orchestral", "nature", "adventure"),
}

# Cinematic 4-chord progressions: (sub_bass_hz, (cello_hz, viola_hz, high_str1_hz, high_str2_hz))
# Warm, inspiring documentary voicings (never horror/dissonant) with 49-88 Hz sub-bass foundation.
CINEMATIC_PROGRESSIONS: dict[str, tuple[tuple[float, tuple[float, float, float, float]], ...]] = {
    "ALPINE_WIND": (
        (73.42, (146.83, 220.00, 293.66, 369.99)),   # Dmaj
        (61.74, (123.47, 185.00, 246.94, 293.66)),   # Bm7
        (49.00, (146.83, 196.00, 246.94, 293.66)),   # Gmaj
        (55.00, (110.00, 164.81, 220.00, 293.66)),   # Asus4
    ),
    "FOREST_RAIN": (
        (65.41, (130.81, 196.00, 261.63, 329.63)),   # Cmaj
        (55.00, (110.00, 164.81, 220.00, 261.63)),   # Am7
        (87.31, (130.81, 174.61, 220.00, 261.63)),   # Fmaj7
        (49.00, (146.83, 196.00, 261.63, 293.66)),   # Gsus4
    ),
    "CAMPFIRE_NIGHT": (
        (55.00, (110.00, 164.81, 220.00, 277.18)),   # Amaj
        (61.74, (123.47, 185.00, 220.00, 277.18)),   # F#m7/B
        (73.42, (146.83, 220.00, 277.18, 329.63)),   # Dmaj9
        (82.41, (164.81, 220.00, 246.94, 329.63)),   # Esus4
    ),
    "CANYON_BREEZE": (
        (73.42, (146.83, 220.00, 329.63, 440.00)),   # Dsus2
        (58.27, (116.54, 174.61, 233.08, 293.66)),   # Bbmaj
        (65.41, (130.81, 196.00, 261.63, 329.63)),   # Cmaj
        (55.00, (110.00, 164.81, 220.00, 293.66)),   # Asus4
    ),
    "EPIC_DISCOVERY": (
        (65.41, (130.81, 196.00, 293.66, 392.00)),   # Csus2
        (49.00, (146.83, 196.00, 246.94, 392.00)),   # Gmaj
        (55.00, (110.00, 164.81, 220.00, 329.63)),   # Am
        (87.31, (130.81, 174.61, 261.63, 329.63)),   # Fmaj7
    ),
}


def find_music_track(
    music_dir: Path | None,
    *,
    mood: str = "ALPINE_WIND",
    format_type: str = "short",
    seed_key: str = "",
) -> Path | None:
    """Discover a custom royalty-free audio bed inside assets/music/ matched by mood & format."""
    if music_dir is None or not music_dir.is_dir():
        return None
    candidates: list[Path] = []
    for path in sorted(music_dir.rglob("*")):
        if not path.is_file():
            continue
        if any(part.startswith(".") for part in path.relative_to(music_dir).parts):
            continue
        if path.suffix.lower() not in SUPPORTED_MUSIC_EXTENSIONS:
            continue
        try:
            if path.stat().st_size < 4096:
                continue
        except OSError:
            continue
        candidates.append(path)
    if not candidates:
        return None

    mood_keywords = MOOD_MUSIC_KEYWORDS.get(mood.upper(), ())
    is_doc = format_type.lower().startswith("doc")

    def _score(p: Path) -> tuple[int, int]:
        rel = p.relative_to(music_dir).as_posix().lower()
        mood_hits = sum(1 for kw in mood_keywords if kw in rel)
        has_short = "short" in rel
        has_doc = "documentary" in rel or "/doc" in f"/{rel}" or rel.startswith("doc_") or rel.startswith("doc-")
        if is_doc:
            fmt_score = 2 if has_doc else (-1 if has_short else 1)
        else:
            fmt_score = 2 if has_short else (-1 if has_doc else 1)
        return (1 if mood_hits > 0 else 0, fmt_score)

    scored = [(_score(p), p) for p in candidates]
    best_score = max(s for s, _ in scored)
    best_pool = [p for s, p in scored if s == best_score]
    digest = hashlib.sha256(f"{seed_key}:{mood}:{format_type}".encode("utf-8")).hexdigest()
    return best_pool[int(digest[:8], 16) % len(best_pool)]


def prepare_music_bed(
    music_track: Path,
    out_wav: Path,
    duration_seconds: float,
    *,
    loop_snappy: bool = False,
    sample_rate: int = 44100,
) -> Path | None:
    """Decode, seamlessly loop, EQ-shape, and fade a custom assets/music/ track into stereo 44.1kHz WAV."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    dur = max(1.0, float(duration_seconds))
    fade_in = 0.05 if loop_snappy else 1.20
    fade_out = 0.08 if loop_snappy else 2.20
    fade_out_start = max(0.0, dur - fade_out)
    af = (
        f"highpass=f=32,lowpass=f=13500,"
        f"afade=t=in:st=0:d={fade_in:.3f},"
        f"afade=t=out:st={fade_out_start:.3f}:d={fade_out:.3f}"
    )
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-stream_loop",
                "-1",
                "-i",
                str(music_track),
                "-t",
                f"{dur:.3f}",
                "-af",
                af,
                "-c:a",
                "pcm_s16le",
                "-ar",
                str(sample_rate),
                "-ac",
                "2",
                str(out_wav),
            ],
            check=True,
            timeout=120,
        )
        return out_wav if out_wav.is_file() and out_wav.stat().st_size > 1024 else None
    except (OSError, subprocess.SubprocessError) as err:
        print(f"[AUDIO] Custom music bed '{music_track.name}' failed to decode ({err}); falling back to cinematic synth.", flush=True)
        return None


def _synthesize_cinematic_score(
    n_samples: int,
    *,
    mood: str,
    loop_snappy: bool,
    sample_rate: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a deep cinematic sub-bass (49-88 Hz) + warm bowed-string ensemble in low-RAM chunks."""
    progression = CINEMATIC_PROGRESSIONS.get(mood.upper(), CINEMATIC_PROGRESSIONS["ALPINE_WIND"])
    bar_sec = 5.5 if loop_snappy else 12.0
    xfade_sec = min(1.8, bar_sec * 0.30)

    score_l = np.zeros(n_samples, dtype=np.float32)
    score_r = np.zeros(n_samples, dtype=np.float32)

    chunk_size = sample_rate * 16
    num_chords = len(progression)

    def _chord_pair(
        t_seg: np.ndarray,
        sub_hz: float,
        str_hzs: tuple[float, float, float, float],
    ) -> tuple[np.ndarray, np.ndarray]:
        two_pi = np.float32(2.0 * math.pi)

        def _wrapped_phase(freq: float) -> np.ndarray:
            return (two_pi * ((t_seg * float(freq)) % 1.0).astype(np.float32)).astype(np.float32)

        # 1. Deep cinematic sub-bass (centered mono sub fundamental + warm 2nd/3rd cello-body harmonics)
        sub_swell = (np.float32(0.72) + np.float32(0.28) * np.sin(_wrapped_phase(0.055))).astype(np.float32)
        sub_ph = _wrapped_phase(sub_hz)
        sub_core = (
            np.sin(sub_ph) * np.float32(0.19)
            + np.sin(sub_ph * np.float32(2.0)) * np.float32(0.075)
            + np.sin(sub_ph * np.float32(3.0)) * np.float32(0.022)
        ) * sub_swell
        ch_l = sub_core.copy()
        ch_r = sub_core.copy()

        # 2. Lush bowed-string ensemble (filtered warm overtones + organic subtle vibrato + stereo detune)
        for idx_v, hz in enumerate(str_hzs):
            amp = np.float32(0.068 / (1.0 + 0.28 * idx_v))
            swell = (
                np.float32(0.58)
                + np.float32(0.42) * np.sin(_wrapped_phase(0.042 + 0.013 * idx_v) + np.float32(idx_v * 1.15))
            ).astype(np.float32)
            vib = np.sin(_wrapped_phase(4.6 + 0.22 * idx_v) + np.float32(idx_v * 0.9)) * np.float32(0.011)

            detune_l = 0.9982 if idx_v % 2 == 0 else 1.0018
            detune_r = 1.0024 if idx_v % 2 == 0 else 0.9976
            ph_l = _wrapped_phase(hz * detune_l) + vib
            ph_r = _wrapped_phase(hz * detune_r) + vib + np.float32(0.45)

            voice_l = (
                np.sin(ph_l)
                + np.float32(0.40) * np.sin(ph_l * np.float32(2.0) + np.float32(0.25))
                + np.float32(0.16) * np.sin(ph_l * np.float32(3.0) + np.float32(0.65))
                + np.float32(0.06) * np.sin(ph_l * np.float32(4.0) + np.float32(1.05))
            ) * (swell * amp)
            voice_r = (
                np.sin(ph_r)
                + np.float32(0.40) * np.sin(ph_r * np.float32(2.0) + np.float32(0.35))
                + np.float32(0.16) * np.sin(ph_r * np.float32(3.0) + np.float32(0.75))
                + np.float32(0.06) * np.sin(ph_r * np.float32(4.0) + np.float32(1.15))
            ) * (swell * amp)

            ch_l += voice_l
            ch_r += voice_r
        return ch_l, ch_r

    for start in range(0, n_samples, chunk_size):
        end = min(n_samples, start + chunk_size)
        t_chunk = np.arange(start, end, dtype=np.float64) / float(sample_rate)
        bar_pos = t_chunk / float(bar_sec)
        bar_idx = np.floor(bar_pos).astype(np.int32)
        in_bar_sec = (t_chunk - (bar_idx.astype(np.float64) * float(bar_sec))).astype(np.float32)
        chord_idx = bar_idx % num_chords

        # Compute raised-cosine blend weight into the next chord during the final xfade_sec of each bar
        fade_start = np.float32(bar_sec - xfade_sec)
        blend = np.clip((in_bar_sec - fade_start) / np.float32(max(0.05, xfade_sec)), 0.0, 1.0)
        w_next = (np.float32(0.5) * (np.float32(1.0) - np.cos(np.float32(math.pi) * blend))).astype(np.float32)
        w_curr = (np.float32(1.0) - w_next).astype(np.float32)

        out_l = np.zeros(end - start, dtype=np.float32)
        out_r = np.zeros(end - start, dtype=np.float32)
        # Only synthesize chords that actually appear in this chunk
        active_chords = set(int(c) for c in np.unique(chord_idx))
        next_chord_idx = (chord_idx + 1) % num_chords
        active_chords.update(int(c) for c in np.unique(next_chord_idx[w_next > 0.0]))

        for c_id in sorted(active_chords):
            mask_curr = (chord_idx == c_id) & (w_curr > 0.0)
            mask_next = (next_chord_idx == c_id) & (w_next > 0.0)
            mask_any = mask_curr | mask_next
            if not np.any(mask_any):
                continue
            sub_hz, str_hzs = progression[c_id]
            cl, cr = _chord_pair(t_chunk[mask_any], sub_hz, str_hzs)
            weight = np.where(mask_curr[mask_any], w_curr[mask_any], np.float32(0.0)) + np.where(
                mask_next[mask_any], w_next[mask_any], np.float32(0.0)
            )
            out_l[mask_any] += cl * weight
            out_r[mask_any] += cr * weight

        score_l[start:end] = out_l
        score_r[start:end] = out_r

    return score_l, score_r


def generate_nature_soundscape(
    out_wav: Path,
    duration_seconds: float,
    *,
    mood: str = "ALPINE_WIND",
    include_hook_swell: bool = True,
    loop_snappy: bool = False,
    beat_timestamps: list[float] | None = None,
    sample_rate: int = 44100,
    music_dir: Path | None = None,
    music_track: Path | None = None,
    format_type: str = "short",
    seed_key: str = "",
) -> Path:
    """Generate a cinematic stereo nature + deep sub-bass/bowed-string score (or blend a custom assets/music/ track).

    Moods:
    - ALPINE_WIND: soft stereo mountain breeze + deep D-major sub-bass & warm bowed strings
    - FOREST_RAIN: gentle stereo rain patter + reflective C-major sub-bass & cello/viola ensemble
    - CAMPFIRE_NIGHT: cozy night breeze + subtle wood crackles + warm A-major nocturnal score
    - CANYON_BREEZE: airy desert wind + expansive Dsus2 sub-bass & strings
    - EPIC_DISCOVERY: National Geographic style cinematic chord progression + gentle nature breeze
    """
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    n = max(sample_rate, int(sample_rate * (duration_seconds + 0.5)))
    seed_hex = hashlib.sha256(f"{mood}:{int(duration_seconds)}:{seed_key}".encode("utf-8")).hexdigest()[:8]
    rng = np.random.default_rng(int(seed_hex, 16))
    t = np.linspace(0.0, n / sample_rate, n, endpoint=False, dtype=np.float32)

    # Smooth pink/brown noise foundation via FFT spectral shaping (fast & clean in numpy)
    def colored_noise(beta: float) -> np.ndarray:
        white = rng.standard_normal(n).astype(np.float32)
        spec = np.fft.rfft(white)
        freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
        freqs[0] = 1.0
        scale = 1.0 / (freqs ** (beta / 2.0))
        # Band-limit cleanly between 60 Hz and 6500 Hz
        scale *= np.where(freqs < 60.0, freqs / 60.0, 1.0)
        scale *= np.exp(-((freqs / 4800.0) ** 2))
        shaped = np.fft.irfft(spec * scale, n=n).astype(np.float32)
        peak = float(np.max(np.abs(shaped))) or 1.0
        return shaped / peak

    left_noise = colored_noise(1.55 if mood != "FOREST_RAIN" else 1.05)
    right_noise = colored_noise(1.55 if mood != "FOREST_RAIN" else 1.05)

    # Check for optional custom royalty-free track in assets/music/
    chosen_music = music_track if (music_track and music_track.is_file()) else find_music_track(
        music_dir,
        mood=mood,
        format_type=format_type,
        seed_key=seed_key,
    )
    custom_music_stereo: tuple[np.ndarray, np.ndarray] | None = None
    if chosen_music is not None:
        prepared = prepare_music_bed(
            chosen_music,
            out_wav.with_name(f"{out_wav.stem}_music_bed.wav"),
            n / sample_rate,
            loop_snappy=loop_snappy,
            sample_rate=sample_rate,
        )
        if prepared is not None:
            try:
                with wave.open(str(prepared), "rb") as wf:
                    raw_frames = wf.readframes(wf.getnframes())
                    n_ch = wf.getnchannels()
                arr = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32) / np.float32(32768.0)
                if n_ch >= 2:
                    arr = arr.reshape(-1, n_ch)
                    ml, mr = arr[:, 0], arr[:, 1]
                else:
                    ml = mr = arr
                m_peak = float(max(np.max(np.abs(ml)), np.max(np.abs(mr)), 1e-6))
                ml = (ml / m_peak) * np.float32(0.42)
                mr = (mr / m_peak) * np.float32(0.42)
                buf_l = np.zeros(n, dtype=np.float32)
                buf_r = np.zeros(n, dtype=np.float32)
                copy_len = min(n, len(ml))
                buf_l[:copy_len] = ml[:copy_len]
                buf_r[:copy_len] = mr[:copy_len]
                custom_music_stereo = (buf_l, buf_r)
                print(f"[AUDIO] Using custom music bed from assets/music/: {chosen_music.name}", flush=True)
            except (OSError, ValueError, wave.Error) as err:
                print(f"[AUDIO] Could not read prepared music bed ({err}); falling back to cinematic synth.", flush=True)

    # Slow organic stereo wind/rain breathing envelope
    mod_l = 0.65 + 0.35 * np.sin(2.0 * math.pi * 0.11 * t + 0.4)
    mod_r = 0.65 + 0.35 * np.sin(2.0 * math.pi * 0.09 * t + 2.1)
    noise_gain = 0.14 if custom_music_stereo is not None else (0.26 if mood == "FOREST_RAIN" else 0.17)
    left = (left_noise * mod_l * np.float32(noise_gain)).astype(np.float32)
    right = (right_noise * mod_r * np.float32(noise_gain)).astype(np.float32)

    if custom_music_stereo is not None:
        # Skip synthetic chords when custom music is present so keys NEVER clash!
        left += custom_music_stereo[0]
        right += custom_music_stereo[1]
    else:
        # Deep cinematic sub-bass + warm bowed-string ensemble progression
        score_l, score_r = _synthesize_cinematic_score(
            n,
            mood=mood,
            loop_snappy=loop_snappy,
            sample_rate=sample_rate,
        )
        left += score_l
        right += score_r

    # Subtle cozy campfire crackles for CAMPFIRE_NIGHT
    if mood == "CAMPFIRE_NIGHT":
        crackle_count = max(8, int(duration_seconds * 4.5))
        positions = rng.integers(0, max(1, n - 400), size=crackle_count)
        for pos in positions:
            length = int(rng.integers(45, 160))
            decay = np.exp(-np.linspace(0.0, 5.5, length, dtype=np.float32))
            burst = rng.standard_normal(length).astype(np.float32) * decay * float(rng.uniform(0.08, 0.22))
            pan = float(rng.uniform(0.25, 0.75))
            left[pos : pos + length] += burst * pan
            right[pos : pos + length] += burst * (1.0 - pan)

    # Subtle cinematic momentum pulse (~108 BPM muted low pulse) exclusively for viral Shorts without custom music
    if loop_snappy and custom_music_stereo is None and duration_seconds >= 5.0:
        step_sec = 60.0 / 108.0
        pulse_t = step_sec
        pulse_idx = 0
        while pulse_t < duration_seconds - 0.25:
            pos = int(pulse_t * sample_rate)
            p_len = min(n - pos, int(sample_rate * 0.14))
            if p_len > 100:
                pt = np.linspace(0.0, p_len / sample_rate, p_len, dtype=np.float32)
                base_hz = 74.0 if (pulse_idx % 2 == 0) else 62.0
                thump = np.sin(2.0 * math.pi * (base_hz - 24.0 * pt) * pt) * np.exp(-pt * 24.0) * 0.13
                left[pos : pos + p_len] += thump
                right[pos : pos + p_len] += thump
            pulse_t += step_sec
            pulse_idx += 1

    # Crisp sub-impact + airy whoosh at t=0.0s, beat-synced transition whooshes, and climax riser
    if include_hook_swell:
        hit_len = min(n, int(sample_rate * 0.48))
        ht = np.linspace(0.0, hit_len / sample_rate, hit_len, dtype=np.float32)
        sub = np.sin(2.0 * math.pi * (96.0 - 46.0 * ht) * ht) * np.exp(-ht * 7.2) * 0.36
        whoosh = left_noise[:hit_len] * np.sin(math.pi * ht / max(0.01, ht[-1])) * 0.24
        left[:hit_len] += sub + whoosh
        right[:hit_len] += sub + whoosh

        # Add tactile airy transition whooshes synced to spoken beat cuts (keeps retention sharp every ~2-3s)
        valid_beats = sorted(
            ts for ts in (beat_timestamps or []) if 0.9 <= float(ts) <= max(0.9, duration_seconds - 0.6)
        )
        climax_ts = valid_beats[-2] if len(valid_beats) >= 3 else (duration_seconds * 0.62 if duration_seconds >= 12.0 else None)

        for idx_b, ts in enumerate(valid_beats):
            if climax_ts is not None and abs(ts - climax_ts) < 0.2:
                continue
            w_len = int(sample_rate * 0.16)
            start_i = max(0, int((ts - 0.06) * sample_rate))
            end_i = min(n, start_i + w_len)
            actual = end_i - start_i
            if actual > 120:
                wt = np.linspace(0.0, actual / sample_rate, actual, dtype=np.float32)
                env = np.maximum(0.0, np.sin(math.pi * wt / max(0.01, float(wt[-1])))) ** 1.4
                pan_l = 0.65 if (idx_b % 2 == 0) else 0.35
                sweep = left_noise[start_i:end_i] * env * 0.16
                snap = np.sin(2.0 * math.pi * (140.0 - 65.0 * wt) * wt) * np.exp(-wt * 22.0) * 0.10
                left[start_i:end_i] += sweep * pan_l + snap
                right[start_i:end_i] += sweep * (1.0 - pan_l) + snap

        # Climax/payoff tension riser into crisp hit right before the big reveal
        if climax_ts is not None and climax_ts > 1.2:
            riser_sec = 0.42
            r_end = min(n, int(climax_ts * sample_rate))
            r_start = max(0, r_end - int(riser_sec * sample_rate))
            r_len = r_end - r_start
            if r_len > 200:
                rt = np.linspace(0.0, r_len / sample_rate, r_len, dtype=np.float32)
                r_env = (rt / max(0.01, float(rt[-1]))) ** 2.0
                riser_tone = np.sin(2.0 * math.pi * (180.0 + 360.0 * (rt / max(0.01, float(rt[-1])))) * rt) * r_env * 0.11
                riser_air = left_noise[r_start:r_end] * r_env * 0.20
                left[r_start:r_end] += riser_tone + riser_air
                right[r_start:r_end] += riser_tone + riser_air

            tw_pos = r_end
            tw_len = min(n - tw_pos, int(sample_rate * 0.36))
            if tw_len > 200:
                wt = np.linspace(0.0, tw_len / sample_rate, tw_len, dtype=np.float32)
                accent = np.sin(2.0 * math.pi * (86.0 - 36.0 * wt) * wt) * np.exp(-wt * 7.8) * 0.28
                left[tw_pos : tw_pos + tw_len] += accent
                right[tw_pos : tw_pos + tw_len] += accent

    # Seamless loop-friendly micro-fade for Shorts vs long cinematic fade for Documentaries
    fade_in = min(n, int(sample_rate * (0.04 if loop_snappy else 0.35)))
    fade_out = min(n, int(sample_rate * (0.03 if loop_snappy else 1.40)))
    left[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    right[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    left[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
    right[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)

    stereo = np.nan_to_num(np.stack([left, right], axis=1), nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(stereo))) or 1.0
    stereo = (stereo / peak) * 0.48
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return out_wav


def mix_narration_and_ambience(
    narration_wav: Path,
    ambience_wav: Path,
    out_m4a: Path,
    *,
    duration_seconds: float,
    ambience_volume: float = 0.24,
) -> Path:
    """Broadcast-grade sidechain ducking + EBU R128 loudness normalization (-14 LUFS)."""
    out_m4a.parent.mkdir(parents=True, exist_ok=True)
    # Split narration into main voice + sidechain trigger so ambience ducks cleanly during speech
    filter_complex = (
        f"[0:a]asplit=2[voice_main][voice_sc];"
        f"[1:a]atrim=0:{duration_seconds:.3f},volume={ambience_volume:.3f}[amb];"
        f"[amb][voice_sc]sidechaincompress=threshold=0.018:ratio=5:attack=25:release=320:makeup=1[ducked_amb];"
        f"[voice_main]acompressor=threshold=-18dB:ratio=2.8:attack=15:release=220:makeup=2.5[comp_voice];"
        f"[comp_voice][ducked_amb]amix=inputs=2:duration=first:dropout_transition=0.4:normalize=0,"
        f"loudnorm=I=-14:TP=-1.0:LRA=9[aout]"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(narration_wav),
            "-i",
            str(ambience_wav),
            "-filter_complex",
            filter_complex,
            "-map",
            "[aout]",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "44100",
            str(out_m4a),
        ],
        check=True,
        timeout=180,
    )
    return out_m4a


def generate_ambient_marathon_audio(
    out_m4a: Path,
    duration_seconds: float,
    *,
    mood: str = "CAMPFIRE_NIGHT",
    music_dir: Path | None = None,
    seed_key: str = "",
    tile_seconds: float = 48.0,
) -> Path:
    """Build a seamless long-form (35-50 min) ambient stereo M4A track fast via crossfaded loop tiling."""
    out_m4a.parent.mkdir(parents=True, exist_ok=True)
    target_dur = max(6.0, float(duration_seconds))
    base_tile = min(max(12.0, float(tile_seconds)), max(12.0, target_dur))
    xfade_sec = min(3.0, base_tile * 0.15)
    raw_tile_wav = out_m4a.parent / f"{out_m4a.stem}_raw_tile.wav"
    seamless_tile_wav = out_m4a.parent / f"{out_m4a.stem}_loop_tile.wav"

    generate_nature_soundscape(
        raw_tile_wav,
        base_tile + xfade_sec,
        mood=mood,
        include_hook_swell=False,
        loop_snappy=False,
        music_dir=music_dir,
        format_type="documentary",
        seed_key=seed_key,
    )

    # Crossfade the tail overlap back into the head so looping produces zero clicks or audible seams
    with wave.open(str(raw_tile_wav), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    frames = pcm.reshape(-1, n_ch)
    xf_n = min(int(sr * xfade_sec), max(1, len(frames) // 4))
    body_n = max(xf_n + 1, len(frames) - xf_n)
    body = frames[:body_n].copy()
    tail = frames[body_n : body_n + xf_n]
    if len(tail) == xf_n:
        ramp = np.linspace(0.0, 1.0, xf_n, dtype=np.float32)[:, None]
        body[:xf_n] = (body[:xf_n] * ramp) + (tail * (1.0 - ramp))

    # Normalize gently for comfortable sleep/study playback (~-16 LUFS equivalent RMS)
    peak = float(np.max(np.abs(body))) or 1.0
    body = np.clip((body / peak) * 0.56, -1.0, 1.0)
    out_pcm = (body * 32767.0).astype(np.int16)
    with wave.open(str(seamless_tile_wav), "wb") as wf:
        wf.setnchannels(n_ch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(out_pcm.tobytes())

    fade_in = min(3.0, target_dur * 0.12)
    fade_out = min(4.0, target_dur * 0.15)
    fade_out_start = max(0.0, target_dur - fade_out)

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-stream_loop",
            "-1",
            "-i",
            str(seamless_tile_wav),
            "-t",
            f"{target_dur:.3f}",
            "-af",
            f"afade=t=in:st=0:d={fade_in:.2f},afade=t=out:st={fade_out_start:.2f}:d={fade_out:.2f},alimiter=limit=0.92",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "44100",
            "-ac",
            "2",
            str(out_m4a),
        ],
        check=True,
        timeout=300,
    )
    return out_m4a
