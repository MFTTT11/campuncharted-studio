"""Pure-FFmpeg low-RAM cinematic renderer for 9:16 Shorts and 16:9 Documentaries."""

from __future__ import annotations

import json
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageStat

from .config import DOC_HEIGHT, DOC_WIDTH, SHORTS_HEIGHT, SHORTS_WIDTH, VIDEO_FPS
from .media_engine import MediaAsset
from .subtitle_engine import detect_custom_fonts_dir


@dataclass(frozen=True)
class VisualCut:
    index: int
    asset: MediaAsset
    source_start: float
    duration: float
    motion_mode: int
    punch_zoom: bool = False
    chapter_index: int | None = None
    transition_after: str = "fade"
    transition_duration: float = 0.5
    mean_luminance: float | None = None
    prebuilt: bool = False


# 5 mood-specific cinematic FFmpeg colorbalance + eq palettes (100% free, pure FFmpeg)
MOOD_COLOR_GRADES: dict[str, dict[str, float]] = {
    "ALPINE_WIND": {
        "contrast": 1.08,
        "saturation": 1.14,
        "rs": -0.03, "gs": 0.01, "bs": 0.05,
        "rm": -0.01, "gm": 0.00, "bm": 0.02,
        "rh": 0.03, "gh": 0.01, "bh": -0.01,
    },
    "FOREST_RAIN": {
        "contrast": 1.07,
        "saturation": 1.16,
        "rs": -0.03, "gs": 0.04, "bs": 0.03,
        "rm": -0.01, "gm": 0.02, "bm": 0.00,
        "rh": 0.02, "gh": 0.02, "bh": -0.01,
    },
    "CAMPFIRE_NIGHT": {
        "contrast": 1.10,
        "saturation": 1.18,
        "rs": -0.01, "gs": 0.00, "bs": 0.04,
        "rm": 0.05, "gm": 0.02, "bm": -0.04,
        "rh": 0.07, "gh": 0.03, "bh": -0.05,
    },
    "CANYON_BREEZE": {
        "contrast": 1.09,
        "saturation": 1.18,
        "rs": 0.03, "gs": 0.01, "bs": -0.02,
        "rm": 0.05, "gm": 0.02, "bm": -0.03,
        "rh": 0.06, "gh": 0.02, "bh": -0.04,
    },
    "EPIC_DISCOVERY": {
        "contrast": 1.09,
        "saturation": 1.17,
        "rs": -0.03, "gs": 0.01, "bs": 0.05,
        "rm": 0.02, "gm": 0.01, "bm": -0.01,
        "rh": 0.05, "gh": 0.02, "bh": -0.03,
    },
}


def build_clip_grade_filter(
    mood: str = "EPIC_DISCOVERY",
    *,
    mean_luminance: float | None = None,
) -> str:
    """Build an FFmpeg cinema grading filter with luminance-adaptive exposure/gamma, mood colorbalance, and crisp unsharp."""
    key = str(mood or "EPIC_DISCOVERY").strip().upper()
    palette = MOOD_COLOR_GRADES.get(key, MOOD_COLOR_GRADES["EPIC_DISCOVERY"])

    # Automatic clip-luminance exposure & gamma balance so dark clips lift cleanly and snowy/sky highlights stay rich
    brightness = 0.010
    gamma = 1.000
    if mean_luminance is not None:
        lum = float(mean_luminance)
        if lum < 95.0:
            deficit = max(0.0, 95.0 - lum)
            gamma = min(1.26, 1.0 + deficit / 220.0)
            brightness = min(0.060, 0.010 + deficit / 1400.0)
        elif lum > 145.0:
            excess = max(0.0, lum - 145.0)
            gamma = max(0.84, 1.0 - excess / 360.0)
            brightness = max(-0.050, 0.005 - excess / 1600.0)

    return (
        f"eq=contrast={palette['contrast']:.3f}:saturation={palette['saturation']:.3f}"
        f":brightness={brightness:.3f}:gamma={gamma:.3f},"
        f"colorbalance="
        f"rs={palette['rs']:.3f}:gs={palette['gs']:.3f}:bs={palette['bs']:.3f}:"
        f"rm={palette['rm']:.3f}:gm={palette['gm']:.3f}:bm={palette['bm']:.3f}:"
        f"rh={palette['rh']:.3f}:gh={palette['gh']:.3f}:bh={palette['bh']:.3f},"
        f"unsharp=5:5:0.35:3:3:0.0,setsar=1"
    )


def _escape_ffmpeg_filter_path(path: Path) -> str:
    raw = str(path.resolve()).replace("\\", "/")
    return raw.replace(":", r"\:").replace("'", r"\'")


def create_gradient_scrim(
    out_png: Path,
    *,
    width: int,
    height: int,
    top_ratio: float = 0.14,
    top_alpha: int = 105,
    bottom_ratio: float = 0.38,
    bottom_alpha: int = 160,
    vignette_strength: float = 0.28,
) -> Path:
    """Create a smooth transparent PNG readability gradient + soft radial cinematic corner vignette (zero extra FFmpeg cost)."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    w = max(2, int(width))
    h = max(2, int(height))

    y_coords = np.arange(h, dtype=np.float32)
    v_alpha = np.zeros(h, dtype=np.float32)

    top_px = int(h * top_ratio)
    if top_px > 0:
        top_mask = y_coords < top_px
        frac = 1.0 - (y_coords[top_mask] / float(top_px))
        v_alpha[top_mask] = np.maximum(v_alpha[top_mask], float(top_alpha) * (frac**1.6))

    bot_start = int(h * (1.0 - bottom_ratio))
    if h > bot_start:
        bot_mask = y_coords >= bot_start
        frac = (y_coords[bot_mask] - float(bot_start)) / float(h - bot_start)
        v_alpha[bot_mask] = np.maximum(v_alpha[bot_mask], float(bottom_alpha) * (frac**1.45))

    alpha_2d = np.broadcast_to(v_alpha[:, None] / 255.0, (h, w)).copy()

    vig = max(0.0, min(0.85, float(vignette_strength)))
    if vig > 0.0:
        nx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        ny = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        radius = np.sqrt(nx * nx + ny * ny)
        # Keep center completely crystal-clear (radius <= 0.72); feather softly into all four corners
        vig_t = np.clip((radius - 0.72) / (1.41421356 - 0.72), 0.0, 1.0) ** 1.8
        vig_alpha = vig_t * vig
        alpha_2d = 1.0 - (1.0 - alpha_2d) * (1.0 - vig_alpha)

    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = 6
    rgba[..., 1] = 9
    rgba[..., 2] = 14
    rgba[..., 3] = np.clip(np.rint(alpha_2d * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(rgba, mode="RGBA").save(out_png, "PNG")
    return out_png


def _probe_frame_metrics(
    mp4_path: Path,
    timestamp: float,
    out_png: Path,
    *,
    resize: tuple[int, int] | None = None,
) -> tuple[float, float, float] | None:
    """Extract one frame via FFmpeg and return (mean_luminance, stddev_contrast, mean_saturation)."""
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{max(0.0, timestamp):.3f}",
                "-i",
                str(mp4_path),
                "-frames:v",
                "1",
                str(out_png),
            ],
            check=True,
            timeout=25,
        )
        if not out_png.is_file():
            return None
        with Image.open(out_png) as raw:
            rgb = raw.convert("RGB")
            if resize:
                rgb = rgb.resize(resize, Image.Resampling.BILINEAR)
            hsv = rgb.convert("HSV")
            rgb_stat = ImageStat.Stat(rgb)
            hsv_stat = ImageStat.Stat(hsv)
            brightness = sum(rgb_stat.mean) / 3.0
            contrast = sum(rgb_stat.stddev) / 3.0
            saturation = hsv_stat.mean[1]
            return brightness, contrast, saturation
    except (OSError, subprocess.SubprocessError):
        return None


def _find_bright_start_offset_and_luminance(
    asset: MediaAsset,
    shot_dur: float,
    work_dir: Path | None,
    tag: str,
) -> tuple[float, float | None]:
    """Pick the brightest non-fade-in start offset inside a stock clip and return `(offset_sec, mean_luminance)`."""
    max_start = max(0.0, asset.duration - shot_dur - 0.15)
    default_start = min(max_start, min(1.5, round(asset.duration * 0.10, 2)) if asset.duration >= 8.0 else 0.25)
    if work_dir is None or asset.local_path is None or not asset.local_path.is_file() or max_start < 0.8:
        return round(max(0.0, default_start), 3), None

    probe_dir = work_dir / "cut_offsets"
    probe_dir.mkdir(parents=True, exist_ok=True)
    candidates = sorted({round(min(max_start, max(0.25, t)), 2) for t in (default_start, asset.duration * 0.28, asset.duration * 0.52)})
    best_ts = default_start
    best_lum: float | None = None
    best_score = float("-inf")
    for idx, ts in enumerate(candidates):
        metrics = _probe_frame_metrics(asset.local_path, ts, probe_dir / f"{tag}_{idx}.png", resize=(180, 180))
        if metrics is None:
            continue
        brightness, contrast, saturation = metrics
        dark_pen = (45.0 - brightness) * 2.2 if brightness < 45.0 else 0.0
        score = (contrast * 1.1) + (saturation * 0.5) + (brightness * 0.35) - dark_pen
        if score > best_score:
            best_score = score
            best_ts = ts
            best_lum = brightness
    return round(max(0.0, best_ts), 3), best_lum


def _find_bright_start_offset(
    asset: MediaAsset,
    shot_dur: float,
    work_dir: Path | None,
    tag: str,
) -> float:
    """Pick the brightest non-fade-in start offset inside a stock clip so cuts open vividly."""
    offset, _ = _find_bright_start_offset_and_luminance(asset, shot_dur, work_dir, tag)
    return offset


def rank_clips_for_hook(
    clips: list[MediaAsset],
    work_dir: Path,
    *,
    min_brightness: float = 14.0,
    min_keep: int = 2,
    prefer_portrait: bool = True,
) -> list[MediaAsset]:
    """Order clips brightest/sharpest first and drop pitch-black stock clips when enough visible clips exist."""
    playable = [c for c in clips if c.local_path and c.local_path.is_file() and c.duration > 0.5]
    if len(playable) <= 1:
        return playable

    probe_dir = work_dir / "hook_rank"
    probe_dir.mkdir(parents=True, exist_ok=True)
    scored: list[tuple[float, bool, MediaAsset]] = []
    for idx, asset in enumerate(playable):
        assert asset.local_path is not None
        sample_times = sorted(
            {
                round(min(max(0.25, asset.duration * 0.25), max(0.25, asset.duration - 0.25)), 2),
                round(min(max(0.25, asset.duration * 0.60), max(0.25, asset.duration - 0.25)), 2),
            }
        )
        samples: list[tuple[float, float, float]] = []
        for s_idx, ts in enumerate(sample_times):
            metrics = _probe_frame_metrics(
                asset.local_path,
                ts,
                probe_dir / f"c_{idx:02d}_{s_idx}.png",
                resize=(240, 240),
            )
            if metrics is not None:
                samples.append(metrics)

        if samples:
            brightness = sum(m[0] for m in samples) / len(samples)
            worst_brightness = min(m[0] for m in samples)
            contrast = sum(m[1] for m in samples) / len(samples)
            saturation = sum(m[2] for m in samples) / len(samples)
            # Strongly penalize murky dark clips (<55 mean brightness) from opening a Short!
            dark_penalty = (55.0 - brightness) * 2.5 if brightness < 55.0 else 0.0
            worst_dark_penalty = (20.0 - worst_brightness) * 3.0 if worst_brightness < 20.0 else 0.0
            blowout_penalty = (brightness - 215.0) * 1.5 if brightness > 215.0 else 0.0
            orientation_bonus = 25.0 if (asset.is_portrait == prefer_portrait) else 0.0
            score = (
                (contrast * 1.2)
                + (saturation * 0.8)
                + orientation_bonus
                - dark_penalty
                - worst_dark_penalty
                - blowout_penalty
            )
            is_usable = worst_brightness >= min_brightness and contrast >= 6.0
        else:
            score = -1000.0
            is_usable = False
        scored.append((score, is_usable, asset))

    scored.sort(key=lambda item: item[0], reverse=True)
    usable = [asset for _, ok, asset in scored if ok]
    if len(usable) >= min_keep:
        dropped = len(scored) - len(usable)
        if dropped > 0:
            print(
                f"[VIDEO] Filtered {dropped} near-black/flat stock clip(s); keeping {len(usable)} visible clips",
                flush=True,
            )
        return usable
    return [asset for _, _, asset in scored]


def plan_beat_synced_cuts(
    beat_clips: list[list[MediaAsset]],
    beat_specs: list[tuple[float, float, bool]],
    total_duration: float,
    *,
    work_dir: Path | None = None,
    max_shot_seconds: float = 2.15,
) -> list[VisualCut]:
    """Plan visual cuts strictly synced to each spoken beat's exact narration timeline with ZERO jump-cuts.

    Each tuple in `beat_specs` is `(start_sec, duration_sec, punch_zoom)`.
    A beat splits into multiple sub-cuts ONLY across genuinely distinct clips in that beat's bucket
    (never chopping the exact same clip back-to-back with a jarring jump-cut), and cross-beat
    transitions avoid repeating the immediately preceding clip whenever another clip exists.
    """
    flat_fallback = list(
        {
            c.asset_key: c
            for bucket in beat_clips
            for c in bucket
            if c.local_path and c.local_path.is_file() and c.duration > 0.5
        }.values()
    )
    if not flat_fallback:
        raise ValueError("No playable beat-synced local video clips available for rendering.")

    cuts: list[VisualCut] = []
    clip_cursors: dict[str, float] = {}
    cut_index = 0
    num_beats = len(beat_specs)

    for b_idx, (b_start, b_dur, b_punch) in enumerate(beat_specs):
        # Compute exact visual window for this beat up to the start of the next beat (or total_duration)
        if b_idx + 1 < num_beats:
            next_start = max(b_start + 0.6, beat_specs[b_idx + 1][0])
            window_dur = max(0.6, next_start - b_start)
        else:
            elapsed_so_far = sum(c.duration for c in cuts)
            window_dur = max(0.7, total_duration - elapsed_so_far)

        raw_bucket = beat_clips[b_idx] if b_idx < len(beat_clips) else []
        unique_bucket = list(
            {
                c.asset_key: c
                for c in raw_bucket
                if c.local_path and c.local_path.is_file() and c.duration > 0.5
            }.values()
        )
        if not unique_bucket:
            unique_bucket = [flat_fallback[b_idx % len(flat_fallback)]]

        # Cross-beat adjacency guard: never open a beat on the exact same clip that just ended
        if cuts and unique_bucket[0].asset_key == cuts[-1].asset.asset_key:
            if len(unique_bucket) >= 2:
                unique_bucket = unique_bucket[1:] + unique_bucket[:1]
            elif len(flat_fallback) >= 2:
                alt = next((c for c in flat_fallback if c.asset_key != cuts[-1].asset.asset_key), unique_bucket[0])
                unique_bucket = [alt]

        # Split ONLY across genuinely distinct clips — NEVER self-jump-cut a single clip!
        if len(unique_bucket) >= 2 and (
            (b_idx == 0 and window_dur >= 1.5) or window_dur > max_shot_seconds
        ):
            desired = 2 if b_idx == 0 else max(2, int(math.ceil(window_dur / max_shot_seconds)))
            sub_count = min(len(unique_bucket), desired)
        else:
            sub_count = 1

        sub_dur = window_dur / sub_count
        for sub_idx in range(sub_count):
            asset = unique_bucket[sub_idx]
            dur = round(window_dur - sub_dur * (sub_count - 1), 3) if sub_idx == sub_count - 1 else round(sub_dur, 3)
            dur = max(0.55, dur)

            if asset.asset_key not in clip_cursors:
                cursor, lum = _find_bright_start_offset_and_luminance(asset, dur, work_dir, f"b{b_idx:02d}_s{sub_idx}")
            else:
                cursor, lum = clip_cursors[asset.asset_key], None
            max_start = max(0.0, asset.duration - dur - 0.15)
            if cursor > max_start:
                cursor = (cursor * 0.43) % max(0.05, max_start) if max_start > 0.2 else 0.0
            clip_cursors[asset.asset_key] = cursor + dur + 1.25

            cuts.append(
                VisualCut(
                    index=cut_index,
                    asset=asset,
                    source_start=round(max(0.0, cursor), 3),
                    duration=dur,
                    motion_mode=cut_index % 6,
                    punch_zoom=bool((b_punch and sub_idx == 0) or cut_index == 0),
                    mean_luminance=lum,
                )
            )
            cut_index += 1

    # Absorb tiny float rounding drift on final cut so stitched video always covers total_duration
    if cuts:
        drift = total_duration - sum(c.duration for c in cuts)
        if abs(drift) > 0.01:
            last = cuts[-1]
            cuts[-1] = VisualCut(
                index=last.index,
                asset=last.asset,
                source_start=last.source_start,
                duration=max(0.6, round(last.duration + drift, 3)),
                motion_mode=last.motion_mode,
                punch_zoom=last.punch_zoom,
                chapter_index=last.chapter_index,
                transition_after=last.transition_after,
                transition_duration=last.transition_duration,
                mean_luminance=last.mean_luminance,
                prebuilt=last.prebuilt,
            )
    return cuts


def plan_chapter_synced_cuts(
    chapter_clips: list[list[MediaAsset]],
    chapter_specs: list[tuple[float, float]],
    total_duration: float,
    *,
    work_dir: Path | None = None,
    target_cut_seconds: float = 7.5,
    min_cut_seconds: float = 5.5,
    xfade_seconds: float = 0.5,
    chapter_xfade_seconds: float = 0.6,
    cold_open_seconds: float = 45.0,
    cold_open_cut_seconds: float = 3.8,
) -> list[VisualCut]:
    """Plan Documentary scenic cuts synced to chapters with fast Chapter-1 cold-open pacing & boundary fadeblacks.

    - Chapter 1's opening `cold_open_seconds` (45s) uses brisk `cold_open_cut_seconds` (3.8s) curiosity cuts,
      then settles into cinematic `target_cut_seconds` (6.5-8.5s) pacing for the rest of the film.
    - Chapter boundaries receive `chapter_xfade_seconds` (0.6s) `fadeblack` transitions while intra-chapter cuts
      use `xfade_seconds` (0.5s) `fade` dissolves, each compensated with exact segment overlap padding so
      every chapter enters on its exact narration timestamp and total duration matches `total_duration`.
    """
    flat_fallback = list(
        {
            c.asset_key: c
            for bucket in chapter_clips
            for c in bucket
            if c.local_path and c.local_path.is_file() and c.duration > 0.5
        }.values()
    )
    if not flat_fallback:
        raise ValueError("No playable chapter-synced local video clips available for Documentary rendering.")

    def _split_window(dur_sec: float, target_sec: float, min_sec: float) -> list[float]:
        cnt = max(1, int(round(dur_sec / max(1.0, target_sec))))
        base = dur_sec / cnt
        if base < min_sec and cnt > 1:
            cnt = max(1, int(math.floor(dur_sec / max(1.0, min_sec))))
            base = dur_sec / cnt
        out: list[float] = []
        rem = dur_sec
        for i in range(cnt):
            v = rem if i == cnt - 1 else round(base, 3)
            v = max(1.2, v)
            rem = max(0.0, rem - v)
            out.append(v)
        return out

    visible_plan: list[tuple[int, MediaAsset, float]] = []
    num_chapters = len(chapter_specs)
    elapsed_visible = 0.0

    for ch_idx, (ch_start, ch_dur) in enumerate(chapter_specs):
        if ch_idx + 1 < num_chapters:
            next_start = max(ch_start + 1.5, chapter_specs[ch_idx + 1][0])
            window_dur = max(1.5, next_start - ch_start)
        else:
            window_dur = max(1.5, total_duration - elapsed_visible)

        raw_bucket = chapter_clips[ch_idx] if ch_idx < len(chapter_clips) else []
        bucket = list(
            {
                c.asset_key: c
                for c in raw_bucket
                if c.local_path and c.local_path.is_file() and c.duration > 0.5
            }.values()
        )
        if not bucket:
            bucket = [flat_fallback[ch_idx % len(flat_fallback)]]

        # Ensure Chapter ch_idx does not open on the exact same clip that closed Chapter ch_idx - 1
        if visible_plan and bucket[0].asset_key == visible_plan[-1][1].asset_key:
            if len(bucket) >= 2:
                bucket = bucket[1:] + bucket[:1]
            elif len(flat_fallback) >= 2:
                alt = next((c for c in flat_fallback if c.asset_key != visible_plan[-1][1].asset_key), bucket[0])
                bucket = [alt]

        # Chapter 1 Cold-Open acceleration: first 45s at brisk 3.8s montage pace, then 6.5-8.5s cinema tempo
        if (
            ch_idx == 0
            and cold_open_seconds > 0.0
            and cold_open_cut_seconds > 0.5
            and target_cut_seconds > cold_open_cut_seconds
            and window_dur >= cold_open_cut_seconds * 1.6
        ):
            cold_min = min(min_cut_seconds, max(2.2, cold_open_cut_seconds * 0.72))
            if window_dur <= cold_open_seconds + max(3.5, min_cut_seconds * 0.65):
                vis_durs = _split_window(window_dur, cold_open_cut_seconds, cold_min)
            else:
                cold_part = _split_window(cold_open_seconds, cold_open_cut_seconds, cold_min)
                body_part = _split_window(window_dur - cold_open_seconds, target_cut_seconds, min_cut_seconds)
                vis_durs = cold_part + body_part
        else:
            vis_durs = _split_window(window_dur, target_cut_seconds, min_cut_seconds)

        for s_idx, vis_dur in enumerate(vis_durs):
            asset = bucket[s_idx % len(bucket)]
            visible_plan.append((ch_idx, asset, vis_dur))
        elapsed_visible += window_dur

    # Absorb any tiny float rounding drift on the final cut's visible duration
    if visible_plan:
        drift = total_duration - sum(v for _, _, v in visible_plan)
        if abs(drift) > 0.01:
            ch_i, a_last, v_last = visible_plan[-1]
            visible_plan[-1] = (ch_i, a_last, max(1.2, round(v_last + drift, 3)))

    fade_pad = max(0.0, float(xfade_seconds))
    chapter_fade_pad = max(0.0, float(chapter_xfade_seconds)) if fade_pad > 0.01 else 0.0
    clip_cursors: dict[str, float] = {}
    clip_lums: dict[str, float | None] = {}
    cuts: list[VisualCut] = []
    total_cuts = len(visible_plan)

    for cut_idx, (ch_idx, asset, vis_dur) in enumerate(visible_plan):
        if cut_idx < total_cuts - 1:
            next_ch_idx = visible_plan[cut_idx + 1][0]
            if next_ch_idx != ch_idx:
                trans_name = "fadeblack"
                trans_dur = chapter_fade_pad
            else:
                trans_name = "fade"
                trans_dur = fade_pad
        else:
            trans_name = "fade"
            trans_dur = 0.0

        # Add exact transition overlap pad so xfade total duration & chapter boundaries stay millisecond-accurate!
        seg_dur = round(vis_dur + trans_dur, 3)
        if asset.asset_key not in clip_cursors:
            cursor, lum = _find_bright_start_offset_and_luminance(asset, seg_dur, work_dir, f"ch{ch_idx:02d}_c{cut_idx:03d}")
            clip_lums[asset.asset_key] = lum
        else:
            cursor = clip_cursors[asset.asset_key]
            lum = clip_lums.get(asset.asset_key)
        max_start = max(0.0, asset.duration - seg_dur - 0.15)
        if cursor > max_start:
            cursor = (cursor * 0.41) % max(0.05, max_start) if max_start > 0.2 else 0.0
        clip_cursors[asset.asset_key] = cursor + seg_dur + 0.85

        cuts.append(
            VisualCut(
                index=cut_idx,
                asset=asset,
                source_start=round(max(0.0, cursor), 3),
                duration=seg_dur,
                motion_mode=cut_idx % 6,
                punch_zoom=False,
                chapter_index=ch_idx,
                transition_after=trans_name,
                transition_duration=trans_dur,
                mean_luminance=lum,
            )
        )
    return cuts


def plan_visual_cuts(
    clips: list[MediaAsset],
    total_duration: float,
    *,
    target_cut_seconds: float = 3.1,
    min_cut_seconds: float = 2.4,
    front_loaded_hook: bool = False,
) -> list[VisualCut]:
    """Build a dynamic cut schedule rotating across distinct clips with non-overlapping sub-ranges.

    When `front_loaded_hook=True` (Shorts), the opening ~6 seconds use rapid 1.7s snap-cuts
    to freeze mobile scrollers before settling into brisk ~2.4s escalation cuts.
    """
    playable = [c for c in clips if c.local_path and c.local_path.is_file() and c.duration > 0.5]
    if not playable:
        raise ValueError("No playable local video clips available for rendering.")

    durations: list[float] = []
    if front_loaded_hook and total_duration > 6.5:
        elapsed = 0.0
        # 3 rapid 1.75s scroll-stopping cuts across the opening ~5.25s hook window
        while elapsed < 5.2 and (total_duration - elapsed) > 3.2:
            durations.append(1.75)
            elapsed += 1.75
        tail = max(0.8, total_duration - elapsed)
        body_cuts = max(1, int(round(tail / target_cut_seconds)))
        body_dur = tail / body_cuts
        if body_dur < min_cut_seconds and body_cuts > 1:
            body_cuts = max(1, int(math.floor(tail / min_cut_seconds)))
            body_dur = tail / body_cuts
        for i in range(body_cuts):
            durations.append(round(body_dur, 3))
        # Absorb rounding drift on the final cut
        drift = total_duration - sum(durations)
        durations[-1] = max(0.8, round(durations[-1] + drift, 3))
    else:
        cut_count = max(1, int(round(total_duration / target_cut_seconds)))
        base_dur = total_duration / cut_count
        if base_dur < min_cut_seconds and cut_count > 1:
            cut_count = max(1, int(math.floor(total_duration / min_cut_seconds)))
            base_dur = total_duration / cut_count
        remaining = total_duration
        for idx in range(cut_count):
            dur = remaining if idx == cut_count - 1 else round(base_dur, 3)
            dur = max(0.8, dur)
            remaining = max(0.0, remaining - dur)
            durations.append(dur)

    # Skip common 0.5-1.5s fade-from-black intros on long stock clips while keeping short clips untouched
    clip_cursors: dict[str, float] = {
        c.asset_key: (min(1.5, round(c.duration * 0.10, 2)) if c.duration >= 8.0 else 0.25)
        for c in playable
    }
    cuts: list[VisualCut] = []

    for idx, dur in enumerate(durations):
        asset = playable[idx % len(playable)]
        cursor = clip_cursors[asset.asset_key]
        max_start = max(0.0, asset.duration - dur - 0.15)
        if cursor > max_start:
            # Wrap cleanly to a distinct offset if this clip is reused on a later pass
            cursor = (cursor * 0.37) % max(0.05, max_start) if max_start > 0.2 else 0.0
        clip_cursors[asset.asset_key] = cursor + dur + 0.35

        cuts.append(
            VisualCut(
                index=idx,
                asset=asset,
                source_start=round(max(0.0, cursor), 3),
                duration=round(dur, 3),
                motion_mode=idx % 6,
                punch_zoom=bool(front_loaded_hook and idx == 0),
            )
        )
    return cuts


def build_camera_motion_filter(
    cut: VisualCut,
    *,
    width: int,
    height: int,
    fps: int = VIDEO_FPS,
    grade_filter: str = "",
) -> str:
    """Build sinusoidal ease-in/ease-out pan/tilt or controlled slow zoom-in (1.00->1.07) FFmpeg filter chain."""
    dur = max(0.5, float(cut.duration))
    total_frames = max(1, int(round(dur * fps)))
    grade_suffix = f",{grade_filter}" if grade_filter else ""

    if cut.punch_zoom:
        # Smooth sinusoidal punch zoom-in (1.00x -> 1.13x) on hook & climax payoff cuts
        ease_on = f"(0.5-0.5*cos(PI*min(1,on/{total_frames})))"
        return (
            f"fps={fps},"
            f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=fast_bilinear,"
            f"crop={width}:{height},"
            f"zoompan=z='1+0.13*{ease_on}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={width}x{height}:fps={fps}"
            f"{grade_suffix},format=yuv420p"
        )

    mode = int(cut.motion_mode) % 6
    if mode in (2, 5):
        # Controlled cinematic slow zoom-in (1.00x -> 1.07x) with sinusoidal ease-in/ease-out
        ease_on = f"(0.5-0.5*cos(PI*min(1,on/{total_frames})))"
        z_expr = f"1+0.07*{ease_on}"
        if mode == 2:
            x_expr = "iw/2-(iw/zoom/2)"
            y_expr = "ih/2-(ih/zoom/2)"
        else:
            # Gentle horizontal drift as the camera glides inward (strictly bounded within frame)
            x_expr = f"max(0,min(iw-iw/zoom,(iw-iw/zoom)*(0.35+0.30*{ease_on})))"
            y_expr = "ih/2-(ih/zoom/2)"
        return (
            f"fps={fps},"
            f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=fast_bilinear,"
            f"crop={width}:{height},"
            f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d=1:s={width}x{height}:fps={fps}"
            f"{grade_suffix},format=yuv420p"
        )

    # Sinusoidal ease-in/ease-out crop panning/tilting over 10% overscan canvas (ultra-fast & silky)
    overscan = 1.10
    ow = int(math.ceil((width * overscan) / 2.0) * 2)
    oh = int(math.ceil((height * overscan) / 2.0) * 2)
    ease_t = f"(0.5-0.5*cos(PI*min(1\\,max(0\\,t/{dur:.3f}))))"
    if mode == 0:
        x_expr = f"(iw-{width})*{ease_t}"
        y_expr = f"(ih-{height})/2"
    elif mode == 1:
        x_expr = f"(iw-{width})*(1-{ease_t})"
        y_expr = f"(ih-{height})/2"
    elif mode == 3:
        x_expr = f"(iw-{width})/2"
        y_expr = f"(ih-{height})*{ease_t}"
    else:
        x_expr = f"(iw-{width})/2"
        y_expr = f"(ih-{height})*(1-{ease_t})"

    return (
        f"fps={fps},"
        f"scale={ow}:{oh}:force_original_aspect_ratio=increase:flags=fast_bilinear,"
        f"crop={width}:{height}:x='{x_expr}':y='{y_expr}'"
        f"{grade_suffix},format=yuv420p"
    )


def _render_single_cut(
    cut: VisualCut,
    out_mp4: Path,
    *,
    width: int,
    height: int,
    fps: int = VIDEO_FPS,
    mood: str = "EPIC_DISCOVERY",
) -> Path:
    """Normalize, mood-grade with auto exposure balance, and animate one visual cut with FFmpeg."""
    assert cut.asset.local_path is not None
    src = cut.asset.local_path
    dur = max(0.5, cut.duration)
    is_target_portrait = height > width

    # Pre-rendered editorial graphics clips (maps, archival Ken Burns) skip re-zooming & re-grading
    if cut.prebuilt:
        need_loop = cut.asset.duration < (cut.source_start + dur + 0.1)
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        if need_loop:
            cmd.extend(["-stream_loop", "-1", "-i", str(src), "-t", f"{dur:.3f}"])
        else:
            cmd.extend(["-ss", f"{cut.source_start:.3f}", "-i", str(src), "-t", f"{dur:.3f}"])
        vf = (
            f"fps={fps},"
            f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={width}:{height},setsar=1,format=yuv420p"
        )
        cmd.extend(
            [
                "-vf",
                vf,
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "18",
                "-r",
                str(fps),
                str(out_mp4),
            ]
        )
        subprocess.run(cmd, check=True, timeout=180)
        return out_mp4

    mean_lum = cut.mean_luminance
    if mean_lum is None and src.is_file():
        probe_png = out_mp4.with_suffix(".lum.png")
        sample_ts = min(max(0.15, cut.source_start + min(0.8, dur * 0.35)), max(0.15, cut.asset.duration - 0.15))
        metrics = _probe_frame_metrics(src, sample_ts, probe_png, resize=(96, 96))
        if metrics is not None:
            mean_lum = metrics[0]
        probe_png.unlink(missing_ok=True)

    grade = build_clip_grade_filter(mood=mood, mean_luminance=mean_lum)
    need_loop = cut.asset.duration < (cut.source_start + dur + 0.25)

    # Determine whether to full-bleed animate or use tasteful blurred ambient fill (for low-res landscape in 9:16)
    use_blurred_frame = (
        is_target_portrait
        and not cut.asset.is_portrait
        and cut.asset.width < 2160
    )

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if need_loop:
        safe_loop_start = min(cut.source_start, max(0.0, cut.asset.duration - 1.0))
        cmd.extend(["-stream_loop", "-1", "-i", str(src)])
        if safe_loop_start > 0.05:
            cmd.extend(["-ss", f"{safe_loop_start:.3f}"])
        cmd.extend(["-t", f"{dur:.3f}"])
    else:
        cmd.extend(["-ss", f"{cut.source_start:.3f}", "-i", str(src), "-t", f"{dur:.3f}"])

    if use_blurred_frame:
        # Tasteful ambient blurred fill + sharp centered foreground lifted above Shorts subtitles
        fg_y = max(120, int((height - int(width * cut.asset.height / max(1, cut.asset.width))) * 0.38))
        filter_complex = (
            f"[0:v]fps={fps},split=2[bg_src][fg_src];"
            f"[bg_src]scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},boxblur=24:4,eq=brightness=-0.10:saturation=1.15[bg];"
            f"[fg_src]scale={width}:-2:flags=fast_bilinear,{grade}[fg];"
            f"[bg][fg]overlay=(W-w)/2:{fg_y}:shortest=1,format=yuv420p[vout]"
        )
        cmd.extend(["-filter_complex", filter_complex, "-map", "[vout]"])
    else:
        vf = build_camera_motion_filter(cut, width=width, height=height, fps=fps, grade_filter=grade)
        cmd.extend(["-vf", vf])

    cmd.extend(
        [
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "18",
            "-r",
            str(fps),
            str(out_mp4),
        ]
    )
    subprocess.run(cmd, check=True, timeout=180)
    return out_mp4


def _concat_segments(segments: list[Path], out_mp4: Path, work_dir: Path) -> Path:
    concat_file = work_dir / f"{out_mp4.stem}_concat.txt"
    concat_file.write_text("\n".join(f"file '{p.resolve()}'" for p in segments) + "\n", encoding="utf-8")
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
            str(concat_file),
            "-c",
            "copy",
            str(out_mp4),
        ],
        check=True,
        timeout=180,
    )
    return out_mp4


def _probe_segment_duration(path: Path) -> float:
    """Return actual encoded duration of a video segment via ffprobe for exact xfade offsets."""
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
        timeout=20,
        check=True,
    )
    return max(0.25, float(proc.stdout.strip()))


def _xfade_batch(
    seg_paths: list[Path],
    out_mp4: Path,
    *,
    xfade_seconds: float = 0.5,
    transitions: list[tuple[str, float]] | None = None,
    fps: int = VIDEO_FPS,
) -> Path:
    """Join up to ~8 normalized video segments with per-boundary FFmpeg xfade transitions using probed exact durations."""
    if len(seg_paths) == 1:
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(seg_paths[0]), "-c", "copy", str(out_mp4)],
            check=True,
            timeout=120,
        )
        return out_mp4

    durations = [_probe_segment_duration(p) for p in seg_paths]
    tb = int(fps) * 1000
    cmd: list[str] = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for p in seg_paths:
        cmd.extend(["-i", str(p)])

    filter_parts: list[str] = []
    for idx in range(len(seg_paths)):
        filter_parts.append(f"[{idx}:v]fps={fps},settb=1/{tb},setpts=PTS-STARTPTS,format=yuv420p[v{idx}]")

    running_dur = durations[0]
    prev_label = "[v0]"
    for idx in range(1, len(seg_paths)):
        if transitions is not None and idx - 1 < len(transitions):
            t_name, t_dur = transitions[idx - 1]
        else:
            t_name, t_dur = "fade", float(xfade_seconds)
        fade = min(max(0.05, float(t_dur)), max(0.05, durations[idx - 1] * 0.4), max(0.05, durations[idx] * 0.4))
        offset = max(0.0, running_dur - fade)
        next_label = f"[x{idx}]"
        filter_parts.append(
            f"{prev_label}[v{idx}]xfade=transition={t_name}:duration={fade:.3f}:offset={offset:.3f}{next_label}"
        )
        running_dur = offset + durations[idx]
        prev_label = next_label

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            prev_label,
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "17",
            "-r",
            str(fps),
            "-video_track_timescale",
            str(tb),
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ]
    )
    subprocess.run(cmd, check=True, timeout=600)
    return out_mp4


def _concat_segments_xfade(
    segments: list[Path],
    out_mp4: Path,
    work_dir: Path,
    *,
    xfade_seconds: float = 0.5,
    transitions: list[tuple[str, float]] | None = None,
    fps: int = VIDEO_FPS,
    batch_size: int = 8,
) -> Path:
    """Join arbitrarily many Documentary segments with per-boundary crossfades in RAM-safe batches (<=8 decoders)."""
    if not segments:
        raise ValueError("No video segments provided for xfade stitching.")
    if len(segments) == 1:
        return _concat_segments(segments, out_mp4, work_dir)

    if transitions is not None and len(transitions) == len(segments) - 1:
        current_trans = [(str(name or "fade"), max(0.0, float(dur))) for name, dur in transitions]
    else:
        current_trans = [("fade", max(0.0, float(xfade_seconds))) for _ in range(len(segments) - 1)]

    if all(dur <= 0.01 for _, dur in current_trans):
        return _concat_segments(segments, out_mp4, work_dir)

    xfade_dir = work_dir / "xfade_batches"
    xfade_dir.mkdir(parents=True, exist_ok=True)
    current = list(segments)
    level = 0
    step = max(2, int(batch_size))

    while len(current) > step:
        next_level: list[Path] = []
        next_trans: list[tuple[str, float]] = []
        total_curr = len(current)
        for b_idx in range(0, total_curr, step):
            chunk = current[b_idx : b_idx + step]
            chunk_len = len(chunk)
            if chunk_len == 1:
                next_level.append(chunk[0])
            else:
                chunk_trans = current_trans[b_idx : b_idx + chunk_len - 1]
                batch_out = xfade_dir / f"xf_l{level}_b{b_idx // step:02d}.mp4"
                _xfade_batch(chunk, batch_out, xfade_seconds=xfade_seconds, transitions=chunk_trans, fps=fps)
                next_level.append(batch_out)
            # Preserve the exact transition between this chunk and the next chunk across tree levels!
            boundary_idx = b_idx + chunk_len - 1
            if boundary_idx < total_curr - 1:
                next_trans.append(current_trans[boundary_idx])
        current = next_level
        current_trans = next_trans
        level += 1

    return _xfade_batch(current, out_mp4, xfade_seconds=xfade_seconds, transitions=current_trans, fps=fps)


def compute_progress_bar_geometry(width: int, height: int) -> tuple[int, int, int, int]:
    """Return YouTube Shorts safe-zone progress bar rectangle `(x, y, bar_w, bar_h)`.

    Placed at y=7.5% of frame height (144px on 1080x1920) with 6% horizontal safe margins so
    mobile phone notches, Dynamic Island, rounded corners, and Shorts top UI chrome never clip it.
    """
    bar_w = max(40, int(round(int(width) * 0.88)) & ~1)
    bar_h = max(6, int(round(int(height) * 0.0052)) & ~1)
    bar_x = (int(width) - bar_w) // 2
    bar_y = max(12, int(round(int(height) * 0.075)))
    return bar_x, bar_y, bar_w, bar_h


def inject_editorial_cuts_into_documentary(
    cuts: list[VisualCut],
    *,
    map_asset: MediaAsset | None = None,
    archival_assets: dict[int, MediaAsset] | None = None,
    target_map_time: float = 52.0,
) -> list[VisualCut]:
    """Inject a 4.5-5.5s GPS map zoom-in (0:45-1:05 band) and up to 3 archival Ken Burns clips while preserving exact timing."""
    if not cuts:
        return cuts

    working = list(cuts)
    has_xfade = any(item.transition_duration > 0.01 for item in working)

    def _replace_or_split(cut_pos: int, asset: MediaAsset, target_vis: float) -> None:
        c = working[cut_pos]
        vis = max(1.2, c.duration - c.transition_duration)
        # If cut is substantially longer than target_vis, split cleanly within the same chapter
        if vis >= target_vis + 2.5:
            intra_fade = 0.5 if has_xfade else 0.0
            first_cut = VisualCut(
                index=0,
                asset=asset,
                source_start=0.0,
                duration=round(target_vis + intra_fade, 3),
                motion_mode=c.motion_mode,
                punch_zoom=False,
                chapter_index=c.chapter_index,
                transition_after="fade",
                transition_duration=intra_fade,
                mean_luminance=None,
                prebuilt=True,
            )
            rem_vis = max(1.2, vis - target_vis)
            second_cut = VisualCut(
                index=0,
                asset=c.asset,
                source_start=c.source_start,
                duration=round(rem_vis + c.transition_duration, 3),
                motion_mode=(c.motion_mode + 1) % 6,
                punch_zoom=False,
                chapter_index=c.chapter_index,
                transition_after=c.transition_after,
                transition_duration=c.transition_duration,
                mean_luminance=c.mean_luminance,
                prebuilt=c.prebuilt,
            )
            working[cut_pos : cut_pos + 1] = [first_cut, second_cut]
        else:
            working[cut_pos] = VisualCut(
                index=0,
                asset=asset,
                source_start=0.0,
                duration=c.duration,
                motion_mode=c.motion_mode,
                punch_zoom=False,
                chapter_index=c.chapter_index,
                transition_after=c.transition_after,
                transition_duration=c.transition_duration,
                mean_luminance=None,
                prebuilt=True,
            )

    # 1. Place GPS map zoom-in clip right in the 0:45-1:05 band (end of Ch 1 / start of Ch 2)
    if map_asset is not None and map_asset.local_path and map_asset.local_path.is_file():
        t_cursor = 0.0
        best_idx = 0
        best_dist = float("inf")
        for idx, c in enumerate(working):
            vis = max(0.5, c.duration - c.transition_duration)
            mid = t_cursor + vis * 0.5
            # Slight preference for cuts opening inside [45s, 65s]
            in_band_bonus = -8.0 if (44.0 <= t_cursor <= 66.0) else 0.0
            dist = abs(mid - float(target_map_time)) + in_band_bonus
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
            t_cursor += vis
        target_map_vis = max(4.5, min(5.5, map_asset.duration - 0.5)) if map_asset.duration >= 5.0 else 5.0
        _replace_or_split(best_idx, map_asset, target_map_vis)

    # 2. Sprinkle archival Ken Burns photographs across strategic chapters (never overwriting map cut or chapter opener)
    for ch_idx, photo_asset in sorted((archival_assets or {}).items()):
        if photo_asset is None or not photo_asset.local_path or not photo_asset.local_path.is_file():
            continue
        ch_positions = [i for i, c in enumerate(working) if c.chapter_index == ch_idx and not c.prebuilt]
        if not ch_positions:
            continue
        # Prefer middle cut of the chapter so it clears the opening 0.35-4.75s lower-third chapter card
        pick_pos = ch_positions[min(len(ch_positions) - 1, max(1 if len(ch_positions) >= 2 else 0, len(ch_positions) // 2))]
        target_photo_vis = max(5.5, min(6.5, photo_asset.duration - 0.5)) if photo_asset.duration >= 6.0 else 6.0
        _replace_or_split(pick_pos, photo_asset, target_photo_vis)

    # Re-index sequentially
    return [
        VisualCut(
            index=new_idx,
            asset=c.asset,
            source_start=c.source_start,
            duration=c.duration,
            motion_mode=c.motion_mode,
            punch_zoom=c.punch_zoom,
            chapter_index=c.chapter_index,
            transition_after=c.transition_after,
            transition_duration=c.transition_duration,
            mean_luminance=c.mean_luminance,
            prebuilt=c.prebuilt,
        )
        for new_idx, c in enumerate(working)
    ]


def inject_map_anchor_into_short_cuts(
    cuts: list[VisualCut],
    beat_specs: list[tuple[float, float, bool]] | None,
    *,
    target_beat: int,
    map_asset: MediaAsset,
    anchor_duration: float = 2.0,
) -> list[VisualCut]:
    """Insert a 1.8-2.2s prebuilt vertical map anchor on the beat mentioning the location in a Short."""
    if not cuts or not map_asset.local_path or not map_asset.local_path.is_file():
        return cuts

    working = list(cuts)
    clamped_anchor = max(1.8, min(2.2, float(anchor_duration)))

    target_time = 0.0
    if beat_specs:
        safe_beat = max(0, min(len(beat_specs) - 1, int(target_beat)))
        target_time = float(beat_specs[safe_beat][0])
    elif len(working) >= 2:
        target_time = working[0].duration

    t_cursor = 0.0
    pick_idx = min(1, len(working) - 1)
    for idx, c in enumerate(working):
        if t_cursor <= target_time < (t_cursor + c.duration) or abs(t_cursor - target_time) < 0.15:
            pick_idx = idx
            break
        t_cursor += c.duration

    c = working[pick_idx]
    if c.duration >= clamped_anchor + 0.75:
        map_cut = VisualCut(
            index=0,
            asset=map_asset,
            source_start=0.0,
            duration=round(clamped_anchor, 3),
            motion_mode=c.motion_mode,
            punch_zoom=False,
            prebuilt=True,
        )
        rem_cut = VisualCut(
            index=0,
            asset=c.asset,
            source_start=c.source_start,
            duration=round(c.duration - clamped_anchor, 3),
            motion_mode=(c.motion_mode + 1) % 6,
            punch_zoom=False,
            mean_luminance=c.mean_luminance,
            prebuilt=c.prebuilt,
        )
        working[pick_idx : pick_idx + 1] = [map_cut, rem_cut]
    else:
        working[pick_idx] = VisualCut(
            index=0,
            asset=map_asset,
            source_start=0.0,
            duration=c.duration,
            motion_mode=c.motion_mode,
            punch_zoom=False,
            prebuilt=True,
        )

    return [
        VisualCut(
            index=new_idx,
            asset=item.asset,
            source_start=item.source_start,
            duration=item.duration,
            motion_mode=item.motion_mode,
            punch_zoom=item.punch_zoom,
            chapter_index=item.chapter_index,
            transition_after=item.transition_after,
            transition_duration=item.transition_duration,
            mean_luminance=item.mean_luminance,
            prebuilt=item.prebuilt,
        )
        for new_idx, item in enumerate(working)
    ]


def _finalize_master(
    stitched_video: Path,
    mixed_audio_m4a: Path,
    scrim_png: Path,
    ass_path: Path | None,
    out_mp4: Path,
    *,
    total_duration: float,
    crf: int = 20,
    preset: str = "medium",
    show_progress_bar: bool = False,
    progress_color: str = "0xFFD43B",
    width: int = SHORTS_WIDTH,
    height: int | None = None,
    fonts_dir: Path | None = None,
    callout_overlays: list[tuple[Path, float, float, int, int]] | None = None,
) -> Path:
    """Apply scrim, burn ASS (with bundled fontsdir), optional timed callout cards with fade-in/out, progress bar & AAC audio."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    base_chain = "[0:v][1:v]overlay=0:0:shortest=1"
    if ass_path and ass_path.is_file():
        escaped = _escape_ffmpeg_filter_path(ass_path)
        active_fonts_dir = fonts_dir if (fonts_dir is not None and fonts_dir.is_dir()) else detect_custom_fonts_dir()
        if active_fonts_dir is not None and active_fonts_dir.is_dir():
            escaped_fonts = _escape_ffmpeg_filter_path(active_fonts_dir)
            base_chain += f",ass='{escaped}':fontsdir='{escaped_fonts}'"
        else:
            base_chain += f",ass='{escaped}'"

    cmd: list[str] = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(stitched_video),
        "-loop",
        "1",
        "-i",
        str(scrim_png),
        "-i",
        str(mixed_audio_m4a),
    ]

    valid_overlays = [
        (Path(p), max(0.0, float(s)), min(float(total_duration), float(e)), int(x), int(y))
        for p, s, e, x, y in (callout_overlays or [])
        if p and Path(p).is_file() and float(e) > float(s) + 0.35
    ]

    filter_parts: list[str] = [f"{base_chain}[vbase]"]
    cur_label = "[vbase]"
    next_in_idx = 3

    for ov_idx, (ov_png, ov_start, ov_end, ov_x, ov_y) in enumerate(valid_overlays):
        cmd.extend(["-loop", "1", "-t", f"{total_duration + 0.5:.3f}", "-i", str(ov_png)])
        fd = min(0.28, max(0.10, (ov_end - ov_start) * 0.22))
        fade_out_st = max(ov_start + fd, ov_end - fd)
        filter_parts.append(
            f"[{next_in_idx}:v]format=rgba,"
            f"fade=t=in:st={ov_start:.3f}:d={fd:.3f}:alpha=1,"
            f"fade=t=out:st={fade_out_st:.3f}:d={fd:.3f}:alpha=1[ov{ov_idx}]"
        )
        next_label = f"[vov{ov_idx}]"
        filter_parts.append(
            f"{cur_label}[ov{ov_idx}]overlay=x={ov_x}:y={ov_y}:"
            f"enable='between(t,{ov_start:.3f},{ov_end:.3f})':eof_action=pass{next_label}"
        )
        cur_label = next_label
        next_in_idx += 1

    if show_progress_bar and total_duration > 0.5:
        bar_dur = max(0.5, float(total_duration))
        eff_height = int(height) if height is not None else int(round(int(width) * 16.0 / 9.0))
        bar_x, bar_y, bar_w, bar_h = compute_progress_bar_geometry(int(width), eff_height)
        track_idx = next_in_idx
        fill_idx = next_in_idx + 1
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"color=c=black@0.48:s={bar_w}x{bar_h}:d={bar_dur + 0.5:.3f}:r={VIDEO_FPS},format=rgba",
                "-f",
                "lavfi",
                "-i",
                f"color=c={progress_color}:s={bar_w}x{bar_h}:d={bar_dur + 0.5:.3f}:r={VIDEO_FPS},format=rgba",
            ]
        )
        filter_parts.append(
            f"[{track_idx}:v][{fill_idx}:v]overlay=x=-W+W*min(1\\,t/{bar_dur:.3f}):y=0:shortest=1:format=rgb[pbar]"
        )
        filter_parts.append(f"{cur_label}[pbar]overlay=x={bar_x}:y={bar_y}:shortest=1,format=yuv420p[vout]")
    else:
        filter_parts.append(f"{cur_label}format=yuv420p[vout]")

    filter_complex = ";".join(filter_parts)

    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
            "-map",
            "2:a:0",
            "-t",
            f"{total_duration:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            str(crf),
            "-r",
            str(VIDEO_FPS),
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
    )
    subprocess.run(cmd, check=True, timeout=1800)
    return out_mp4


def render_short(
    clips: list[MediaAsset],
    mixed_audio_m4a: Path,
    ass_path: Path,
    out_mp4: Path,
    work_dir: Path,
    *,
    total_duration: float,
    width: int = SHORTS_WIDTH,
    height: int = SHORTS_HEIGHT,
    beat_clips: list[list[MediaAsset]] | None = None,
    beat_specs: list[tuple[float, float, bool]] | None = None,
    progress_color: str = "0xFFD43B",
    mood: str = "ALPINE_WIND",
    map_anchor: tuple[int, MediaAsset] | None = None,
    callout_overlays: list[tuple[Path, float, float, int, int]] | None = None,
) -> Path:
    """Render a crisp, jump-cut-free 9:16 viral Short with mood grading, optional map anchor, callout cards, and karaoke ASS."""
    seg_dir = work_dir / "segments_short"
    seg_dir.mkdir(parents=True, exist_ok=True)

    if beat_clips and beat_specs:
        cuts = plan_beat_synced_cuts(
            beat_clips,
            beat_specs,
            total_duration + 0.12,
            work_dir=work_dir,
            max_shot_seconds=2.15,
        )
    else:
        ranked_clips = rank_clips_for_hook(clips, work_dir)
        cuts = plan_visual_cuts(
            ranked_clips,
            total_duration + 0.12,
            target_cut_seconds=2.25,
            min_cut_seconds=1.65,
            front_loaded_hook=True,
        )

    if map_anchor is not None:
        anchor_beat, anchor_asset = map_anchor
        cuts = inject_map_anchor_into_short_cuts(
            cuts,
            beat_specs,
            target_beat=anchor_beat,
            map_asset=anchor_asset,
            anchor_duration=min(2.2, max(1.8, anchor_asset.duration)),
        )

    segments: list[Path] = []
    for cut in cuts:
        seg_path = seg_dir / f"seg_{cut.index:03d}.mp4"
        _render_single_cut(cut, seg_path, width=width, height=height, mood=mood)
        segments.append(seg_path)

    stitched = work_dir / "short_stitched.mp4"
    _concat_segments(segments, stitched, work_dir)

    scrim = create_gradient_scrim(
        work_dir / "short_scrim.png",
        width=width,
        height=height,
        top_ratio=0.14,
        top_alpha=105,
        bottom_ratio=0.38,
        bottom_alpha=165,
    )
    return _finalize_master(
        stitched,
        mixed_audio_m4a,
        scrim,
        ass_path,
        out_mp4,
        total_duration=total_duration,
        crf=20,
        preset="veryfast",
        show_progress_bar=True,
        progress_color=progress_color,
        width=width,
        height=height,
        callout_overlays=callout_overlays,
    )


def render_documentary(
    clips: list[MediaAsset],
    mixed_audio_m4a: Path,
    chapters_ass: Path,
    out_mp4: Path,
    work_dir: Path,
    *,
    total_duration: float,
    width: int = DOC_WIDTH,
    height: int = DOC_HEIGHT,
    chapter_clips: list[list[MediaAsset]] | None = None,
    chapter_specs: list[tuple[float, float]] | None = None,
    xfade_seconds: float = 0.5,
    chapter_xfade_seconds: float = 0.6,
    mood: str = "EPIC_DISCOVERY",
    map_asset: MediaAsset | None = None,
    archival_assets: dict[int, MediaAsset] | None = None,
    callout_overlays: list[tuple[Path, float, float, int, int]] | None = None,
) -> Path:
    """Render a cinematic 16:9 1080p Documentary with cold-open acceleration, GPS map, archival photos, stat cards, and fadeblack chapter seams."""
    seg_dir = work_dir / "segments_doc"
    seg_dir.mkdir(parents=True, exist_ok=True)

    fade_sec = max(0.0, float(xfade_seconds))
    ch_fade_sec = max(0.0, float(chapter_xfade_seconds)) if fade_sec > 0.01 else 0.0
    if chapter_clips and chapter_specs:
        cuts = plan_chapter_synced_cuts(
            chapter_clips,
            chapter_specs,
            total_duration + 0.25,
            work_dir=work_dir,
            target_cut_seconds=7.5,
            min_cut_seconds=5.5,
            xfade_seconds=fade_sec,
            chapter_xfade_seconds=ch_fade_sec,
        )
    else:
        ranked_clips = rank_clips_for_hook(clips, work_dir, prefer_portrait=False)
        raw_cuts = plan_visual_cuts(ranked_clips, total_duration + 0.25, target_cut_seconds=7.5, min_cut_seconds=5.5)
        if fade_sec > 0.01 and len(raw_cuts) > 1:
            cuts = [
                VisualCut(
                    index=c.index,
                    asset=c.asset,
                    source_start=c.source_start,
                    duration=round(c.duration + (fade_sec if idx < len(raw_cuts) - 1 else 0.0), 3),
                    motion_mode=c.motion_mode,
                    punch_zoom=c.punch_zoom,
                    transition_after="fade",
                    transition_duration=fade_sec if idx < len(raw_cuts) - 1 else 0.0,
                )
                for idx, c in enumerate(raw_cuts)
            ]
        else:
            cuts = raw_cuts

    if map_asset is not None or archival_assets:
        cuts = inject_editorial_cuts_into_documentary(
            cuts,
            map_asset=map_asset,
            archival_assets=archival_assets,
        )

    segments: list[Path] = []
    for cut in cuts:
        seg_path = seg_dir / f"doc_seg_{cut.index:03d}.mp4"
        _render_single_cut(cut, seg_path, width=width, height=height, mood=mood)
        segments.append(seg_path)

    transitions = [(c.transition_after, c.transition_duration) for c in cuts[:-1]] if len(cuts) > 1 else None
    stitched = work_dir / "doc_stitched.mp4"
    _concat_segments_xfade(segments, stitched, work_dir, xfade_seconds=fade_sec, transitions=transitions)

    scrim = create_gradient_scrim(
        work_dir / "doc_scrim.png",
        width=width,
        height=height,
        top_ratio=0.08,
        top_alpha=55,
        bottom_ratio=0.24,
        bottom_alpha=125,
    )
    return _finalize_master(
        stitched,
        mixed_audio_m4a,
        scrim,
        chapters_ass,
        out_mp4,
        total_duration=total_duration,
        crf=21,
        preset="superfast",
        width=width,
        height=height,
        callout_overlays=callout_overlays,
    )


def render_ambient_compilation(
    clips: list[MediaAsset],
    ambient_audio_m4a: Path,
    out_mp4: Path,
    work_dir: Path,
    *,
    total_duration: float,
    width: int = DOC_WIDTH,
    height: int = DOC_HEIGHT,
    cycle_seconds: float = 240.0,
    xfade_seconds: float = 0.8,
    mood: str = "FOREST_RAIN",
) -> Path:
    """Render a 35-50 min 1080p Ambient Wilderness Marathon fast via a lush mood-graded crossfaded cycle + stream copy."""
    seg_dir = work_dir / "segments_compilation"
    seg_dir.mkdir(parents=True, exist_ok=True)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    target_dur = max(6.0, float(total_duration))
    eff_cycle = min(target_dur, max(12.0, float(cycle_seconds)))
    fade_sec = max(0.0, min(1.0, float(xfade_seconds)))

    ranked_clips = rank_clips_for_hook(clips, work_dir, prefer_portrait=False)
    target_cut = min(16.0, max(5.0, eff_cycle / max(2, min(len(ranked_clips), 12))))
    min_cut = max(3.5, target_cut * 0.65)
    raw_cuts = plan_visual_cuts(
        ranked_clips,
        eff_cycle + 0.25,
        target_cut_seconds=target_cut,
        min_cut_seconds=min_cut,
    )
    if fade_sec > 0.01 and len(raw_cuts) > 1:
        cuts = [
            VisualCut(
                index=c.index,
                asset=c.asset,
                source_start=c.source_start,
                duration=round(c.duration + (fade_sec if idx < len(raw_cuts) - 1 else 0.0), 3),
                motion_mode=c.motion_mode,
                punch_zoom=False,
            )
            for idx, c in enumerate(raw_cuts)
        ]
    else:
        cuts = raw_cuts

    segments: list[Path] = []
    for cut in cuts:
        seg_path = seg_dir / f"comp_seg_{cut.index:03d}.mp4"
        _render_single_cut(cut, seg_path, width=width, height=height, mood=mood)
        segments.append(seg_path)

    stitched = work_dir / "comp_stitched.mp4"
    _concat_segments_xfade(segments, stitched, work_dir, xfade_seconds=fade_sec)

    scrim = create_gradient_scrim(
        work_dir / "comp_scrim.png",
        width=width,
        height=height,
        top_ratio=0.06,
        top_alpha=35,
        bottom_ratio=0.14,
        bottom_alpha=65,
    )
    cycle_mp4 = work_dir / "comp_cycle_graded.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(stitched),
            "-loop",
            "1",
            "-i",
            str(scrim),
            "-filter_complex",
            "[0:v][1:v]overlay=0:0:shortest=1,format=yuv420p[vout]",
            "-map",
            "[vout]",
            "-t",
            f"{eff_cycle:.3f}",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "superfast",
            "-crf",
            "22",
            "-r",
            str(VIDEO_FPS),
            "-g",
            str(VIDEO_FPS * 2),
            "-movflags",
            "+faststart",
            str(cycle_mp4),
        ],
        check=True,
        timeout=1200,
    )

    # Stream-loop the encoded cinematic cycle over the continuous ambient audio in seconds (zero video re-encode)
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
            str(cycle_mp4),
            "-i",
            str(ambient_audio_m4a),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-t",
            f"{target_dur:.3f}",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ],
        check=True,
        timeout=600,
    )
    return out_mp4


def verify_rendered_video(
    mp4_path: Path,
    *,
    expected_width: int,
    expected_height: int,
    min_duration: float,
    work_dir: Path | None = None,
) -> dict[str, Any]:
    """Run automated quality control on a rendered MP4 (streams, dimensions, visuals, loudness)."""
    if not mp4_path.is_file() or mp4_path.stat().st_size < 100_000:
        raise RuntimeError(f"Rendered video missing or suspiciously small: {mp4_path}")

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height:format=duration,size",
            "-of",
            "json",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    info = json.loads(probe.stdout)
    streams = info.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not v_stream or not a_stream:
        raise RuntimeError(f"Missing video or audio stream in {mp4_path}")

    width = int(v_stream.get("width") or 0)
    height = int(v_stream.get("height") or 0)
    duration = float(info.get("format", {}).get("duration") or 0)
    if width != expected_width or height != expected_height:
        raise RuntimeError(f"Unexpected dimensions {width}x{height} (expected {expected_width}x{expected_height})")
    if duration < min_duration:
        raise RuntimeError(f"Video too short: {duration:.2f}s < {min_duration:.2f}s")

    # Visual non-black / non-solid frame check across 5 checkpoints.
    # Retries ±0.75s around a dark frame so split-second transitions or a single dark night/campfire
    # shot never false-positive, while genuinely blank/black/corrupted renders still fail reliably.
    qc_dir = (work_dir or mp4_path.parent) / "qc_frames"
    qc_dir.mkdir(parents=True, exist_ok=True)
    frame_stats: list[dict[str, float]] = []
    dark_pcts: list[int] = []
    for pct in (0.15, 0.35, 0.50, 0.65, 0.85):
        base_ts = max(0.2, min(duration - 0.2, duration * pct))
        pct_label = int(pct * 100)
        metrics = _probe_frame_metrics(mp4_path, base_ts, qc_dir / f"qc_{pct_label}.png")
        if metrics is None:
            raise RuntimeError(f"Could not decode QC frame at {pct_label}%")
        mean_lum, std_lum, _ = metrics

        if mean_lum < 3.5 or std_lum < 3.5:
            best_mean, best_std = mean_lum, std_lum
            for offset_idx, delta in enumerate((-0.75, 0.75)):
                alt_ts = max(0.2, min(duration - 0.2, base_ts + delta))
                if abs(alt_ts - base_ts) < 0.1:
                    continue
                alt = _probe_frame_metrics(mp4_path, alt_ts, qc_dir / f"qc_{pct_label}_alt{offset_idx}.png")
                if alt is None:
                    continue
                if (alt[1] >= 3.5 and alt[0] > best_mean) or (best_std < 3.5 and alt[1] > best_std):
                    best_mean, best_std = alt[0], alt[1]
            mean_lum, std_lum = best_mean, best_std

        frame_stats.append({"pct": pct, "mean": round(mean_lum, 1), "stddev": round(std_lum, 1)})
        if mean_lum < 3.5 or std_lum < 3.5:
            dark_pcts.append(pct_label)

    avg_mean = sum(f["mean"] for f in frame_stats) / len(frame_stats)
    max_std = max(f["stddev"] for f in frame_stats)
    if max_std < 4.0 or avg_mean < 8.0 or len(dark_pcts) >= 2:
        raise RuntimeError(
            f"Video failed visual QC (dark_pcts={dark_pcts}, avg_mean={avg_mean:.1f}, "
            f"max_std={max_std:.1f}, stats={frame_stats})"
        )
    if dark_pcts:
        print(
            f"[QC] Warning: isolated dark frame at {dark_pcts[0]}% "
            f"(other {len(frame_stats) - len(dark_pcts)}/{len(frame_stats)} frames healthy, avg_mean={avg_mean:.1f}); allowing night scene",
            flush=True,
        )

    # Audio loudness verification via volumedetect (sample first 300s on ultra-long marathons for fast QC)
    vol_cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(mp4_path),
    ]
    if duration > 360.0:
        vol_cmd.extend(["-t", "300"])
    vol_cmd.extend(["-af", "volumedetect", "-vn", "-f", "null", "-"])
    vol_proc = subprocess.run(
        vol_cmd,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    match = re.search(r"mean_volume:\s*(-?[0-9.]+)\s*dB", vol_proc.stderr)
    mean_db = float(match.group(1)) if match else -99.0
    if mean_db < -38.0:
        raise RuntimeError(f"Rendered audio is nearly silent (mean_volume={mean_db:.1f} dB)")

    return {
        "width": width,
        "height": height,
        "duration": round(duration, 2),
        "video_codec": v_stream.get("codec_name"),
        "audio_codec": a_stream.get("codec_name"),
        "mean_volume_db": mean_db,
        "size_mb": round(mp4_path.stat().st_size / (1024 * 1024), 2),
        "frame_stats": frame_stats,
    }
