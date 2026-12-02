"""Pure-FFmpeg low-RAM cinematic renderer for 9:16 Shorts and 16:9 Documentaries."""

from __future__ import annotations

import json
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageStat

from .config import DOC_HEIGHT, DOC_WIDTH, SHORTS_HEIGHT, SHORTS_WIDTH, VIDEO_FPS
from .media_engine import MediaAsset


@dataclass(frozen=True)
class VisualCut:
    index: int
    asset: MediaAsset
    source_start: float
    duration: float
    motion_mode: int
    punch_zoom: bool = False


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
) -> Path:
    """Create a smooth transparent PNG readability gradient for subtitles and pills."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    # Build a 1px-wide vertical alpha strip and resize cleanly for speed
    strip = Image.new("RGBA", (1, height), (0, 0, 0, 0))
    px = strip.load()
    top_px = int(height * top_ratio)
    bot_start = int(height * (1.0 - bottom_ratio))

    for y in range(height):
        alpha = 0
        if top_px > 0 and y < top_px:
            frac = 1.0 - (y / float(top_px))
            alpha = max(alpha, int(top_alpha * (frac**1.6)))
        if y >= bot_start and height > bot_start:
            frac = (y - bot_start) / float(height - bot_start)
            alpha = max(alpha, int(bottom_alpha * (frac**1.45)))
        px[0, y] = (6, 9, 14, min(255, max(0, alpha)))

    full = strip.resize((width, height), Image.Resampling.NEAREST)
    full.save(out_png, "PNG")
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


def _find_bright_start_offset(
    asset: MediaAsset,
    shot_dur: float,
    work_dir: Path | None,
    tag: str,
) -> float:
    """Pick the brightest non-fade-in start offset inside a stock clip so cuts open vividly."""
    max_start = max(0.0, asset.duration - shot_dur - 0.15)
    default_start = min(max_start, min(1.5, round(asset.duration * 0.10, 2)) if asset.duration >= 8.0 else 0.25)
    if work_dir is None or asset.local_path is None or not asset.local_path.is_file() or max_start < 0.8:
        return round(max(0.0, default_start), 3)

    probe_dir = work_dir / "cut_offsets"
    probe_dir.mkdir(parents=True, exist_ok=True)
    candidates = sorted({round(min(max_start, max(0.25, t)), 2) for t in (default_start, asset.duration * 0.28, asset.duration * 0.52)})
    best_ts = default_start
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
    return round(max(0.0, best_ts), 3)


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
                cursor = _find_bright_start_offset(asset, dur, work_dir, f"b{b_idx:02d}_s{sub_idx}")
            else:
                cursor = clip_cursors[asset.asset_key]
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
                    motion_mode=cut_index % 4,
                    punch_zoom=bool((b_punch and sub_idx == 0) or cut_index == 0),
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
            )
    return cuts


def plan_chapter_synced_cuts(
    chapter_clips: list[list[MediaAsset]],
    chapter_specs: list[tuple[float, float]],
    total_duration: float,
    *,
    work_dir: Path | None = None,
    target_cut_seconds: float = 8.5,
    min_cut_seconds: float = 5.5,
    xfade_seconds: float = 0.5,
) -> list[VisualCut]:
    """Plan Documentary scenic cuts strictly aligned to each chapter's narration timeline with xfade overlap compensation.

    Each tuple in `chapter_specs` is `(chapter_start_sec, chapter_duration_sec)`.
    Non-final cuts receive `+xfade_seconds` overlap padding so after `(N - 1)` crossfades,
    every chapter's visuals transition in at the exact chapter narration start timestamp and
    the final stitched duration matches `total_duration`.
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

        cut_count = max(1, int(round(window_dur / max(1.0, target_cut_seconds))))
        base_dur = window_dur / cut_count
        if base_dur < min_cut_seconds and cut_count > 1:
            cut_count = max(1, int(math.floor(window_dur / max(1.0, min_cut_seconds))))
            base_dur = window_dur / cut_count

        remaining = window_dur
        for s_idx in range(cut_count):
            vis_dur = remaining if s_idx == cut_count - 1 else round(base_dur, 3)
            vis_dur = max(1.2, vis_dur)
            remaining = max(0.0, remaining - vis_dur)
            asset = bucket[s_idx % len(bucket)]
            # If chapter bucket has only 1 clip and we have multiple cuts, keep distinct visual cursor offsets
            visible_plan.append((ch_idx, asset, vis_dur))
        elapsed_visible += window_dur

    # Absorb any tiny float rounding drift on the final cut's visible duration
    if visible_plan:
        drift = total_duration - sum(v for _, _, v in visible_plan)
        if abs(drift) > 0.01:
            ch_i, a_last, v_last = visible_plan[-1]
            visible_plan[-1] = (ch_i, a_last, max(1.2, round(v_last + drift, 3)))

    fade_pad = max(0.0, float(xfade_seconds))
    clip_cursors: dict[str, float] = {}
    cuts: list[VisualCut] = []
    total_cuts = len(visible_plan)

    for cut_idx, (ch_idx, asset, vis_dur) in enumerate(visible_plan):
        # Add +xfade_seconds overlap pad to every cut except the final cut so xfade total duration stays exact!
        seg_dur = round(vis_dur + (fade_pad if cut_idx < total_cuts - 1 else 0.0), 3)
        if asset.asset_key not in clip_cursors:
            cursor = _find_bright_start_offset(asset, seg_dur, work_dir, f"ch{ch_idx:02d}_c{cut_idx:03d}")
        else:
            cursor = clip_cursors[asset.asset_key]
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
                motion_mode=cut_idx % 4,
                punch_zoom=False,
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
                motion_mode=idx % 4,
                punch_zoom=bool(front_loaded_hook and idx == 0),
            )
        )
    return cuts


def _render_single_cut(
    cut: VisualCut,
    out_mp4: Path,
    *,
    width: int,
    height: int,
    fps: int = VIDEO_FPS,
) -> Path:
    """Normalize, color-grade, and animate one visual cut with FFmpeg (including punch-zoom when enabled)."""
    assert cut.asset.local_path is not None
    src = cut.asset.local_path
    dur = max(0.5, cut.duration)
    is_target_portrait = height > width

    grade = "eq=contrast=1.08:saturation=1.16:brightness=0.015,setsar=1"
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
    elif cut.punch_zoom:
        # Real dynamic scroll-stopping punch zoom-in (1.00x -> 1.13x) on hook & climax payoff cuts!
        total_frames = max(1, int(round(dur * fps)))
        vf = (
            f"fps={fps},"
            f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=fast_bilinear,"
            f"crop={width}:{height},"
            f"zoompan=z='1+0.13*min(1,on/{total_frames})':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={width}x{height}:fps={fps},"
            f"{grade},format=yuv420p"
        )
        cmd.extend(["-vf", vf])
    else:
        # Smooth floating-point crop motion over slightly oversized canvas (fast, silky, zero jitter)
        overscan = 1.10
        ow = int(math.ceil((width * overscan) / 2.0) * 2)
        oh = int(math.ceil((height * overscan) / 2.0) * 2)
        prog = f"min(1\\,max(0\\,t/{dur:.3f}))"
        if cut.motion_mode == 0:
            x_expr = f"(iw-{width})*{prog}"
            y_expr = f"(ih-{height})/2"
        elif cut.motion_mode == 1:
            x_expr = f"(iw-{width})*(1-{prog})"
            y_expr = f"(ih-{height})/2"
        elif cut.motion_mode == 2:
            x_expr = f"(iw-{width})/2"
            y_expr = f"(ih-{height})*{prog}"
        else:
            x_expr = f"(iw-{width})/2"
            y_expr = f"(ih-{height})*(1-{prog})"

        vf = (
            f"fps={fps},"
            f"scale={ow}:{oh}:force_original_aspect_ratio=increase:flags=fast_bilinear,"
            f"crop={width}:{height}:x='{x_expr}':y='{y_expr}',"
            f"{grade},format=yuv420p"
        )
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
    fps: int = VIDEO_FPS,
) -> Path:
    """Join up to ~8 normalized video segments with smooth FFmpeg xfade dissolves using probed exact durations."""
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
        fade = min(float(xfade_seconds), max(0.05, durations[idx - 1] * 0.4), max(0.05, durations[idx] * 0.4))
        offset = max(0.0, running_dur - fade)
        next_label = f"[x{idx}]"
        filter_parts.append(
            f"{prev_label}[v{idx}]xfade=transition=fade:duration={fade:.3f}:offset={offset:.3f}{next_label}"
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
    fps: int = VIDEO_FPS,
    batch_size: int = 8,
) -> Path:
    """Join arbitrarily many Documentary segments with 0.5s cinematic crossfades in RAM-safe batches (<=8 decoders)."""
    if not segments:
        raise ValueError("No video segments provided for xfade stitching.")
    if len(segments) == 1 or xfade_seconds <= 0.01:
        return _concat_segments(segments, out_mp4, work_dir)

    xfade_dir = work_dir / "xfade_batches"
    xfade_dir.mkdir(parents=True, exist_ok=True)
    current = list(segments)
    level = 0
    step = max(2, int(batch_size))

    while len(current) > step:
        next_level: list[Path] = []
        for b_idx in range(0, len(current), step):
            chunk = current[b_idx : b_idx + step]
            if len(chunk) == 1:
                next_level.append(chunk[0])
            else:
                batch_out = xfade_dir / f"xf_l{level}_b{b_idx // step:02d}.mp4"
                _xfade_batch(chunk, batch_out, xfade_seconds=xfade_seconds, fps=fps)
                next_level.append(batch_out)
        current = next_level
        level += 1

    return _xfade_batch(current, out_mp4, xfade_seconds=xfade_seconds, fps=fps)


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
) -> Path:
    """Apply smooth readability scrim, burn ASS captions/titles, optional safe-zone progress bar, and mux AAC audio."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    base_chain = "[0:v][1:v]overlay=0:0:shortest=1"
    if ass_path and ass_path.is_file():
        escaped = _escape_ffmpeg_filter_path(ass_path)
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

    if show_progress_bar and total_duration > 0.5:
        bar_dur = max(0.5, float(total_duration))
        eff_height = int(height) if height is not None else int(round(int(width) * 16.0 / 9.0))
        bar_x, bar_y, bar_w, bar_h = compute_progress_bar_geometry(int(width), eff_height)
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
        filter_complex = (
            f"{base_chain}[vpre];"
            f"[3:v][4:v]overlay=x=-W+W*min(1\\,t/{bar_dur:.3f}):y=0:shortest=1:format=rgb[pbar];"
            f"[vpre][pbar]overlay=x={bar_x}:y={bar_y}:shortest=1,format=yuv420p[vout]"
        )
    else:
        filter_complex = f"{base_chain},format=yuv420p[vout]"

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
) -> Path:
    """Render a crisp, jump-cut-free 9:16 viral Short with beat-synced visuals, punch-zoom, safe-zone progress bar, and karaoke ASS."""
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
    segments: list[Path] = []
    for cut in cuts:
        seg_path = seg_dir / f"seg_{cut.index:03d}.mp4"
        _render_single_cut(cut, seg_path, width=width, height=height)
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
) -> Path:
    """Render a cinematic 16:9 1080p Documentary with chapter-synced visuals, 0.5s xfade transitions, and chapter cards."""
    seg_dir = work_dir / "segments_doc"
    seg_dir.mkdir(parents=True, exist_ok=True)

    fade_sec = max(0.0, float(xfade_seconds))
    if chapter_clips and chapter_specs:
        cuts = plan_chapter_synced_cuts(
            chapter_clips,
            chapter_specs,
            total_duration + 0.25,
            work_dir=work_dir,
            target_cut_seconds=8.5,
            min_cut_seconds=5.5,
            xfade_seconds=fade_sec,
        )
    else:
        ranked_clips = rank_clips_for_hook(clips, work_dir, prefer_portrait=False)
        raw_cuts = plan_visual_cuts(ranked_clips, total_duration + 0.25, target_cut_seconds=8.5, min_cut_seconds=5.5)
        if fade_sec > 0.01 and len(raw_cuts) > 1:
            cuts = [
                VisualCut(
                    index=c.index,
                    asset=c.asset,
                    source_start=c.source_start,
                    duration=round(c.duration + (fade_sec if idx < len(raw_cuts) - 1 else 0.0), 3),
                    motion_mode=c.motion_mode,
                    punch_zoom=c.punch_zoom,
                )
                for idx, c in enumerate(raw_cuts)
            ]
        else:
            cuts = raw_cuts

    segments: list[Path] = []
    for cut in cuts:
        seg_path = seg_dir / f"doc_seg_{cut.index:03d}.mp4"
        _render_single_cut(cut, seg_path, width=width, height=height)
        segments.append(seg_path)

    stitched = work_dir / "doc_stitched.mp4"
    _concat_segments_xfade(segments, stitched, work_dir, xfade_seconds=fade_sec)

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
) -> Path:
    """Render a 35-50 min 1080p Ambient Wilderness Marathon fast via a lush crossfaded visual cycle + stream copy."""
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
        _render_single_cut(cut, seg_path, width=width, height=height)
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
