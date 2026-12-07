"""Offline end-to-end FFmpeg + Pillow + Numpy rendering & QC integration tests."""

from __future__ import annotations

import math
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from campuncharted.audio_engine import (
    BeatAudio,
    build_word_timings,
    generate_nature_soundscape,
    mix_narration_and_ambience,
)
from campuncharted.media_engine import MediaAsset, probe_video
from campuncharted.subtitle_engine import (
    generate_documentary_chapters_ass,
    generate_shorts_karaoke_ass,
)
from campuncharted.thumbnail_engine import extract_best_frame, generate_thumbnail
from campuncharted.video_engine import (
    rank_clips_for_hook,
    render_documentary,
    render_short,
    verify_rendered_video,
)


def _make_synthetic_clip(out_mp4: Path, *, width: int, height: int, duration: float, filter_src: str) -> MediaAsset:
    """Create a rich, textured synthetic video clip via FFmpeg (no external downloads needed)."""
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"{filter_src}=size={width}x{height}:rate=30:duration={duration:.2f}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(out_mp4),
        ],
        check=True,
        timeout=60,
    )
    probed = probe_video(out_mp4)
    assert probed is not None
    return MediaAsset(
        asset_key=f"test_{out_mp4.stem}",
        provider="Synthetic",
        asset_id=out_mp4.stem,
        download_url="",
        page_url="",
        title=out_mp4.stem,
        author="Test",
        license_name="CC0",
        width=probed["width"],
        height=probed["height"],
        duration=probed["duration"],
        local_path=out_mp4,
    )


def _make_synthetic_narration(out_wav: Path, duration: float, sample_rate: int = 44100) -> Path:
    """Create speech-band modulated audio so sidechain ducking and volumedetect QC exercise real signal."""
    n = int(sample_rate * duration)
    t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
    # Syllabic amplitude envelope (~4 Hz speech cadence) with warm voice harmonics
    envelope = (0.5 + 0.5 * np.sin(2.0 * math.pi * 3.8 * t)) * 0.45
    voice = (
        np.sin(2.0 * math.pi * 165.0 * t) * 0.50
        + np.sin(2.0 * math.pi * 330.0 * t) * 0.30
        + np.sin(2.0 * math.pi * 660.0 * t) * 0.15
    ) * envelope
    stereo = np.stack([voice, voice], axis=1)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return out_wav


def test_e2e_short_render_karaoke_and_thumbnail(tmp_path: Path) -> None:
    # Mix a native portrait clip AND a 1080p landscape fallback clip to exercise both render paths!
    portrait_clip = _make_synthetic_clip(
        tmp_path / "clip_portrait.mp4",
        width=1080,
        height=1920,
        duration=5.0,
        filter_src="testsrc2",
    )
    landscape_clip = _make_synthetic_clip(
        tmp_path / "clip_landscape.mp4",
        width=1920,
        height=1080,
        duration=5.0,
        filter_src="smptehdbars",
    )

    total_dur = 7.2
    narration_wav = _make_synthetic_narration(tmp_path / "narr.wav", total_dur)
    ambience_wav = generate_nature_soundscape(
        tmp_path / "ambience.wav",
        total_dur + 0.5,
        mood="CAMPFIRE_NIGHT",
        include_hook_swell=True,
    )
    mixed_m4a = mix_narration_and_ambience(
        narration_wav,
        ambience_wav,
        tmp_path / "mixed.m4a",
        duration_seconds=total_dur,
    )

    lines = [
        "Never pitch your tent inside a dry desert canyon riverbed.",
        "Storms twenty miles upstream send silent walls of water rushing down.",
    ]
    beats: list[BeatAudio] = []
    cursor = 0.0
    for idx, line in enumerate(lines):
        dur = total_dur / len(lines)
        words = build_word_timings(line, [], timeline_offset=cursor, clip_duration=dur - 0.1)
        beats.append(BeatAudio(index=idx, text=line, audio_path=narration_wav, start=cursor, duration=dur, words=words))
        cursor += dur

    ass_path = generate_shorts_karaoke_ass(beats, tmp_path / "captions.ass", pill_label="CANYON SAFETY")
    out_mp4 = tmp_path / "rendered_short.mp4"
    render_short(
        [portrait_clip, landscape_clip],
        mixed_m4a,
        ass_path,
        out_mp4,
        tmp_path / "work",
        total_duration=total_dur,
    )

    qc = verify_rendered_video(
        out_mp4,
        expected_width=1080,
        expected_height=1920,
        min_duration=6.5,
        work_dir=tmp_path / "work",
    )
    assert qc["video_codec"] == "h264"
    assert qc["audio_codec"] == "aac"
    assert qc["mean_volume_db"] > -30.0

    best_frame = extract_best_frame(out_mp4, tmp_path / "work", sample_count=4)
    thumb = generate_thumbnail(
        best_frame,
        tmp_path / "short_thumb.jpg",
        hook_text="NEVER CAMP HERE",
        sub_label="CANYON SAFETY",
        format_type="short",
    )
    assert thumb.is_file()
    assert 20_000 < thumb.stat().st_size < 1_900_000


def test_e2e_documentary_render_and_thumbnail(tmp_path: Path) -> None:
    clip1 = _make_synthetic_clip(
        tmp_path / "doc_clip1.mp4",
        width=1280,
        height=720,
        duration=6.0,
        filter_src="testsrc2",
    )
    total_dur = 5.5
    narration_wav = _make_synthetic_narration(tmp_path / "doc_narr.wav", total_dur)
    ambience_wav = generate_nature_soundscape(
        tmp_path / "doc_amb.wav",
        total_dur + 0.5,
        mood="ALPINE_WIND",
        include_hook_swell=False,
    )
    mixed_m4a = mix_narration_and_ambience(
        narration_wav,
        ambience_wav,
        tmp_path / "doc_mixed.m4a",
        duration_seconds=total_dur,
    )
    chapters_ass = generate_documentary_chapters_ass([(0.0, total_dur, 1, "Into The Glaciers")], tmp_path / "doc.ass")
    out_mp4 = tmp_path / "rendered_doc.mp4"
    render_documentary(
        [clip1],
        mixed_m4a,
        chapters_ass,
        out_mp4,
        tmp_path / "doc_work",
        total_duration=total_dur,
    )
    qc = verify_rendered_video(
        out_mp4,
        expected_width=1920,
        expected_height=1080,
        min_duration=5.0,
        work_dir=tmp_path / "doc_work",
    )
    assert qc["width"] == 1920 and qc["height"] == 1080

    best_frame = extract_best_frame(out_mp4, tmp_path / "doc_work", sample_count=3)
    thumb = generate_thumbnail(
        best_frame,
        tmp_path / "doc_thumb.jpg",
        hook_text="NEON GLACIER LAKES",
        sub_label="BANFF NATIONAL PARK",
        format_type="documentary",
    )
    assert thumb.is_file()
    assert 20_000 < thumb.stat().st_size < 1_900_000


def test_rank_clips_filters_out_pitch_black_clips(tmp_path: Path) -> None:
    bright_a = _make_synthetic_clip(
        tmp_path / "bright_a.mp4",
        width=1080,
        height=1920,
        duration=4.0,
        filter_src="testsrc2",
    )
    bright_b = _make_synthetic_clip(
        tmp_path / "bright_b.mp4",
        width=1080,
        height=1920,
        duration=4.0,
        filter_src="smptehdbars",
    )
    black_clip = _make_synthetic_clip(
        tmp_path / "pitch_black.mp4",
        width=1080,
        height=1920,
        duration=4.0,
        filter_src="color",
    )

    ranked = rank_clips_for_hook([black_clip, bright_a, bright_b], tmp_path / "rank_work")
    keys = [c.asset_key for c in ranked]
    assert black_clip.asset_key not in keys
    assert set(keys) == {bright_a.asset_key, bright_b.asset_key}

    # Safety fallback: when all clips are dark, never return an empty list
    only_black = rank_clips_for_hook([black_clip, black_clip], tmp_path / "rank_fallback")
    assert len(only_black) == 2


def test_verify_rendered_video_rejects_black_and_allows_isolated_dark_cut(tmp_path: Path) -> None:
    audio_wav = _make_synthetic_narration(tmp_path / "qc_audio.wav", 10.0)

    # 1. All-black video MUST fail visual QC
    black_mp4 = tmp_path / "all_black.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:size=1080x1920:rate=30:duration=10.0",
            "-i",
            str(audio_wav),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(black_mp4),
        ],
        check=True,
        timeout=60,
    )
    with pytest.raises(RuntimeError, match="failed visual QC"):
        verify_rendered_video(
            black_mp4,
            expected_width=1080,
            expected_height=1920,
            min_duration=8.0,
            work_dir=tmp_path / "qc_black",
        )

    # 2. Bright video with a single isolated dark night cut across 50% (t=4.0..6.0s) MUST pass QC
    mixed_mp4 = tmp_path / "isolated_dark_cut.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1080x1920:rate=30:duration=4.0",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:size=1080x1920:rate=30:duration=2.0",
            "-f",
            "lavfi",
            "-i",
            "smptehdbars=size=1080x1920:rate=30:duration=4.0",
            "-i",
            str(audio_wav),
            "-filter_complex",
            "[0:v][1:v][2:v]concat=n=3:v=1:a=0,format=yuv420p[v]",
            "-map",
            "[v]",
            "-map",
            "3:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            "-shortest",
            str(mixed_mp4),
        ],
        check=True,
        timeout=60,
    )
    qc = verify_rendered_video(
        mixed_mp4,
        expected_width=1080,
        expected_height=1920,
        min_duration=8.0,
        work_dir=tmp_path / "qc_mixed",
    )
    assert qc["video_codec"] == "h264"
    assert len(qc["frame_stats"]) == 5


def test_render_single_cut_looped_clip_skips_black_fade_in(tmp_path: Path) -> None:
    from campuncharted.video_engine import VisualCut, _probe_frame_metrics, _render_single_cut

    # Build a 4.0s clip whose opening 1.0s is pure black and remaining 3.0s is bright testsrc2
    fade_clip = tmp_path / "black_intro_4s.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:size=1280x720:rate=30:duration=1.0",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=1280x720:rate=30:duration=3.0",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0,format=yuv420p[v]",
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            str(fade_clip),
        ],
        check=True,
        timeout=60,
    )
    asset = MediaAsset(
        asset_key="test_black_intro",
        provider="Synthetic",
        asset_id="black_intro",
        download_url="",
        page_url="",
        title="black_intro",
        author="Test",
        license_name="CC0",
        width=1280,
        height=720,
        duration=4.0,
        local_path=fade_clip,
    )
    # duration 6.0s > asset.duration 4.0s -> forces need_loop=True while requesting source_start=1.2s
    cut = VisualCut(index=0, asset=asset, source_start=1.2, duration=6.0, motion_mode=0)
    out_seg = _render_single_cut(cut, tmp_path / "looped_seg.mp4", width=1280, height=720)
    metrics = _probe_frame_metrics(out_seg, 0.25, tmp_path / "frame_start.png")
    assert metrics is not None
    brightness, contrast, _ = metrics
    assert brightness > 30.0 and contrast > 20.0


def test_e2e_v3_beat_synced_short_with_punch_zoom_and_beat_sfx(tmp_path: Path) -> None:
    from campuncharted.video_engine import plan_beat_synced_cuts

    clip_b0_a = _make_synthetic_clip(
        tmp_path / "b0_a.mp4", width=1080, height=1920, duration=4.5, filter_src="testsrc2"
    )
    clip_b0_b = _make_synthetic_clip(
        tmp_path / "b0_b.mp4", width=1080, height=1920, duration=4.5, filter_src="smptehdbars"
    )
    clip_b1 = _make_synthetic_clip(
        tmp_path / "b1.mp4", width=1080, height=1920, duration=4.5, filter_src="rgbtestsrc"
    )
    clip_b2 = _make_synthetic_clip(
        tmp_path / "b2.mp4", width=1080, height=1920, duration=4.5, filter_src="testsrc2"
    )

    total_dur = 6.9
    narration_wav = _make_synthetic_narration(tmp_path / "v3_narr.wav", total_dur)
    beat_lines = [
        "Never put wet river rocks around your campfire.",
        "Trapped water boils into steam and explodes like shrapnel.",
        "Ignore that one rule and...",
    ]
    beat_starts = [0.0, 2.3, 4.8]
    beat_durs = [2.26, 2.46, 2.1]
    beats: list[BeatAudio] = []
    for idx, (line, st, dur) in enumerate(zip(beat_lines, beat_starts, beat_durs)):
        words = build_word_timings(line, [], timeline_offset=st, clip_duration=dur - 0.05)
        beats.append(BeatAudio(index=idx, text=line, audio_path=narration_wav, start=st, duration=dur, words=words))

    ambience_wav = generate_nature_soundscape(
        tmp_path / "v3_amb.wav",
        total_dur + 0.2,
        mood="CAMPFIRE_NIGHT",
        include_hook_swell=True,
        loop_snappy=True,
        beat_timestamps=beat_starts,
    )
    with wave.open(str(ambience_wav), "rb") as wf:
        amb_pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    assert int(np.max(np.abs(amb_pcm))) > 5000, "Generated soundscape must have crisp non-zero PCM energy"
    mixed_m4a = mix_narration_and_ambience(
        narration_wav,
        ambience_wav,
        tmp_path / "v3_mixed.m4a",
        duration_seconds=total_dur,
        ambience_volume=0.25,
    )
    ass_path = generate_shorts_karaoke_ass(
        beats,
        tmp_path / "v3_captions.ass",
        pill_label="CAMPING RULE",
        hook_banner="EXPLODING ROCKS",
    )

    beat_clips = [[clip_b0_a, clip_b0_b], [clip_b1], [clip_b2]]
    beat_specs = [(0.0, 2.3, True), (2.3, 2.5, True), (4.8, 2.1, False)]
    planned = plan_beat_synced_cuts(beat_clips, beat_specs, total_dur + 0.12, work_dir=tmp_path / "plan_work")
    # Beat 0 splits across its 2 matched hook clips with punch_zoom on cut 0
    assert planned[0].asset.asset_key == clip_b0_a.asset_key
    assert planned[0].punch_zoom is True
    assert planned[1].asset.asset_key == clip_b0_b.asset_key
    # Beat 1 uses Beat 1's matched clip with punch_zoom on its opening cut
    beat1_cuts = [c for c in planned if c.asset.asset_key == clip_b1.asset_key]
    assert len(beat1_cuts) >= 1 and beat1_cuts[0].punch_zoom is True
    # Beat 2 uses Beat 2's matched clip
    assert planned[-1].asset.asset_key == clip_b2.asset_key

    out_mp4 = tmp_path / "v3_rendered_short.mp4"
    render_short(
        [clip_b0_a, clip_b0_b, clip_b1, clip_b2],
        mixed_m4a,
        ass_path,
        out_mp4,
        tmp_path / "v3_work",
        total_duration=total_dur,
        beat_clips=beat_clips,
        beat_specs=beat_specs,
    )
    qc = verify_rendered_video(
        out_mp4,
        expected_width=1080,
        expected_height=1920,
        min_duration=6.2,
        work_dir=tmp_path / "v3_work",
    )
    assert qc["video_codec"] == "h264"
    assert qc["audio_codec"] == "aac"
    assert qc["mean_volume_db"] > -30.0


def test_e2e_v5_shorts_no_jump_cuts_and_safe_zone_bar(tmp_path: Path) -> None:
    from PIL import Image
    from campuncharted.video_engine import compute_progress_bar_geometry, plan_beat_synced_cuts

    clip_a = _make_synthetic_clip(tmp_path / "a.mp4", width=720, height=1280, duration=6.0, filter_src="testsrc2")
    clip_b = _make_synthetic_clip(tmp_path / "b.mp4", width=720, height=1280, duration=6.0, filter_src="smptehdbars")
    clip_c = _make_synthetic_clip(tmp_path / "c.mp4", width=720, height=1280, duration=6.0, filter_src="rgbtestsrc")
    clip_d = _make_synthetic_clip(tmp_path / "d.mp4", width=720, height=1280, duration=6.0, filter_src="testsrc2")

    # Beat 0 has 2 distinct hook clips; Beat 1 is a LONG 4.2s beat with ONLY 1 clip (MUST NOT self-jump-cut!);
    # Beat 2 is a 3.6s beat with 2 distinct clips (MUST split cleanly across distinct clips!)
    beat_clips = [[clip_a, clip_b], [clip_c], [clip_b, clip_d]]
    beat_specs = [(0.0, 2.2, True), (2.2, 4.2, False), (6.4, 3.6, True)]
    cuts = plan_beat_synced_cuts(beat_clips, beat_specs, total_duration=10.0, work_dir=tmp_path / "plan")

    # Zero consecutive identical-clip jump-cuts anywhere in the timeline!
    for i in range(1, len(cuts)):
        assert cuts[i].asset.asset_key != cuts[i - 1].asset.asset_key, (
            f"Jump-cut detected between cut {i-1} and {i}: both used {cuts[i].asset.asset_key}"
        )
    # Beat 1 (4.2s, single clip_c) stays a single smooth continuous shot instead of jumping forward inside clip_c
    c_cuts = [c for c in cuts if c.asset.asset_key == clip_c.asset_key]
    assert len(c_cuts) == 1 and c_cuts[0].duration >= 4.0
    # Beat 2 (3.6s, 2 distinct clips) splits cleanly across clip_b and clip_d
    assert cuts[-2].asset.asset_key == clip_b.asset_key
    assert cuts[-1].asset.asset_key == clip_d.asset_key

    # Also verify cross-beat guard when Beat 1's only clip accidentally matches the end of Beat 0
    dup_boundary = plan_beat_synced_cuts(
        [[clip_a, clip_b], [clip_b], [clip_c]],
        [(0.0, 2.0, True), (2.0, 2.5, False), (4.5, 2.0, False)],
        total_duration=6.5,
    )
    for i in range(1, len(dup_boundary)):
        assert dup_boundary[i].asset.asset_key != dup_boundary[i - 1].asset.asset_key

    # Verify safe-zone geometry on full 1080x1920 Shorts spec
    bx, by, bw, bh = compute_progress_bar_geometry(1080, 1920)
    assert by == 144 and bx >= 60 and bw <= 960 and bh >= 8
    # Verify rendered pixels at 50% progress inside safe zone
    total_dur = 4.0
    narr = _make_synthetic_narration(tmp_path / "n.wav", total_dur)
    amb = generate_nature_soundscape(tmp_path / "amb.wav", total_dur + 0.2, mood="ALPINE_WIND", loop_snappy=True)
    mix = mix_narration_and_ambience(narr, amb, tmp_path / "mix.m4a", duration_seconds=total_dur)
    words = build_word_timings("Never camp in dry creek beds.", [], timeline_offset=0.0, clip_duration=total_dur - 0.1)
    beats = [BeatAudio(index=0, text="Never camp in dry creek beds.", audio_path=narr, start=0.0, duration=total_dur, words=words)]
    ass = generate_shorts_karaoke_ass(beats, tmp_path / "s.ass", hook_banner="FLASH FLOOD")
    out_mp4 = tmp_path / "safe_short.mp4"
    render_short(
        [clip_a, clip_b],
        mix,
        ass,
        out_mp4,
        tmp_path / "render_w",
        total_duration=total_dur,
        width=540,
        height=960,
        beat_clips=[[clip_a, clip_b]],
        beat_specs=[(0.0, total_dur, True)],
        progress_color="0xFF453A",
    )
    mid_png = tmp_path / "safe_mid.png"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", "2.0", "-i", str(out_mp4), "-frames:v", "1", str(mid_png)],
        check=True,
    )
    sx, sy, sw, sh = compute_progress_bar_geometry(540, 960)
    with Image.open(mid_png) as im:
        rgb = im.convert("RGB")
        r_fill, g_fill, _ = rgb.getpixel((sx + sw // 4, sy + sh // 2))
    assert r_fill > 200 and g_fill < 110


def test_e2e_v5_documentary_chapter_sync_and_05s_xfade(tmp_path: Path) -> None:
    from campuncharted.video_engine import (
        _concat_segments_xfade,
        _probe_segment_duration,
        plan_chapter_synced_cuts,
    )

    ch1_a = _make_synthetic_clip(tmp_path / "ch1_a.mp4", width=960, height=540, duration=6.0, filter_src="testsrc2")
    ch1_b = _make_synthetic_clip(tmp_path / "ch1_b.mp4", width=960, height=540, duration=6.0, filter_src="smptehdbars")
    ch2_a = _make_synthetic_clip(tmp_path / "ch2_a.mp4", width=960, height=540, duration=6.0, filter_src="rgbtestsrc")
    ch3_a = _make_synthetic_clip(tmp_path / "ch3_a.mp4", width=960, height=540, duration=6.0, filter_src="testsrc2")

    chapter_clips = [[ch1_a, ch1_b], [ch2_a], [ch3_a]]
    chapter_specs = [(0.0, 4.0), (4.0, 3.0), (7.0, 3.0)]
    total_dur = 10.0

    # 1. Verify chapter alignment & exact +0.5s xfade overlap compensation
    planned = plan_chapter_synced_cuts(
        chapter_clips,
        chapter_specs,
        total_dur,
        work_dir=tmp_path / "ch_plan",
        target_cut_seconds=2.5,
        min_cut_seconds=1.8,
        xfade_seconds=0.5,
    )
    assert len(planned) >= 4
    # First 2 cuts belong to Chapter 1 clips; Chapter 2 uses ch2_a; final cut uses ch3_a
    assert planned[0].asset.asset_key == ch1_a.asset_key
    assert planned[1].asset.asset_key == ch1_b.asset_key
    assert any(c.asset.asset_key == ch2_a.asset_key for c in planned)
    assert planned[-1].asset.asset_key == ch3_a.asset_key
    # Effective duration after mixed 0.5s intra-chapter fade + 0.6s boundary fadeblack crossfades matches total_dur precisely!
    net_dur = sum(c.duration for c in planned) - sum(c.transition_duration for c in planned[:-1])
    assert abs(net_dur - total_dur) < 0.05

    # 2. Verify recursive batched xfade stitching (force batch_size=2 across 5 segments!) preserves exact duration
    segs = [ch1_a.local_path, ch1_b.local_path, ch2_a.local_path, ch3_a.local_path, ch1_b.local_path]
    assert all(p is not None for p in segs)
    batched_out = _concat_segments_xfade(
        [p for p in segs if p is not None],
        tmp_path / "batched_xfade.mp4",
        tmp_path / "batch_work",
        xfade_seconds=0.5,
        batch_size=2,
    )
    expected_batched = (5 * 6.0) - (4 * 0.5)  # 30.0 - 2.0 = 28.0s
    actual_batched = _probe_segment_duration(batched_out)
    assert abs(actual_batched - expected_batched) < 0.35, f"Expected ~{expected_batched}s, got {actual_batched}s"

    # 3. Full end-to-end Documentary render with chapter_clips + chapter_specs + 0.5s xfade passes QC
    narration_wav = _make_synthetic_narration(tmp_path / "v5_doc_narr.wav", total_dur)
    ambience_wav = generate_nature_soundscape(
        tmp_path / "v5_doc_amb.wav",
        total_dur + 0.5,
        mood="EPIC_DISCOVERY",
        include_hook_swell=False,
        format_type="documentary",
    )
    mixed_m4a = mix_narration_and_ambience(
        narration_wav,
        ambience_wav,
        tmp_path / "v5_doc_mixed.m4a",
        duration_seconds=total_dur,
    )
    chapters_ass = generate_documentary_chapters_ass(
        [(0.0, 4.0, 1, "Awakening"), (4.0, 3.0, 2, "Thermal Realm"), (7.0, 3.0, 3, "Caldera Dusk")],
        tmp_path / "v5_chapters.ass",
        width=960,
        height=540,
    )
    out_doc = tmp_path / "v5_rendered_doc.mp4"
    render_documentary(
        [ch1_a, ch1_b, ch2_a, ch3_a],
        mixed_m4a,
        chapters_ass,
        out_doc,
        tmp_path / "v5_doc_work",
        total_duration=total_dur,
        width=960,
        height=540,
        chapter_clips=chapter_clips,
        chapter_specs=chapter_specs,
        xfade_seconds=0.5,
    )
    qc = verify_rendered_video(
        out_doc,
        expected_width=960,
        expected_height=540,
        min_duration=9.5,
        work_dir=tmp_path / "v5_doc_work",
    )
    assert qc["video_codec"] == "h264"
    assert qc["audio_codec"] == "aac"
    assert abs(qc["duration"] - total_dur) < 0.5


def test_e2e_v7_ambient_compilation_render_and_qc(tmp_path: Path) -> None:
    from campuncharted.audio_engine import generate_ambient_marathon_audio
    from campuncharted.video_engine import render_ambient_compilation

    clip_a = _make_synthetic_clip(tmp_path / "comp_a.mp4", width=960, height=540, duration=7.0, filter_src="testsrc2")
    clip_b = _make_synthetic_clip(tmp_path / "comp_b.mp4", width=960, height=540, duration=7.0, filter_src="smptehdbars")

    marathon_audio = generate_ambient_marathon_audio(
        tmp_path / "v7_comp_audio.m4a",
        18.0,
        mood="CAMPFIRE_NIGHT",
        seed_key="e2e_comp",
        tile_seconds=12.0,
    )
    assert marathon_audio.is_file() and marathon_audio.stat().st_size > 10_000

    out_mp4 = tmp_path / "v7_ambient_marathon.mp4"
    render_ambient_compilation(
        [clip_a, clip_b],
        marathon_audio,
        out_mp4,
        tmp_path / "v7_comp_work",
        total_duration=18.0,
        width=960,
        height=540,
        cycle_seconds=12.0,
        xfade_seconds=0.6,
    )
    qc = verify_rendered_video(
        out_mp4,
        expected_width=960,
        expected_height=540,
        min_duration=17.0,
        work_dir=tmp_path / "v7_comp_work",
    )
    assert qc["video_codec"] == "h264"
    assert qc["audio_codec"] == "aac"
    assert abs(qc["duration"] - 18.0) < 0.6


def test_e2e_v9a_mood_grading_sinusoidal_motion_fadeblack_and_editorial_cards(tmp_path: Path) -> None:
    from PIL import Image
    from campuncharted.video_engine import _concat_segments_xfade, _probe_segment_duration

    # 1. Mixed 0.5s fade + 0.6s fadeblack recursive tree xfade (batch_size=2 across 4 segments)
    seg_a = _make_synthetic_clip(tmp_path / "v9a_a.mp4", width=960, height=540, duration=4.5, filter_src="testsrc2")
    seg_b = _make_synthetic_clip(tmp_path / "v9a_b.mp4", width=960, height=540, duration=4.5, filter_src="smptehdbars")
    seg_c = _make_synthetic_clip(tmp_path / "v9a_c.mp4", width=960, height=540, duration=4.5, filter_src="rgbtestsrc")
    seg_d = _make_synthetic_clip(tmp_path / "v9a_d.mp4", width=960, height=540, duration=4.5, filter_src="testsrc2")
    mixed_trans = [("fade", 0.5), ("fadeblack", 0.6), ("fade", 0.5)]
    stitched = _concat_segments_xfade(
        [seg_a.local_path, seg_b.local_path, seg_c.local_path, seg_d.local_path],  # type: ignore[list-item]
        tmp_path / "v9a_mixed_xfade.mp4",
        tmp_path / "v9a_xf_work",
        transitions=mixed_trans,
        batch_size=2,
    )
    expected_mixed = (4 * 4.5) - (0.5 + 0.6 + 0.5)
    assert abs(_probe_segment_duration(stitched) - expected_mixed) < 0.35

    # 2. Mood-graded Documentary render with editorial dark-glass + gold-bar sliding chapter card
    doc_dur = 9.0
    narr = _make_synthetic_narration(tmp_path / "v9a_narr.wav", doc_dur)
    amb = generate_nature_soundscape(tmp_path / "v9a_amb.wav", doc_dur + 0.5, mood="ALPINE_WIND", include_hook_swell=False)
    mix = mix_narration_and_ambience(narr, amb, tmp_path / "v9a_mix.m4a", duration_seconds=doc_dur)
    ch_ass = generate_documentary_chapters_ass(
        [(0.0, 4.5, 1, "Cold Open Summit"), (4.5, 4.5, 2, "Glacial Fury")],
        tmp_path / "v9a_ch.ass",
        width=960,
        height=540,
    )
    doc_out = tmp_path / "v9a_doc.mp4"
    render_documentary(
        [seg_a, seg_b, seg_c],
        mix,
        ch_ass,
        doc_out,
        tmp_path / "v9a_doc_work",
        total_duration=doc_dur,
        width=960,
        height=540,
        chapter_clips=[[seg_a, seg_b], [seg_c, seg_d]],
        chapter_specs=[(0.0, 4.5), (4.5, 4.5)],
        xfade_seconds=0.5,
        chapter_xfade_seconds=0.6,
        mood="ALPINE_WIND",
    )
    qc_doc = verify_rendered_video(doc_out, expected_width=960, expected_height=540, min_duration=8.4, work_dir=tmp_path / "v9a_doc_work")
    assert qc_doc["video_codec"] == "h264"

    # Verify the gold vertical accent bar of the editorial lower-third card actually rendered on frame t=1.5s!
    card_png = tmp_path / "v9a_doc_card.png"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", "1.5", "-i", str(doc_out), "-frames:v", "1", str(card_png)],
        check=True,
    )
    with Image.open(card_png) as im:
        rgb = im.convert("RGB")
        # Scan left lower-third region for NatGeo gold accent stripe pixels (high R & G, low B)
        gold_pixels = sum(
            1
            for x in range(36, 56)
            for y in range(430, 505)
            if (p := rgb.getpixel((x, y)))[0] > 200 and p[1] > 160 and p[2] < 100
        )
    assert gold_pixels > 80, f"Expected gold editorial accent bar pixels on Documentary chapter card, found {gold_pixels}"

    # 3. Mood-graded Short with MarginV=625 kinetic pop-in captions + bundled Montserrat font + slow zoom-in modes
    p1 = _make_synthetic_clip(tmp_path / "v9a_p1.mp4", width=720, height=1280, duration=4.5, filter_src="testsrc2")
    p2 = _make_synthetic_clip(tmp_path / "v9a_p2.mp4", width=720, height=1280, duration=4.5, filter_src="smptehdbars")
    p3 = _make_synthetic_clip(tmp_path / "v9a_p3.mp4", width=720, height=1280, duration=4.5, filter_src="rgbtestsrc")
    short_dur = 6.0
    snarr = _make_synthetic_narration(tmp_path / "v9a_sn.wav", short_dur)
    samb = generate_nature_soundscape(tmp_path / "v9a_sa.wav", short_dur + 0.2, mood="CAMPFIRE_NIGHT", loop_snappy=True)
    smix = mix_narration_and_ambience(snarr, samb, tmp_path / "v9a_sm.m4a", duration_seconds=short_dur)
    words = build_word_timings("Never place wet river rocks near your campfire.", [], timeline_offset=0.0, clip_duration=short_dur - 0.1)
    beats = [BeatAudio(index=0, text="Never place wet river rocks near your campfire.", audio_path=snarr, start=0.0, duration=short_dur, words=words)]
    s_ass = generate_shorts_karaoke_ass(beats, tmp_path / "v9a_s.ass", pill_label="RULE #11", hook_banner="EXPLODING ROCKS", width=540, height=960)
    short_out = tmp_path / "v9a_short.mp4"
    render_short(
        [p1, p2, p3],
        smix,
        s_ass,
        short_out,
        tmp_path / "v9a_short_work",
        total_duration=short_dur,
        width=540,
        height=960,
        beat_clips=[[p1, p2, p3]],
        beat_specs=[(0.0, short_dur, True)],
        progress_color="0xFF453A",
        mood="CAMPFIRE_NIGHT",
    )
    qc_short = verify_rendered_video(short_out, expected_width=540, expected_height=960, min_duration=5.4, work_dir=tmp_path / "v9a_short_work")
    assert qc_short["video_codec"] == "h264"


