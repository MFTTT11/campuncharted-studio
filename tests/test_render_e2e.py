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


def test_e2e_v9b_map_zoom_archival_ken_burns_and_callout_overlays(tmp_path: Path) -> None:
    from PIL import Image, ImageDraw
    from campuncharted.graphics_engine import (
        compute_callout_safe_position,
        render_archival_photo_clip,
        render_callout_overlay_png,
        render_location_map_clip,
    )
    from campuncharted.video_engine import _probe_frame_metrics, _probe_segment_duration

    # 1. Real FFmpeg GPS Map Zoom-In Clip (offline procedural topo contour fallback, landscape + vertical)
    doc_map_mp4 = render_location_map_clip(
        51.4968,
        -115.9281,
        "Banff National Park",
        "Alberta, Canada",
        tmp_path / "v9b_doc_map.mp4",
        tmp_path / "v9b_doc_map_w",
        duration=4.8,
        width=960,
        height=540,
        accent_color=(255, 212, 59),
        allow_network=False,
    )
    assert doc_map_mp4.is_file()
    assert abs(_probe_segment_duration(doc_map_mp4) - 4.8) < 0.35
    map_metrics = _probe_frame_metrics(doc_map_mp4, 2.2, tmp_path / "v9b_map_probe.png")
    assert map_metrics is not None and map_metrics[0] > 15.0 and map_metrics[1] > 12.0

    short_map_mp4 = render_location_map_clip(
        63.1148,
        -151.1926,
        "Denali National Park",
        "",
        tmp_path / "v9b_short_map.mp4",
        tmp_path / "v9b_short_map_w",
        duration=2.0,
        width=540,
        height=960,
        accent_color=(255, 69, 58),
        allow_network=False,
    )
    assert short_map_mp4.is_file()
    assert abs(_probe_segment_duration(short_map_mp4) - 2.0) < 0.30

    # 2. Real FFmpeg Archival Photo Ken Burns Clip (1800x1100 synthetic nature scene + 'NPS · Public Domain' credit)
    raw_photo = tmp_path / "v9b_raw_nps.jpg"
    im_src = Image.new("RGB", (1800, 1100), (20, 44, 72))
    dr = ImageDraw.Draw(im_src)
    dr.rectangle([0, 0, 1800, 480], fill=(235, 168, 82))
    dr.polygon([(200, 1100), (740, 200), (1280, 1100)], fill=(224, 236, 246))
    dr.polygon([(780, 1100), (1320, 260), (1800, 1100)], fill=(182, 208, 228))
    dr.rectangle([0, 740, 1800, 1100], fill=(24, 152, 164))
    im_src.save(raw_photo, "JPEG", quality=92)

    archival_mp4 = render_archival_photo_clip(
        raw_photo,
        "NPS · Public Domain",
        tmp_path / "v9b_archival.mp4",
        tmp_path / "v9b_archival_w",
        duration=5.6,
        width=960,
        height=540,
    )
    assert archival_mp4.is_file()
    assert abs(_probe_segment_duration(archival_mp4) - 5.6) < 0.35
    arch_metrics = _probe_frame_metrics(archival_mp4, 2.8, tmp_path / "v9b_arch_probe.png")
    assert arch_metrics is not None and arch_metrics[0] > 35.0 and arch_metrics[1] > 20.0

    # 3. Full Documentary E2E with injected GPS map, archival Ken Burns photo, AND upper-right stat_callout PNG overlay
    seg_a = _make_synthetic_clip(tmp_path / "v9b_a.mp4", width=960, height=540, duration=7.0, filter_src="testsrc2")
    seg_b = _make_synthetic_clip(tmp_path / "v9b_b.mp4", width=960, height=540, duration=7.0, filter_src="smptehdbars")
    map_asset = MediaAsset(
        "v9b_map", "Editorial Map", "m1", "", "", "Banff Map", "CG", "PD", 960, 540, 4.8, local_path=doc_map_mp4
    )
    arch_asset = MediaAsset(
        "v9b_arch", "Wikimedia Commons", "a1", "", "", "Banff Archive", "NPS", "PD", 960, 540, 5.6, local_path=archival_mp4
    )

    doc_stat_png = render_callout_overlay_png(
        tmp_path / "v9b_doc_stat.png",
        mode="stat",
        value="231 MPH",
        label="RECORD SUMMIT WIND GUST",
        width=960,
        height=540,
        is_short=False,
    )
    with Image.open(doc_stat_png) as ds_im:
        dsw, dsh = ds_im.size
    dsx, dsy = compute_callout_safe_position(dsw, dsh, frame_w=960, frame_h=540, is_short=False, corner="top_right")

    doc_dur = 10.0
    dnarr = _make_synthetic_narration(tmp_path / "v9b_dn.wav", doc_dur)
    damb = generate_nature_soundscape(tmp_path / "v9b_da.wav", doc_dur + 0.5, mood="EPIC_DISCOVERY", include_hook_swell=False)
    dmix = mix_narration_and_ambience(dnarr, damb, tmp_path / "v9b_dm.m4a", duration_seconds=doc_dur)
    d_ass = generate_documentary_chapters_ass(
        [(0.0, 5.0, 1, "Cold Open"), (5.0, 5.0, 2, "Glacial Valley")],
        tmp_path / "v9b_doc.ass",
        width=960,
        height=540,
    )
    doc_out = tmp_path / "v9b_doc_master.mp4"
    render_documentary(
        [seg_a, seg_b],
        dmix,
        d_ass,
        doc_out,
        tmp_path / "v9b_doc_render",
        total_duration=doc_dur,
        width=960,
        height=540,
        chapter_clips=[[seg_a], [seg_b]],
        chapter_specs=[(0.0, 5.0), (5.0, 5.0)],
        xfade_seconds=0.5,
        chapter_xfade_seconds=0.6,
        mood="EPIC_DISCOVERY",
        map_asset=map_asset,
        archival_assets={1: arch_asset},
        callout_overlays=[(doc_stat_png, 2.0, 5.0, dsx, dsy)],
    )
    qc_doc = verify_rendered_video(doc_out, expected_width=960, expected_height=540, min_duration=9.3, work_dir=tmp_path / "v9b_doc_render")
    assert qc_doc["video_codec"] == "h264"

    # Confirm the gold telemetry stat card rendered at t=3.5s inside upper-right safe corner
    doc_ov_frame = tmp_path / "v9b_doc_ov.png"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", "3.5", "-i", str(doc_out), "-frames:v", "1", str(doc_ov_frame)],
        check=True,
    )
    with Image.open(doc_ov_frame) as im:
        rgb = im.convert("RGB")
        gold_stat_px = sum(
            1
            for x in range(dsx, min(960, dsx + dsw))
            for y in range(dsy, min(540, dsy + dsh))
            if (p := rgb.getpixel((x, y)))[0] > 200 and p[1] > 160 and p[2] < 95
        )
    assert gold_stat_px > 120, f"Expected gold telemetry stat pixels in upper-right corner, found {gold_stat_px}"

    # 4. Full Short E2E with injected 2.0s vertical GPS map anchor AND Shorts ✗ / ✓ survival callout card
    p1 = _make_synthetic_clip(tmp_path / "v9b_p1.mp4", width=720, height=1280, duration=4.5, filter_src="testsrc2")
    p2 = _make_synthetic_clip(tmp_path / "v9b_p2.mp4", width=720, height=1280, duration=4.5, filter_src="smptehdbars")
    short_map_asset = MediaAsset(
        "v9b_smap", "Editorial Map", "ms1", "", "", "Denali Map", "CG", "PD", 540, 960, 2.0, local_path=short_map_mp4
    )
    vs_png = render_callout_overlay_png(
        tmp_path / "v9b_short_vs.png",
        mode="vs",
        wrong="WET RIVER ROCKS",
        right="DRY GRANITE RING",
        width=540,
        height=960,
        is_short=True,
    )
    with Image.open(vs_png) as vi:
        vw, vh = vi.size
    vx, vy = compute_callout_safe_position(vw, vh, frame_w=540, frame_h=960, is_short=True)

    s_dur = 6.5
    snarr = _make_synthetic_narration(tmp_path / "v9b_sn.wav", s_dur)
    samb = generate_nature_soundscape(tmp_path / "v9b_sa.wav", s_dur + 0.2, mood="ALPINE_WIND", loop_snappy=True)
    smix = mix_narration_and_ambience(snarr, samb, tmp_path / "v9b_sm.m4a", duration_seconds=s_dur)
    b0_w = build_word_timings("Never camp in Denali without a dry ring.", [], timeline_offset=0.0, clip_duration=3.0)
    b1_w = build_word_timings("Wet stones explode from steam.", [], timeline_offset=3.2, clip_duration=3.0)
    s_beats = [
        BeatAudio(index=0, text="Never camp in Denali without a dry ring.", audio_path=snarr, start=0.0, duration=3.2, words=b0_w),
        BeatAudio(index=1, text="Wet stones explode from steam.", audio_path=snarr, start=3.2, duration=3.3, words=b1_w),
    ]
    s_ass = generate_shorts_karaoke_ass(s_beats, tmp_path / "v9b_short.ass", pill_label="RULE #12", hook_banner="EXPLODING ROCKS", width=540, height=960)
    short_out = tmp_path / "v9b_short_master.mp4"
    render_short(
        [p1, p2],
        smix,
        s_ass,
        short_out,
        tmp_path / "v9b_short_render",
        total_duration=s_dur,
        width=540,
        height=960,
        beat_clips=[[p1], [p2]],
        beat_specs=[(0.0, 3.2, True), (3.2, 3.3, False)],
        progress_color="0xFF453A",
        mood="ALPINE_WIND",
        map_anchor=(1, short_map_asset),
        callout_overlays=[(vs_png, 1.5, 3.1, vx, vy)],
    )
    qc_short = verify_rendered_video(short_out, expected_width=540, expected_height=960, min_duration=5.9, work_dir=tmp_path / "v9b_short_render")
    assert qc_short["video_codec"] == "h264"

    # Confirm vector green ✓ badge pixels appear inside Shorts safe zone at t=2.3s
    sh_ov_frame = tmp_path / "v9b_short_ov.png"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", "2.3", "-i", str(short_out), "-frames:v", "1", str(sh_ov_frame)],
        check=True,
    )
    with Image.open(sh_ov_frame) as im:
        rgb = im.convert("RGB")
        green_check_px = sum(
            1
            for x in range(vx, min(540, vx + vw))
            for y in range(vy, min(960, vy + vh))
            if (p := rgb.getpixel((x, y)))[1] > 160 and p[0] < 95 and p[2] < 130
        )
    assert green_check_px > 60, f"Expected green ✓ badge pixels on Shorts vs callout card, found {green_check_px}"


def test_e2e_v10_fast_cut_short_loop_trim_and_doc_cold_open_swell(tmp_path: Path) -> None:
    from campuncharted.audio_engine import (
        BeatAudio,
        _trim_silence_and_convert,
        build_word_timings,
        generate_nature_soundscape,
        mix_narration_and_ambience,
        probe_audio_duration,
    )
    from campuncharted.subtitle_engine import (
        generate_documentary_chapters_ass,
        generate_shorts_karaoke_ass,
    )
    from campuncharted.video_engine import render_short, verify_rendered_video

    # 1. Verify tight_tail=True trims low-level (-38dB) loop-ending breath tail more aggressively than standard -42dB
    tail_src = tmp_path / "loop_tail_test.mp3"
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
            "sine=frequency=440:duration=1.2:sample_rate=44100,volume=2.5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:duration=0.45:sample_rate=44100,volume=0.095",
            "-filter_complex",
            "[0:a][1:a]concat=n=2:v=0:a=1",
            str(tail_src),
        ],
        check=True,
    )
    dur_standard, _ = _trim_silence_and_convert(tail_src, tmp_path / "std.wav", tight_tail=False)
    dur_tight, _ = _trim_silence_and_convert(tail_src, tmp_path / "tight.wav", tight_tail=True)
    assert dur_tight < dur_standard - 0.25, f"Expected tight_tail ({dur_tight:.2f}s) < standard ({dur_standard:.2f}s)"

    # 2. Verify Documentary CHAPTER 01 lower-third delays to 3.6s on real >=15s cold-open chapters
    doc_ass = generate_documentary_chapters_ass(
        [(0.0, 42.0, 1, "The Hidden Flood Trap"), (42.55, 180.0, 2, "Forces Beneath Zion")],
        tmp_path / "v10_doc_chapters.ass",
        width=1280,
        height=720,
    )
    ass_text = doc_ass.read_text(encoding="utf-8")
    assert "0:00:03.60,0:00:08.00,ChapterKicker" in ass_text
    assert "0:00:42.90,0:00:47.30,ChapterKicker" in ass_text

    # 3. Verify Documentary cold-open soundscape with include_hook_swell=True renders clean stereo audio
    doc_amb = generate_nature_soundscape(
        tmp_path / "v10_doc_swell.wav",
        5.0,
        mood="CANYON_BREEZE",
        include_hook_swell=True,
        format_type="documentary",
    )
    assert doc_amb.is_file() and probe_audio_duration(doc_amb) >= 4.8

    # 4. Verify V10 fast-cut Short render (1.90s max_shot_seconds + tight +0.03s loop seam)
    c1 = _make_synthetic_clip(tmp_path / "v10_c1.mp4", width=720, height=1280, duration=4.5, filter_src="testsrc2")
    c2 = _make_synthetic_clip(tmp_path / "v10_c2.mp4", width=720, height=1280, duration=4.5, filter_src="smptehdbars")
    c3 = _make_synthetic_clip(tmp_path / "v10_c3.mp4", width=720, height=1280, duration=4.5, filter_src="rgbtestsrc")

    s_dur = 5.2
    snarr = _make_synthetic_narration(tmp_path / "v10_sn.wav", s_dur)
    samb = generate_nature_soundscape(tmp_path / "v10_sa.wav", s_dur + 0.15, mood="CAMPFIRE_NIGHT", include_hook_swell=True, loop_snappy=True)
    smix = mix_narration_and_ambience(snarr, samb, tmp_path / "v10_sm.m4a", duration_seconds=s_dur)
    w0 = build_word_timings("Never put wet creek stones near fire.", [], timeline_offset=0.0, clip_duration=2.5)
    w1 = build_word_timings("Toss one soaked stone in and...", [], timeline_offset=2.6, clip_duration=2.5)
    beats = [
        BeatAudio(index=0, text="Never put wet creek stones near fire.", audio_path=snarr, start=0.0, duration=2.6, words=w0),
        BeatAudio(index=1, text="Toss one soaked stone in and...", audio_path=snarr, start=2.6, duration=2.6, words=w1),
    ]
    s_ass = generate_shorts_karaoke_ass(beats, tmp_path / "v10_s.ass", pill_label="RULE #07", hook_banner="EXPLODING ROCKS", width=540, height=960)
    out_short = tmp_path / "v10_short.mp4"
    render_short(
        [c1, c2, c3],
        smix,
        s_ass,
        out_short,
        tmp_path / "v10_render",
        total_duration=s_dur,
        width=540,
        height=960,
        beat_clips=[[c1, c2], [c3, c1]],
        beat_specs=[(0.0, 2.6, True), (2.6, 2.6, False)],
        progress_color="0xFF453A",
        mood="CAMPFIRE_NIGHT",
    )
    qc = verify_rendered_video(out_short, expected_width=540, expected_height=960, min_duration=4.9, work_dir=tmp_path / "v10_render")
    assert qc["video_codec"] == "h264"
    # Tight loop seam: rendered master has no sluggish tail bloat beyond total_duration + 0.15s
    assert abs(qc["duration"] - s_dur) <= 0.16, f"Expected tight loop duration ~{s_dur}s, got {qc['duration']}s"




