"""Command-line interface and orchestration pipelines for CampUncharted Studio v2."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .analytics_engine import run_analytics_optimization
from .audio_engine import (
    generate_ambient_marathon_audio,
    generate_nature_soundscape,
    mix_narration_and_ambience,
    synthesize_narration_beats,
)
from .config import (
    ApiCredentials,
    CATEGORY_TRAVEL_EVENTS,
    CHANNEL_HANDLE,
    COMPILATION_DEFAULT_MINUTES,
    COMPILATION_MAX_MINUTES,
    COMPILATION_MIN_MINUTES,
    DEFAULT_SERIES_WEIGHTS,
    DOC_CHAPTER_GAP_SECONDS,
    DOC_HEIGHT,
    DOC_TTS_PITCH,
    DOC_TTS_RATE,
    DOC_WIDTH,
    DOCUMENTARY_VOICES_EN,
    SHORTS_BEAT_GAP_SECONDS,
    SHORTS_DAILY_LIMIT,
    SHORTS_HEIGHT,
    SHORTS_TTS_PITCH,
    SHORTS_TTS_RATE,
    SHORTS_VOICES_EN,
    SHORTS_WIDTH,
    StudioPaths,
    THUMBNAIL_REFRESH_COOLDOWN_DAYS,
)
from .content_engine import (
    build_compilation_description,
    build_documentary_description,
    build_short_description,
    configure_model_cooldown_store,
    generate_documentary_script,
    generate_short_script,
)
from PIL import Image

from .fact_researcher import extract_coordinates_from_sources, research_topic
from .graphics_engine import (
    compute_callout_safe_position,
    download_archival_photo,
    render_archival_photo_clip,
    render_callout_overlay_png,
    render_location_map_clip,
    search_wikimedia_photos,
)
from .media_engine import MediaAsset, fetch_beat_synced_clips, fetch_chapter_synced_clips, fetch_clips_for_queries
from .state_store import StateStore, atomic_write_json, content_hash, normalize_key, read_json
from .subtitle_engine import (
    beats_to_srt_cues,
    generate_documentary_chapters_ass,
    generate_shorts_karaoke_ass,
    is_danger_hook,
    write_srt,
)
from .thumbnail_engine import (
    build_photo_search_queries,
    configure_image_cooldown_store,
    extract_best_frame,
    generate_thumbnail,
    resolve_thumbnail_background,
)
from .topic_catalog import (
    COMPILATION_THEMES,
    DOCUMENTARY_TOPICS,
    SHORT_TOPICS,
    get_latest_uploaded_documentary,
    pick_next_compilation_theme,
    pick_next_documentary_topic,
    pick_next_short_topic,
)
from .video_engine import render_ambient_compilation, render_documentary, render_short, verify_rendered_video
from .youtube_engine import (
    add_to_documentary_playlist,
    build_youtube_clients,
    check_remote_duplicate,
    enqueue_video_for_post_processing,
    post_engagement_comment,
    process_subtitle_queue,
    record_reserved_slot,
    reserve_publish_slot,
    set_custom_thumbnail,
    upload_video_resumable,
    verify_channel_ownership,
)


_LOCATION_STOP_WORDS = frozenset(
    {
        "national",
        "park",
        "state",
        "forest",
        "wilderness",
        "trail",
        "mountain",
        "mountains",
        "mount",
        "lake",
        "river",
        "canyon",
        "desert",
        "island",
        "valley",
        "the",
        "of",
        "in",
        "and",
        "north",
        "south",
        "east",
        "west",
    }
)


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", normalize_key(value)).strip("_")[:48] or "video"


def _find_location_beat_index(beat_texts: list[str], location_name: str) -> int:
    """Pick the beat index mentioning `location_name` for a Short's 1.8-2.2s map anchor (preserving beat 0 hook)."""
    if not beat_texts:
        return 0
    if len(beat_texts) == 1:
        return 0

    all_tokens = [tok for tok in re.findall(r"[a-z0-9]+", str(location_name or "").lower()) if len(tok) >= 3]
    specific_tokens = [tok for tok in all_tokens if tok not in _LOCATION_STOP_WORDS] or all_tokens

    best_idx: int | None = None
    best_score = 0
    # Prefer beats 1..N-2 so beat 0 keeps its scroll-stopping nature hook and the finale keeps its visual payoff
    candidate_range = list(range(1, max(2, len(beat_texts) - 1)))
    if len(beat_texts) - 1 not in candidate_range and len(beat_texts) > 1:
        candidate_range.append(len(beat_texts) - 1)

    for idx in candidate_range:
        lower_text = str(beat_texts[idx] or "").lower()
        score = sum(1 for tok in specific_tokens if re.search(rf"\b{re.escape(tok)}\b", lower_text))
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx is not None:
        return best_idx
    return min(1, len(beat_texts) - 1)


def _select_archival_chapter_indices(num_chapters: int, max_photos: int = 3) -> list[int]:
    """Select strategic 0-based documentary chapter indices for real archival Ken Burns photo inserts."""
    n = int(num_chapters)
    limit = max(0, int(max_photos))
    if n <= 0 or limit <= 0:
        return []
    if n == 8 and limit == 3:
        return [1, 4, 6]
    if n <= 2:
        return [n - 1][:limit]
    # Skip Ch 0 (fast curiosity cold open) and prefer middle/late story chapters before the final closing outro
    pool = list(range(1, n - 1)) if n >= 4 else list(range(1, n))
    if len(pool) <= limit:
        return pool
    picks: list[int] = []
    for k in range(limit):
        pos = int(round(k * (len(pool) - 1) / max(1, limit - 1))) if limit > 1 else len(pool) // 2
        idx = pool[pos]
        if idx not in picks:
            picks.append(idx)
    return picks


def cmd_produce_short(args: argparse.Namespace, paths: StudioPaths, creds: ApiCredentials) -> int:
    paths.ensure_dirs()
    store = StateStore(paths.state_dir)
    if getattr(args, "respect_daily_limit", False) and not args.dry_run:
        created_today = store.count_shorts_created_today()
        if created_today >= SHORTS_DAILY_LIMIT:
            print(
                f"[SHORT] Daily target already met ({created_today}/{SHORTS_DAILY_LIMIT} Shorts published today UTC); "
                "catch-up cron exiting cleanly.",
                flush=True,
            )
            return 0
    configure_model_cooldown_store(store)
    configure_image_cooldown_store(store)

    topic = pick_next_short_topic(
        store,
        series_override=args.series or "",
        topic_override=args.topic or "",
    )
    print(f"[SHORT] Selected topic: {topic.topic_id} | series={topic.series} | subject={topic.subject}", flush=True)

    sources = research_topic(
        topic.subject,
        wiki_titles=topic.wiki_titles,
        official_urls=topic.official_urls,
        cache_dir=paths.cache_dir,
    )
    print(f"[SHORT] Grounded reference sources: {len(sources)}", flush=True)

    insights = store.get_channel_insights()
    known_hashes = store.get_content_hashes()
    series_number = store.next_series_episode_number(topic.series)
    recent_short_titles = store.recent_titles(format_type="short", limit=3)
    script = generate_short_script(
        topic,
        sources,
        api_key=creds.gemini_api_key,
        insights=insights,
        series_number=series_number,
        recent_titles=recent_short_titles,
    )
    digest = content_hash([topic.topic_id, script.title] + [b.narration for b in script.beats])
    if digest in known_hashes:
        print(f"[SHORT] Script content hash collided with prior upload; regenerating with fresh angle...", flush=True)
        script = generate_short_script(
            topic,
            sources,
            api_key=creds.gemini_api_key,
            insights=insights,
            freshness_note="Use a completely different hook, phrasing, and concrete fact angle than previous scripts.",
            series_number=series_number,
            recent_titles=recent_short_titles,
        )
        digest = content_hash([topic.topic_id, script.title] + [b.narration for b in script.beats])
    print(
        f"[SHORT] Script ready: '{script.title}' [{script.pill_label}] ({len(script.beats)} beats, "
        f"{sum(len(b.narration.split()) for b in script.beats)} words)",
        flush=True,
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    slug = _slugify(topic.topic_id)
    run_work = paths.work_dir / f"short_{stamp}_{slug}"
    run_work.mkdir(parents=True, exist_ok=True)

    # 1. Voiceover + exact WordBoundary timings
    narration_wav, beats, audio_duration = synthesize_narration_beats(
        [b.narration for b in script.beats],
        run_work,
        voices=SHORTS_VOICES_EN,
        rate=SHORTS_TTS_RATE,
        pitch=SHORTS_TTS_PITCH,
        gap_seconds=SHORTS_BEAT_GAP_SECONDS,
    )
    print(f"[SHORT] Narration synthesized: {audio_duration:.2f}s across {len(beats)} beats", flush=True)

    # 2. Procedural deep cinematic sub-bass/string score (or assets/music/ bed) + beat-synced whoosh/riser SFX + -14 LUFS
    beat_timestamps = [b.start for b in beats]
    ambience_wav = generate_nature_soundscape(
        run_work / "audio" / "ambience.wav",
        audio_duration + 0.2,
        mood=topic.mood,
        include_hook_swell=True,
        loop_snappy=True,
        beat_timestamps=beat_timestamps,
        music_dir=paths.music_dir,
        format_type="short",
        seed_key=topic.topic_id,
    )
    mixed_audio = mix_narration_and_ambience(
        narration_wav,
        ambience_wav,
        run_work / "audio" / "mixed.m4a",
        duration_seconds=audio_duration,
        ambience_volume=0.25,
    )

    # 3. Karaoke ASS (1-2 word bursts + alert highlights) + clean 0.0-1.35s Hook Banner + English SRT
    ass_path = generate_shorts_karaoke_ass(
        beats,
        run_work / "captions.ass",
        pill_label=script.pill_label,
        hook_banner=script.thumbnail_hook,
        width=SHORTS_WIDTH,
        height=SHORTS_HEIGHT,
    )
    srt_cues = beats_to_srt_cues(beats)
    write_srt(srt_cues, paths.output_dir / f"{stamp}_{slug}.en.srt")

    # 4. Beat-synced, urban/car-filtered, brightness-verified portrait stock footage (2 distinct clips on hook & long beats -> zero jump-cuts)
    beat_clips = fetch_beat_synced_clips(
        [b.visual_query for b in script.beats],
        orientation="portrait",
        work_dir=run_work,
        creds=creds,
        store=store,
        fallback_queries=topic.visual_queries,
        clips_per_beat=1,
        hook_clips=2,
        beat_durations=[b.duration for b in beats],
    )
    clips = list({c.asset_key: c for bucket in beat_clips for c in bucket}.values())
    if len(clips) < 2:
        raise RuntimeError(f"Insufficient stock clips fetched ({len(clips)}). Check PEXELS_API_KEY / PIXABAY_API_KEY.")

    beat_specs = [
        (
            b_audio.start,
            b_audio.duration + (SHORTS_BEAT_GAP_SECONDS if idx < len(beats) - 1 else 0.0),
            bool(script.beats[idx].punch_zoom) if idx < len(script.beats) else False,
        )
        for idx, b_audio in enumerate(beats)
    ]

    # 4b. V9-B Optional editorial GPS map anchor (location Shorts) + safe-zone survival/telemetry callout card (never fails render)
    graphics_dir = run_work / "graphics"
    map_anchor: tuple[int, MediaAsset] | None = None
    map_window: tuple[float, float] | None = None
    if topic.location_name.strip():
        try:
            coords = extract_coordinates_from_sources(sources)
            if coords is not None:
                lat, lon = coords
                loc_beat_idx = _find_location_beat_index([b.narration for b in script.beats], topic.location_name)
                accent_rgb = (255, 69, 58) if is_danger_hook(script.thumbnail_hook) else (255, 212, 59)
                map_mp4 = render_location_map_clip(
                    lat,
                    lon,
                    topic.location_name,
                    "",
                    graphics_dir / "short_map_anchor.mp4",
                    graphics_dir / "short_map_work",
                    duration=2.0,
                    width=SHORTS_WIDTH,
                    height=SHORTS_HEIGHT,
                    accent_color=accent_rgb,
                    zoom_level=8,
                )
                map_asset = MediaAsset(
                    asset_key=f"editorial_map:{topic.topic_id}",
                    provider="Editorial Map",
                    asset_id=topic.topic_id,
                    download_url="",
                    page_url="",
                    title=f"GPS Map — {topic.location_name}",
                    author="CampUncharted Graphics",
                    license_name="Public Domain",
                    width=SHORTS_WIDTH,
                    height=SHORTS_HEIGHT,
                    duration=2.0,
                    local_path=map_mp4,
                )
                map_anchor = (loc_beat_idx, map_asset)
                if loc_beat_idx < len(beats):
                    map_window = (beats[loc_beat_idx].start, beats[loc_beat_idx].start + 2.25)
        except Exception as exc:
            print(f"[SHORT] V9-B map anchor skipped gracefully: {exc}", flush=True)
            map_anchor = None
            map_window = None

    short_callouts: list[tuple[Path, float, float, int, int]] = []
    if script.visual_callout is not None and beats:
        try:
            vc = script.visual_callout
            callout_beat_idx = max(1, min(len(beats) - 1, int(vc.target_beat)))
            # Avoid stacking the Shorts callout card on the same beat as the GPS Map HUD
            if map_anchor is not None and callout_beat_idx == map_anchor[0] and len(beats) > 2:
                alt_candidates = [idx for idx in (callout_beat_idx + 1, callout_beat_idx - 1) if 1 <= idx < len(beats)]
                if alt_candidates:
                    callout_beat_idx = alt_candidates[0]
            b_target = beats[callout_beat_idx]
            ov_start = max(1.55, b_target.start + 0.08)
            ov_end = min(audio_duration - 0.35, max(ov_start + 2.2, b_target.start + b_target.duration + 0.20))
            if map_window is not None:
                m_start, m_end = map_window
                if ov_start < m_end and ov_end > m_start:
                    if m_end + 1.8 < audio_duration - 0.35:
                        ov_start = max(ov_start, m_end + 0.15)
                        ov_end = min(audio_duration - 0.35, max(ov_end, ov_start + 2.2))
                    elif m_start - 1.8 > 1.55:
                        ov_end = min(ov_end, m_start - 0.15)
            if ov_end > ov_start + 1.1:
                callout_png = render_callout_overlay_png(
                    graphics_dir / "short_callout.png",
                    mode=vc.mode,
                    value=vc.value,
                    label=vc.label,
                    wrong=vc.wrong,
                    right=vc.right,
                    width=SHORTS_WIDTH,
                    height=SHORTS_HEIGHT,
                    is_short=True,
                )
                with Image.open(callout_png) as card_im:
                    cw, ch_h = card_im.size
                cx, cy = compute_callout_safe_position(
                    cw,
                    ch_h,
                    frame_w=SHORTS_WIDTH,
                    frame_h=SHORTS_HEIGHT,
                    is_short=True,
                )
                short_callouts.append((callout_png, round(ov_start, 3), round(ov_end, 3), cx, cy))
                print(
                    f"[SHORT] V9-B callout card ({vc.mode}) scheduled at {ov_start:.1f}-{ov_end:.1f}s (pos={cx},{cy})",
                    flush=True,
                )
        except Exception as exc:
            print(f"[SHORT] V9-B visual callout skipped gracefully: {exc}", flush=True)
            short_callouts = []

    # 5. Pure-FFmpeg 1080x1920 master render (beat-synced cuts + punch-zoom + completion progress bar) + QC
    out_mp4 = paths.output_dir / f"{stamp}_{slug}_short.mp4"
    bar_color = "0xFF453A" if is_danger_hook(script.thumbnail_hook) else "0xFFD43B"
    render_short(
        clips,
        mixed_audio,
        ass_path,
        out_mp4,
        run_work,
        total_duration=audio_duration,
        width=SHORTS_WIDTH,
        height=SHORTS_HEIGHT,
        beat_clips=beat_clips,
        beat_specs=beat_specs,
        progress_color=bar_color,
        mood=topic.mood,
        map_anchor=map_anchor,
        callout_overlays=short_callouts or None,
    )
    qc = verify_rendered_video(
        out_mp4,
        expected_width=SHORTS_WIDTH,
        expected_height=SHORTS_HEIGHT,
        min_duration=14.0,
        work_dir=run_work,
    )
    print(f"[SHORT] QC PASSED: {qc}", flush=True)

    # 6. High-CTR vertical cover thumbnail (AI scene -> 4K Stock Photo -> clean stitched video frame fallback)
    clean_thumb_source = run_work / "short_stitched.mp4"
    short_photo_queries = tuple(dict.fromkeys([*topic.visual_queries, *(b.visual_query for b in script.beats[:2])]))
    thumb_bg, thumb_source = resolve_thumbnail_background(
        work_dir=run_work,
        title=script.title,
        subject=topic.subject,
        hook_text=script.thumbnail_hook,
        format_type="short",
        mood=topic.mood,
        api_key=creds.gemini_api_key,
        pexels_api_key=creds.pexels_api_key,
        pixabay_api_key=creds.pixabay_api_key,
        place_label=topic.location_name,
        visual_queries=short_photo_queries,
        fallback_video=clean_thumb_source if clean_thumb_source.is_file() else out_mp4,
        sample_count=7,
        store=store,
    )
    thumb_jpg = paths.output_dir / f"{stamp}_{slug}_short.jpg"
    generate_thumbnail(
        thumb_bg,
        thumb_jpg,
        hook_text=script.thumbnail_hook,
        sub_label=script.pill_label,
        format_type="short",
    )

    featured_doc = get_latest_uploaded_documentary(store)
    description = build_short_description(script, topic, sources, featured_documentary=featured_doc)
    pinned_comment = script.pinned_comment
    if topic.related_video_id and CHANNEL_HANDLE.lower() not in pinned_comment.lower():
        doc_label = topic.related_video_title or topic.location_name or "Full Documentary"
        pinned_comment = (
            f'{pinned_comment} Full documentary on {CHANNEL_HANDLE} — tap our channel icon below to watch "{doc_label}"!'
        ).strip()

    manifest: dict[str, Any] = {
        "format": "short",
        "topic_id": topic.topic_id,
        "series": topic.series,
        "series_badge": script.pill_label,
        "related_video_id": topic.related_video_id,
        "title": script.title,
        "thumbnail_hook": script.thumbnail_hook,
        "thumbnail_source": thumb_source,
        "description": description,
        "pinned_comment": pinned_comment,
        "tags": script.tags,
        "qc": qc,
        "video_file": out_mp4.name,
        "thumbnail_file": thumb_jpg.name,
        "dry_run": bool(args.dry_run),
    }

    if args.dry_run:
        atomic_write_json(paths.output_dir / f"{stamp}_{slug}_meta.json", manifest)
        print(f"[SHORT] Dry-run complete. Artifacts saved in {paths.output_dir}", flush=True)
        return 0

    # 7. Verified YouTube upload + scheduling + post-processing
    youtube, _ = build_youtube_clients(creds, local_token_path=paths.repo_root / "token.json")
    channel_info = verify_channel_ownership(youtube, creds.expected_channel_id)
    print(f"[YOUTUBE] Channel lock verified: {channel_info['title']} ({channel_info['channel_id']})", flush=True)

    dup_id = check_remote_duplicate(youtube, channel_info["uploads_playlist"], script.title)
    is_duplicate = bool(dup_id)
    if dup_id:
        print(f"[YOUTUBE] Duplicate already uploaded ({dup_id}); preserving existing state without re-uploading.", flush=True)
        video_id = dup_id
        publish_at = None
        comment_posted = True
    else:
        publish_at = reserve_publish_slot(store, format_type="short", publish_now=args.publish_now)
        video_id = upload_video_resumable(
            youtube,
            out_mp4,
            title=script.title,
            description=description,
            tags=script.tags,
            category_id=topic.category_id,
            publish_at=publish_at,
        )
        print(f"[YOUTUBE] Uploaded Short: https://youtube.com/shorts/{video_id} (publishAt={publish_at or 'PUBLIC'})", flush=True)
        set_custom_thumbnail(youtube, video_id, thumb_jpg)
        comment_posted = False
        if not publish_at:
            comment_posted = post_engagement_comment(youtube, video_id, pinned_comment)
        record_reserved_slot(store, publish_at=publish_at, format_type="short", video_id=video_id, title=script.title)

    # Persist durable state (avoid duplicating topic history or overwriting subtitle progress on remote duplicate)
    already_recorded = any(str(row.get("video_id", "")) == video_id for row in store.get_topic_history())
    if not already_recorded:
        store.record_topic(
            topic_id=topic.topic_id,
            series=topic.series,
            title=script.title,
            video_id=video_id,
            duration_seconds=qc["duration"],
            format_type="short",
        )
    if topic.location_name:
        store.record_uploaded_location(topic.location_name)
    store.record_used_media_ids([c.asset_key for c in clips])
    store.record_content_hash(digest)
    if not is_duplicate:
        enqueue_video_for_post_processing(
            store,
            video_id=video_id,
            title=script.title,
            description=description,
            cues=srt_cues,
            pinned_comment=pinned_comment,
            comment_posted=comment_posted,
            publish_at=publish_at,
        )

    if not args.skip_i18n:
        i18n_stats = process_subtitle_queue(youtube, store, creds, run_work, max_captions=1)
        print(f"[I18N] Subtitle/localization pass: {i18n_stats}", flush=True)

    manifest["video_id"] = video_id
    manifest["publish_at"] = publish_at
    atomic_write_json(paths.output_dir / f"{stamp}_{slug}_meta.json", manifest)
    shutil.rmtree(run_work, ignore_errors=True)
    return 0


def cmd_produce_doc(args: argparse.Namespace, paths: StudioPaths, creds: ApiCredentials) -> int:
    paths.ensure_dirs()
    store = StateStore(paths.state_dir)
    configure_model_cooldown_store(store)
    configure_image_cooldown_store(store)

    topic = pick_next_documentary_topic(store, place_override=args.place or "")
    print(f"[DOC] Selected documentary: {topic.place} ({topic.region})", flush=True)

    sources = research_topic(
        topic.place,
        wiki_titles=(topic.wiki_title,),
        official_urls=(topic.official_url,) if topic.official_url else (),
        cache_dir=paths.cache_dir,
    )
    print(f"[DOC] Grounded reference sources: {len(sources)}", flush=True)

    insights = store.get_channel_insights()
    known_hashes = store.get_content_hashes()
    recent_doc_titles = store.recent_titles(format_type="documentary", limit=2)
    script = generate_documentary_script(
        topic,
        sources,
        api_key=creds.gemini_api_key,
        insights=insights,
        recent_titles=recent_doc_titles,
    )
    digest = content_hash([topic.slug, script.title] + [c.narration for c in script.chapters])
    if digest in known_hashes:
        print(f"[DOC] Documentary content hash collided with prior upload; regenerating with fresh angle...", flush=True)
        script = generate_documentary_script(
            topic,
            sources,
            api_key=creds.gemini_api_key,
            insights=insights,
            freshness_note="Approach this destination from a completely fresh seasonal, ecological, and historical narrative angle.",
            recent_titles=recent_doc_titles,
        )
        digest = content_hash([topic.slug, script.title] + [c.narration for c in script.chapters])
    print(f"[DOC] Script ready: '{script.title}' ({len(script.chapters)} chapters)", flush=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    slug = _slugify(topic.slug)
    run_work = paths.work_dir / f"doc_{stamp}_{slug}"
    run_work.mkdir(parents=True, exist_ok=True)

    # 1. Chapter narration synthesis
    narration_wav, beats, audio_duration = synthesize_narration_beats(
        [ch.narration for ch in script.chapters],
        run_work,
        voices=DOCUMENTARY_VOICES_EN,
        rate=DOC_TTS_RATE,
        pitch=DOC_TTS_PITCH,
        gap_seconds=DOC_CHAPTER_GAP_SECONDS,
    )
    print(f"[DOC] Narration synthesized: {audio_duration / 60.0:.2f} min across {len(beats)} chapters", flush=True)

    # 2. Deep cinematic sub-bass/string score (with cold-open tension swell at t=0.0s) + ducking + -14 LUFS loudness
    ambience_wav = generate_nature_soundscape(
        run_work / "audio" / "doc_ambience.wav",
        audio_duration + 1.0,
        mood=topic.mood,
        include_hook_swell=True,
        music_dir=paths.music_dir,
        format_type="documentary",
        seed_key=topic.slug,
    )
    mixed_audio = mix_narration_and_ambience(
        narration_wav,
        ambience_wav,
        run_work / "audio" / "doc_mixed.m4a",
        duration_seconds=audio_duration,
        ambience_volume=0.25,
    )

    # 3. Chapter timestamps, lower-third ASS, and full English SRT
    chapter_timestamps: list[tuple[float, str]] = []
    ass_chapters: list[tuple[float, float, int, str]] = []
    chapter_specs: list[tuple[float, float]] = []
    for idx, (ch, beat) in enumerate(zip(script.chapters, beats), start=1):
        chapter_timestamps.append((beat.start, ch.chapter_title))
        ass_chapters.append((beat.start, beat.duration, idx, ch.chapter_title))
        chapter_specs.append((beat.start, beat.duration + (DOC_CHAPTER_GAP_SECONDS if idx < len(beats) else 0.0)))

    chapters_ass = generate_documentary_chapters_ass(
        ass_chapters,
        run_work / "chapters.ass",
        width=DOC_WIDTH,
        height=DOC_HEIGHT,
    )
    srt_cues = beats_to_srt_cues(beats, max_words_per_cue=14)
    write_srt(srt_cues, paths.output_dir / f"{stamp}_{slug}_doc.en.srt")

    # 4. Chapter-synced, car/city-filtered landscape footage across Pexels, Pixabay, and Wikimedia Commons
    chapter_clips = fetch_chapter_synced_clips(
        [ch.visual_queries for ch in script.chapters],
        orientation="landscape",
        clips_per_chapter=4,
        work_dir=run_work,
        creds=creds,
        store=store,
        fallback_queries=topic.visual_queries,
        commons_category=topic.commons_category,
    )
    clips = list({c.asset_key: c for bucket in chapter_clips for c in bucket}.values())
    if len(clips) < 4:
        raise RuntimeError(f"Insufficient landscape clips fetched ({len(clips)}).")

    media_credits = [
        f"{c.provider}: {c.author} ({c.license_name}) {c.page_url}".strip()
        for c in clips
        if c.provider == "Wikimedia Commons" or c.author
    ]

    # 4b. V9-B Editorial graphics: GPS map zoom-in (0:45-1:05), up to 3 real archival Ken Burns photos, and chapter stat cards
    graphics_dir = run_work / "graphics"
    coords = extract_coordinates_from_sources(sources)

    doc_map_asset: MediaAsset | None = None
    if coords is not None:
        try:
            lat, lon = coords
            map_mp4 = render_location_map_clip(
                lat,
                lon,
                topic.place,
                topic.region,
                graphics_dir / "doc_map_zoom.mp4",
                graphics_dir / "doc_map_work",
                duration=5.5,
                width=DOC_WIDTH,
                height=DOC_HEIGHT,
                accent_color=(255, 212, 59),
                zoom_level=8,
            )
            doc_map_asset = MediaAsset(
                asset_key=f"editorial_map:{topic.slug}",
                provider="Editorial Map",
                asset_id=topic.slug,
                download_url="",
                page_url="",
                title=f"GPS Map — {topic.place}",
                author="CampUncharted Graphics",
                license_name="Public Domain",
                width=DOC_WIDTH,
                height=DOC_HEIGHT,
                duration=5.5,
                local_path=map_mp4,
            )
        except Exception as exc:
            print(f"[DOC] V9-B GPS map zoom-in skipped gracefully: {exc}", flush=True)
            doc_map_asset = None

    archival_assets: dict[int, MediaAsset] = {}
    try:
        target_chapters = _select_archival_chapter_indices(len(script.chapters), max_photos=3)
        if target_chapters:
            lat_opt, lon_opt = coords if coords is not None else (None, None)
            candidates = search_wikimedia_photos(
                topic.place,
                commons_category=topic.commons_category,
                lat=lat_opt,
                lon=lon_opt,
                limit=14,
            )
            assigned = 0
            for cand_idx, photo in enumerate(candidates):
                if assigned >= len(target_chapters):
                    break
                try:
                    raw_jpg = download_archival_photo(
                        photo,
                        graphics_dir / "archival_raw" / f"photo_{cand_idx:02d}_{photo.photo_id}.jpg",
                    )
                    if raw_jpg is None:
                        continue
                    ch_target = target_chapters[assigned]
                    kb_mp4 = render_archival_photo_clip(
                        raw_jpg,
                        photo.attribution_label,
                        graphics_dir / f"archival_ch{ch_target + 1:02d}.mp4",
                        graphics_dir / f"archival_work_{ch_target + 1:02d}",
                        duration=6.5,
                        width=DOC_WIDTH,
                        height=DOC_HEIGHT,
                    )
                    archival_assets[ch_target] = MediaAsset(
                        asset_key=f"archival:{photo.photo_id}",
                        provider="Wikimedia Commons",
                        asset_id=photo.photo_id,
                        download_url=photo.download_url,
                        page_url=photo.page_url,
                        title=photo.title,
                        author=photo.author,
                        license_name=photo.license_name,
                        width=DOC_WIDTH,
                        height=DOC_HEIGHT,
                        duration=6.5,
                        local_path=kb_mp4,
                    )
                    media_credits.append(
                        f"Wikimedia Commons Photo: {photo.author} ({photo.license_name}) {photo.page_url}".strip()
                    )
                    assigned += 1
                except Exception as exc:
                    print(f"[DOC] V9-B archival photo candidate {photo.photo_id} skipped: {exc}", flush=True)
            if archival_assets:
                print(
                    f"[DOC] V9-B archival Ken Burns clips ready for chapters: {[c + 1 for c in sorted(archival_assets)]}",
                    flush=True,
                )
    except Exception as exc:
        print(f"[DOC] V9-B archival photo pipeline skipped gracefully: {exc}", flush=True)
        archival_assets = {}

    doc_callouts: list[tuple[Path, float, float, int, int]] = []
    for ch_idx, (ch, beat) in enumerate(zip(script.chapters, beats)):
        if ch.stat_callout is None:
            continue
        try:
            # Schedule after the opening lower-third chapter card finishes; sits in upper-right safe corner
            ov_start = beat.start + (8.4 if ch_idx == 0 else 5.4)
            ov_end = min(beat.start + beat.duration - 1.2, ov_start + 5.8)
            if ov_end <= ov_start + 1.5:
                continue
            stat_png = render_callout_overlay_png(
                graphics_dir / f"doc_stat_ch{ch_idx + 1:02d}.png",
                mode="stat",
                value=ch.stat_callout.value,
                label=ch.stat_callout.label,
                width=DOC_WIDTH,
                height=DOC_HEIGHT,
                is_short=False,
            )
            with Image.open(stat_png) as card_im:
                cw, ch_h = card_im.size
            cx, cy = compute_callout_safe_position(
                cw,
                ch_h,
                frame_w=DOC_WIDTH,
                frame_h=DOC_HEIGHT,
                is_short=False,
                corner="top_right",
            )
            doc_callouts.append((stat_png, round(ov_start, 3), round(ov_end, 3), cx, cy))
        except Exception as exc:
            print(f"[DOC] V9-B stat callout skipped for chapter {ch_idx + 1}: {exc}", flush=True)

    # 5. Pure-FFmpeg 1920x1080 Chapter-Synced Documentary render (0.5s xfade dissolves) + automated QC
    out_mp4 = paths.output_dir / f"{stamp}_{slug}_doc.mp4"
    render_documentary(
        clips,
        mixed_audio,
        chapters_ass,
        out_mp4,
        run_work,
        total_duration=audio_duration,
        width=DOC_WIDTH,
        height=DOC_HEIGHT,
        chapter_clips=chapter_clips,
        chapter_specs=chapter_specs,
        xfade_seconds=0.5,
        mood=topic.mood,
        map_asset=doc_map_asset,
        archival_assets=archival_assets or None,
        callout_overlays=doc_callouts or None,
    )
    qc = verify_rendered_video(
        out_mp4,
        expected_width=DOC_WIDTH,
        expected_height=DOC_HEIGHT,
        min_duration=150.0,
        work_dir=run_work,
    )
    print(f"[DOC] QC PASSED: {qc}", flush=True)

    # 6. High-CTR 1280x720 Documentary Thumbnail (AI scene -> 4K Stock/Wikimedia Landmark Photo -> clean stitched video frame)
    clean_doc_source = run_work / "doc_stitched.mp4"
    thumb_bg, thumb_source = resolve_thumbnail_background(
        work_dir=run_work,
        title=script.title,
        subject=f"{topic.place} ({topic.region}) — {topic.hook_angle}",
        hook_text=script.thumbnail_hook,
        format_type="documentary",
        mood=topic.mood,
        api_key=creds.gemini_api_key,
        pexels_api_key=creds.pexels_api_key,
        pixabay_api_key=creds.pixabay_api_key,
        place_label=topic.place,
        commons_category=topic.commons_category,
        visual_queries=topic.visual_queries,
        fallback_video=clean_doc_source if clean_doc_source.is_file() else out_mp4,
        sample_count=9,
        store=store,
    )
    thumb_jpg = paths.output_dir / f"{stamp}_{slug}_doc.jpg"
    generate_thumbnail(
        thumb_bg,
        thumb_jpg,
        hook_text=script.thumbnail_hook,
        sub_label=topic.place.upper(),
        format_type="documentary",
    )

    description = build_documentary_description(script, topic, chapter_timestamps, sources, media_credits)
    manifest: dict[str, Any] = {
        "format": "documentary",
        "slug": topic.slug,
        "place": topic.place,
        "title": script.title,
        "thumbnail_hook": script.thumbnail_hook,
        "thumbnail_source": thumb_source,
        "chapters": [{"start": round(s, 1), "title": t} for s, t in chapter_timestamps],
        "qc": qc,
        "video_file": out_mp4.name,
        "thumbnail_file": thumb_jpg.name,
        "dry_run": bool(args.dry_run),
    }

    if args.dry_run:
        atomic_write_json(paths.output_dir / f"{stamp}_{slug}_doc_meta.json", manifest)
        print(f"[DOC] Dry-run complete. Artifacts saved in {paths.output_dir}", flush=True)
        return 0

    youtube, _ = build_youtube_clients(creds, local_token_path=paths.repo_root / "token.json")
    channel_info = verify_channel_ownership(youtube, creds.expected_channel_id)
    print(f"[YOUTUBE] Channel lock verified: {channel_info['title']} ({channel_info['channel_id']})", flush=True)

    dup_id = check_remote_duplicate(youtube, channel_info["uploads_playlist"], script.title)
    is_duplicate = bool(dup_id)
    if dup_id:
        print(f"[YOUTUBE] Duplicate documentary already uploaded ({dup_id}); preserving existing state without re-uploading.", flush=True)
        video_id = dup_id
        publish_at = None
        comment_posted = True
    else:
        publish_at = reserve_publish_slot(store, format_type="documentary", publish_now=args.publish_now)
        video_id = upload_video_resumable(
            youtube,
            out_mp4,
            title=script.title,
            description=description,
            tags=script.tags,
            category_id=CATEGORY_TRAVEL_EVENTS,
            publish_at=publish_at,
        )
        print(f"[YOUTUBE] Uploaded Documentary: https://youtube.com/watch?v={video_id} (publishAt={publish_at or 'PUBLIC'})", flush=True)
        set_custom_thumbnail(youtube, video_id, thumb_jpg)
        add_to_documentary_playlist(youtube, video_id)
        comment_posted = False
        if not publish_at:
            comment_posted = post_engagement_comment(youtube, video_id, script.pinned_comment)
        record_reserved_slot(store, publish_at=publish_at, format_type="documentary", video_id=video_id, title=script.title)

    store.record_documentary(topic.place, video_id, script.title, qc["duration"])
    already_recorded = any(str(row.get("video_id", "")) == video_id for row in store.get_topic_history())
    if not already_recorded:
        store.record_topic(
            topic_id=f"doc_{topic.slug}",
            series="DOCUMENTARY",
            title=script.title,
            video_id=video_id,
            duration_seconds=qc["duration"],
            format_type="documentary",
        )
    store.record_used_media_ids([c.asset_key for c in clips])
    store.record_content_hash(digest)
    if not is_duplicate:
        enqueue_video_for_post_processing(
            store,
            video_id=video_id,
            title=script.title,
            description=description,
            cues=srt_cues,
            pinned_comment=script.pinned_comment,
            comment_posted=comment_posted,
            publish_at=publish_at,
        )

    if not args.skip_i18n:
        i18n_stats = process_subtitle_queue(youtube, store, creds, run_work, max_captions=2)
        print(f"[I18N] Subtitle/localization pass: {i18n_stats}", flush=True)

    manifest["video_id"] = video_id
    manifest["publish_at"] = publish_at
    atomic_write_json(paths.output_dir / f"{stamp}_{slug}_doc_meta.json", manifest)
    shutil.rmtree(run_work, ignore_errors=True)
    return 0


def cmd_produce_compilation(args: argparse.Namespace, paths: StudioPaths, creds: ApiCredentials) -> int:
    """Produce & publish a monthly 35-50 minute 1080p Ambient Wilderness Marathon for watch-hours growth."""
    paths.ensure_dirs()
    store = StateStore(paths.state_dir)
    configure_model_cooldown_store(store)
    configure_image_cooldown_store(store)

    theme = pick_next_compilation_theme(store, theme_override=args.theme or "")
    raw_minutes = int(getattr(args, "duration_minutes", COMPILATION_DEFAULT_MINUTES) or COMPILATION_DEFAULT_MINUTES)
    if args.dry_run:
        target_minutes = max(1, min(COMPILATION_MAX_MINUTES, raw_minutes))
    else:
        target_minutes = max(COMPILATION_MIN_MINUTES, min(COMPILATION_MAX_MINUTES, raw_minutes))
    target_seconds = float(target_minutes * 60)

    title = re.sub(r"^\d+\s+Minutes", f"{target_minutes} Minutes", theme.title)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    slug = _slugify(theme.slug)
    run_work = paths.work_dir / f"comp_{stamp}_{slug}"
    run_work.mkdir(parents=True, exist_ok=True)
    print(f"[COMPILATION] Selected theme: {theme.slug} | target={target_minutes} min | title='{title}'", flush=True)

    # 1. Fetch scenic, car/city-filtered landscape clips across theme queries
    clips = fetch_clips_for_queries(
        theme.visual_queries,
        orientation="landscape",
        target_clips=12,
        work_dir=run_work,
        creds=creds,
        store=store,
    )
    if len(clips) < 3:
        raise RuntimeError(f"Insufficient landscape clips fetched for ambient compilation ({len(clips)}).")

    media_credits = [
        f"{c.provider}: {c.author} ({c.license_name}) {c.page_url}".strip()
        for c in clips
        if c.provider == "Wikimedia Commons" or c.author
    ]

    # 2. Generate seamless long-form ambient stereo audio (crossfaded loop tiling)
    marathon_audio = generate_ambient_marathon_audio(
        run_work / "audio" / "marathon_ambience.m4a",
        target_seconds,
        mood=theme.mood,
        music_dir=paths.music_dir,
        seed_key=f"{theme.slug}_{stamp}",
    )

    # 3. Render 1080p Full HD Ambient Marathon fast via crossfaded visual cycle + stream-copy loop
    out_mp4 = paths.output_dir / f"{stamp}_{slug}_marathon.mp4"
    render_ambient_compilation(
        clips,
        marathon_audio,
        out_mp4,
        run_work,
        total_duration=target_seconds,
        width=DOC_WIDTH,
        height=DOC_HEIGHT,
        cycle_seconds=min(target_seconds, 240.0),
        xfade_seconds=0.8,
        mood=theme.mood,
    )
    qc = verify_rendered_video(
        out_mp4,
        expected_width=DOC_WIDTH,
        expected_height=DOC_HEIGHT,
        min_duration=max(10.0, target_seconds * 0.95),
        work_dir=run_work,
    )
    print(f"[COMPILATION] QC PASSED: {qc}", flush=True)

    # 4. High-CTR 1280x720 Ambient Marathon Thumbnail
    clean_source = run_work / "comp_cycle_graded.mp4"
    thumb_bg, thumb_source = resolve_thumbnail_background(
        work_dir=run_work,
        title=title,
        subject=f"{title} — {theme.description_intro}",
        hook_text=theme.thumbnail_hook,
        format_type="documentary",
        mood=theme.mood,
        api_key=creds.gemini_api_key,
        pexels_api_key=creds.pexels_api_key,
        pixabay_api_key=creds.pixabay_api_key,
        place_label=theme.pill_label,
        visual_queries=theme.visual_queries,
        fallback_video=clean_source if clean_source.is_file() else out_mp4,
        sample_count=7,
        store=store,
    )
    thumb_jpg = paths.output_dir / f"{stamp}_{slug}_marathon.jpg"
    generate_thumbnail(
        thumb_bg,
        thumb_jpg,
        hook_text=theme.thumbnail_hook,
        sub_label=f"{target_minutes} MIN • {theme.pill_label}",
        format_type="documentary",
    )

    # Evenly spaced chapter timestamps across the full marathon runtime
    n_ch = max(1, len(theme.chapter_titles))
    chapter_timestamps = [
        (round((idx * target_seconds) / n_ch, 1), ch_title)
        for idx, ch_title in enumerate(theme.chapter_titles)
    ]
    description = build_compilation_description(theme, chapter_timestamps, target_minutes, media_credits)
    tags = list(dict.fromkeys([*theme.tags, "ambient wilderness", "nature sounds", "camping ambience", "relaxing nature"]))[:12]

    manifest: dict[str, Any] = {
        "format": "compilation",
        "theme_slug": theme.slug,
        "title": title,
        "duration_minutes": target_minutes,
        "thumbnail_hook": theme.thumbnail_hook,
        "thumbnail_source": thumb_source,
        "chapters": [{"start": s, "title": t} for s, t in chapter_timestamps],
        "qc": qc,
        "video_file": out_mp4.name,
        "thumbnail_file": thumb_jpg.name,
        "dry_run": bool(args.dry_run),
    }

    if args.dry_run:
        atomic_write_json(paths.output_dir / f"{stamp}_{slug}_marathon_meta.json", manifest)
        print(f"[COMPILATION] Dry-run complete. Artifacts saved in {paths.output_dir}", flush=True)
        return 0

    youtube, _ = build_youtube_clients(creds, local_token_path=paths.repo_root / "token.json")
    channel_info = verify_channel_ownership(youtube, creds.expected_channel_id)
    print(f"[YOUTUBE] Channel lock verified: {channel_info['title']} ({channel_info['channel_id']})", flush=True)

    dup_id = check_remote_duplicate(youtube, channel_info["uploads_playlist"], title)
    if dup_id:
        print(f"[YOUTUBE] Duplicate compilation already uploaded ({dup_id}); preserving existing state.", flush=True)
        video_id = dup_id
        publish_at = None
    else:
        publish_at = reserve_publish_slot(store, format_type="documentary", publish_now=args.publish_now)
        video_id = upload_video_resumable(
            youtube,
            out_mp4,
            title=title,
            description=description,
            tags=tags,
            category_id=CATEGORY_TRAVEL_EVENTS,
            publish_at=publish_at,
        )
        print(f"[YOUTUBE] Uploaded Compilation: https://youtube.com/watch?v={video_id} (publishAt={publish_at or 'PUBLIC'})", flush=True)
        set_custom_thumbnail(youtube, video_id, thumb_jpg)
        add_to_documentary_playlist(youtube, video_id)
        if not publish_at:
            post_engagement_comment(youtube, video_id, theme.pinned_comment)
        record_reserved_slot(store, publish_at=publish_at, format_type="documentary", video_id=video_id, title=title)

    store.record_compilation(theme.slug, title, video_id, qc["duration"])
    already_recorded = any(str(row.get("video_id", "")) == video_id for row in store.get_topic_history())
    if not already_recorded:
        store.record_topic(
            topic_id=f"comp_{theme.slug}",
            series="AMBIENT_MARATHON",
            title=title,
            video_id=video_id,
            duration_seconds=qc["duration"],
            format_type="compilation",
        )
    store.record_used_media_ids([c.asset_key for c in clips])
    manifest["video_id"] = video_id
    manifest["publish_at"] = publish_at
    atomic_write_json(paths.output_dir / f"{stamp}_{slug}_marathon_meta.json", manifest)
    shutil.rmtree(run_work, ignore_errors=True)
    return 0


def cmd_optimize_analytics(args: argparse.Namespace, paths: StudioPaths, creds: ApiCredentials) -> int:
    paths.ensure_dirs()
    store = StateStore(paths.state_dir)
    youtube, analytics = build_youtube_clients(creds, local_token_path=paths.repo_root / "token.json")
    channel_info = verify_channel_ownership(youtube, creds.expected_channel_id)
    insights = run_analytics_optimization(
        youtube,
        analytics,
        store,
        channel_info,
        lookback_days=args.lookback_days,
    )
    print(json.dumps(insights["rolling_30d"], indent=2), flush=True)
    print(f"[ANALYTICS] Format split: {json.dumps(insights.get('format_metrics', {}))}", flush=True)
    print(f"[ANALYTICS] Underperforming cover candidates: {len(insights.get('underperforming_videos', []))}", flush=True)
    print(f"[ANALYTICS] Updated series weights: {insights['series_weights']}", flush=True)
    return 0


def cmd_backfill_subtitles(args: argparse.Namespace, paths: StudioPaths, creds: ApiCredentials) -> int:
    paths.ensure_dirs()
    store = StateStore(paths.state_dir)
    configure_model_cooldown_store(store)
    youtube, _ = build_youtube_clients(creds, local_token_path=paths.repo_root / "token.json")
    verify_channel_ownership(youtube, creds.expected_channel_id)
    stats = process_subtitle_queue(
        youtube,
        store,
        creds,
        paths.work_dir,
        max_captions=getattr(args, "max_captions", None),
    )
    print(f"[I18N] Backfill complete: {stats}", flush=True)
    return 0


def cmd_scan_trends(args: argparse.Namespace, paths: StudioPaths, creds: ApiCredentials) -> int:
    from .trend_radar import run_daily_trend_radar

    paths.ensure_dirs()
    store = StateStore(paths.state_dir)
    configure_model_cooldown_store(store)
    youtube, _ = build_youtube_clients(creds, local_token_path=paths.repo_root / "token.json")
    verify_channel_ownership(youtube, creds.expected_channel_id)
    report = run_daily_trend_radar(
        youtube,
        store,
        api_key=creds.gemini_api_key,
        pexels_api_key=creds.pexels_api_key,
        days_back=args.days_back,
    )
    print(f"[TRENDS] Summary: {json.dumps(report, ensure_ascii=False)}", flush=True)
    return 0


def cmd_engage_comments(args: argparse.Namespace, paths: StudioPaths, creds: ApiCredentials) -> int:
    from .comment_engine import run_comment_engagement

    paths.ensure_dirs()
    store = StateStore(paths.state_dir)
    configure_model_cooldown_store(store)
    youtube, _ = build_youtube_clients(creds, local_token_path=paths.repo_root / "token.json")
    info = verify_channel_ownership(youtube, creds.expected_channel_id)
    stats = run_comment_engagement(
        youtube,
        store,
        api_key=creds.gemini_api_key,
        owner_channel_id=info["channel_id"],
        max_replies=args.max_replies,
        dry_run=bool(args.dry_run),
    )
    print(f"[COMMENTS] Engagement complete: {json.dumps(stats, ensure_ascii=False)}", flush=True)
    return 0


def _derive_hook_from_title(title: str) -> str:
    """Create a crisp 2-3 word ALL-CAPS fallback thumbnail hook from a video title."""
    stop = {
        "why", "how", "the", "your", "you", "can", "still", "inside", "from", "with",
        "without", "that", "this", "for", "and", "are", "into", "must", "call", "in", "on", "of", "a", "an",
    }
    words = [w.upper() for w in re.findall(r"[A-Za-z0-9']+", str(title or "")) if w.lower() not in stop]
    if not words:
        words = [w.upper() for w in re.findall(r"[A-Za-z0-9']+", str(title or ""))]
    picked = words[:3] if len(" ".join(words[:3])) <= 18 else words[:2]
    return " ".join(picked) or "WILDERNESS TRUTH"


def select_underperforming_thumbnail_targets(
    store: StateStore,
    *,
    limit: int = 2,
    format_filter: str = "auto",
    cooldown_days: int = THUMBNAIL_REFRESH_COOLDOWN_DAYS,
) -> list[dict[str, Any]]:
    """Pick eligible low-performing videos from channel_insights.json skipping videos refreshed within cooldown_days."""
    insights = store.get_channel_insights()
    raw_candidates = list(insights.get("underperforming_videos") or [])
    selected: list[dict[str, Any]] = []
    for row in raw_candidates:
        vid = str(row.get("video_id", "")).strip()
        if not vid:
            continue
        fmt = str(row.get("format", "short")).strip() or "short"
        thumb_fmt = "documentary" if fmt != "short" else "short"
        if format_filter and format_filter != "auto" and thumb_fmt != format_filter:
            continue
        if store.was_thumbnail_refreshed_recently(vid, cooldown_days=cooldown_days):
            continue
        selected.append(
            {
                "video_id": vid,
                "title": str(row.get("title", vid)),
                "format": thumb_fmt,
                "series": str(row.get("series", "CAMPUNCHARTED")),
                "views": int(row.get("views", 0) or 0),
            }
        )
        if len(selected) >= max(1, int(limit)):
            break
    return selected


def cmd_refresh_thumbnail(args: argparse.Namespace, paths: StudioPaths, creds: ApiCredentials) -> int:
    paths.ensure_dirs()
    store = StateStore(paths.state_dir)
    configure_model_cooldown_store(store)
    configure_image_cooldown_store(store)
    history = store.get_topic_history()
    by_vid = {str(row.get("video_id", "")): row for row in history if row.get("video_id")}
    doc_archive = store.get_documentary_archive()
    doc_place_by_vid = {
        str(entry.get("video_id", "")).strip(): str(entry.get("place", "")).strip()
        for entry in doc_archive.values()
        if isinstance(entry, dict) and str(entry.get("video_id", "")).strip()
    }
    doc_topic_by_id = {f"doc_{t.slug}": t for t in DOCUMENTARY_TOPICS}
    doc_topic_by_place = {normalize_key(t.place): t for t in DOCUMENTARY_TOPICS}
    short_topic_by_id = {t.topic_id: t for t in SHORT_TOPICS}
    comp_topic_by_id = {f"comp_{t.slug}": t for t in COMPILATION_THEMES}

    def _enrich_target(
        vid: str,
        row: dict[str, Any],
        *,
        title: str,
        fmt: str,
        series: str,
        views_before: int = 0,
    ) -> dict[str, Any]:
        topic_id = str(row.get("topic_id", "")).strip()
        place = doc_place_by_vid.get(vid, "")
        commons_category = ""
        visual_queries: tuple[str, ...] = ()
        doc_t = doc_topic_by_id.get(topic_id) or (doc_topic_by_place.get(normalize_key(place)) if place else None)
        short_t = short_topic_by_id.get(topic_id)
        comp_t = comp_topic_by_id.get(topic_id)
        if doc_t is not None:
            place = place or doc_t.place
            commons_category = doc_t.commons_category
            visual_queries = tuple(doc_t.visual_queries)
        elif comp_t is not None:
            place = place or comp_t.pill_label
            visual_queries = tuple(comp_t.visual_queries)
        elif short_t is not None:
            place = place or short_t.location_name
            visual_queries = tuple(short_t.visual_queries)
        thumb_fmt = "documentary" if fmt != "short" else "short"
        return {
            "video_id": vid,
            "title": title or vid,
            "format": thumb_fmt,
            "series": series or "CAMPUNCHARTED",
            "place": place,
            "commons_category": commons_category,
            "visual_queries": visual_queries,
            "views_before": int(views_before),
        }

    youtube = None
    if not args.dry_run or (args.video_id and args.video_id not in by_vid):
        youtube, _ = build_youtube_clients(creds, local_token_path=paths.repo_root / "token.json")
        info = verify_channel_ownership(youtube, creds.expected_channel_id)
        print(f"[YOUTUBE] Channel lock verified: {info['title']} ({info['channel_id']})", flush=True)

    targets: list[dict[str, Any]] = []
    if args.video_id:
        vid = args.video_id.strip()
        row = by_vid.get(vid, {})
        title = str(row.get("title", "")).strip()
        fmt = str(row.get("format", "")).strip()
        series = str(row.get("series", "")).strip()
        if not title and youtube is not None:
            resp = youtube.videos().list(part="snippet,contentDetails", id=vid).execute()
            items = resp.get("items") or []
            if items:
                title = str(items[0].get("snippet", {}).get("title", "")).strip()
                if not fmt:
                    dur_raw = str(items[0].get("contentDetails", {}).get("duration", ""))
                    fmt = "documentary" if "M" in dur_raw and not dur_raw.startswith("PT1M") else "short"
        if args.format and args.format != "auto":
            fmt = args.format
        targets.append(_enrich_target(vid, row, title=title, fmt=fmt, series=series))
    elif getattr(args, "underperforming", False):
        limit = max(1, min(8, int(args.recent or 2)))
        cooldown_days = max(1, int(getattr(args, "cooldown_days", THUMBNAIL_REFRESH_COOLDOWN_DAYS) or THUMBNAIL_REFRESH_COOLDOWN_DAYS))
        picked = select_underperforming_thumbnail_targets(
            store,
            limit=limit,
            format_filter=args.format or "auto",
            cooldown_days=cooldown_days,
        )
        for cand in picked:
            vid = cand["video_id"]
            row = by_vid.get(vid, {})
            targets.append(
                _enrich_target(
                    vid,
                    row,
                    title=cand["title"],
                    fmt=cand["format"],
                    series=cand["series"],
                    views_before=cand["views"],
                )
            )
    else:
        limit = max(1, min(8, int(args.recent or 1)))
        for row in reversed(history):
            vid = str(row.get("video_id", "")).strip()
            if not vid:
                continue
            fmt = str(row.get("format", "short")).strip() or "short"
            thumb_fmt = "documentary" if fmt != "short" else "short"
            if args.format and args.format != "auto" and thumb_fmt != args.format:
                continue
            targets.append(
                _enrich_target(
                    vid,
                    row,
                    title=str(row.get("title", vid)),
                    fmt=thumb_fmt,
                    series=str(row.get("series", "CAMPUNCHARTED")),
                )
            )
            if len(targets) >= limit:
                break

    if not targets:
        print("[THUMB] No matching videos found to refresh.", flush=True)
        return 0

    run_work = paths.work_dir / f"thumb_refresh_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    run_work.mkdir(parents=True, exist_ok=True)
    updated = 0

    for item in targets:
        vid = str(item["video_id"])
        title = str(item["title"])
        fmt = str(item["format"])
        place_hint = (args.label or "").strip() or str(item.get("place", "")).strip()
        commons_cat = str(item.get("commons_category", "")).strip()
        visual_queries = tuple(item.get("visual_queries") or ())
        hook = (args.hook or "").strip().upper() or _derive_hook_from_title(title)
        label = (args.label or "").strip().upper() or str(item.get("place", "")).strip().upper() or str(item["series"]).replace("_", " ")

        item_work = run_work / vid
        item_work.mkdir(parents=True, exist_ok=True)
        bg_path: Path | None = None
        source_kind = ""
        try:
            bg_path, source_kind = resolve_thumbnail_background(
                work_dir=item_work,
                title=title,
                subject=title,
                hook_text=hook,
                format_type=fmt,
                mood="EPIC_DISCOVERY" if fmt == "documentary" else "ALPINE_WIND",
                api_key=creds.gemini_api_key,
                pexels_api_key=creds.pexels_api_key,
                pixabay_api_key=creds.pixabay_api_key,
                place_label=place_hint,
                commons_category=commons_cat,
                visual_queries=visual_queries,
                store=store,
            )
        except RuntimeError:
            orient = "portrait" if fmt == "short" else "landscape"
            clean_queries = build_photo_search_queries(
                title=title,
                subject=title,
                place_label=place_hint,
                visual_queries=visual_queries,
                format_type=fmt,
            )
            clips = fetch_clips_for_queries(
                clean_queries,
                orientation=orient,
                target_clips=2,
                work_dir=item_work,
                creds=creds,
                store=store,
            )
            if not clips or not clips[0].local_path:
                print(f"[THUMB] Skipping {vid}: AI, 4K stock photos, and stock clips unavailable.", flush=True)
                continue
            bg_path = extract_best_frame(clips[0].local_path, item_work, sample_count=5)
            source_kind = "stock_frame"

        out_jpg = paths.output_dir / f"{vid}_thumb_{fmt}.jpg"
        generate_thumbnail(
            bg_path,
            out_jpg,
            hook_text=hook,
            sub_label=label,
            format_type=fmt,
        )
        print(
            f"[THUMB] Rendered {out_jpg.name} ({source_kind}, {out_jpg.stat().st_size // 1024} KB) | hook='{hook}'",
            flush=True,
        )
        if not args.dry_run and youtube is not None:
            if set_custom_thumbnail(youtube, vid, out_jpg):
                store.record_thumbnail_refresh(
                    vid,
                    title=title,
                    hook=hook,
                    source_kind=source_kind,
                    views_before=int(item.get("views_before", 0) or 0),
                )
                updated += 1
        else:
            updated += 1

    shutil.rmtree(run_work, ignore_errors=True)
    print(f"[THUMB] Refresh complete: {updated}/{len(targets)} processed (dry_run={bool(args.dry_run)})", flush=True)
    return 0


def cmd_verify_auth(args: argparse.Namespace, paths: StudioPaths, creds: ApiCredentials) -> int:
    youtube, _ = build_youtube_clients(creds, local_token_path=paths.repo_root / "token.json")
    info = verify_channel_ownership(youtube, creds.expected_channel_id)
    print(
        f"[AUTH OK] Channel '{info['title']}' ({info['channel_id']}) | "
        f"subs={info['subscribers']} | views={info['views']} | videos={info['video_count']}",
        flush=True,
    )
    return 0


def migrate_v1_state(v1_dir: Path, state_dir: Path) -> dict[str, int]:
    """Import clean deduplication & archive history from legacy v1 CampShorts without paths or secrets."""
    store = StateStore(state_dir)
    imported_locations = 0
    seen_loc: set[str] = {normalize_key(x) for x in store.get_uploaded_locations()}
    merged_locs = store.get_uploaded_locations()

    for fname in ("yuklenen_videolar.txt", "gecmis_hafiza.txt"):
        p = v1_dir / fname
        if not p.is_file():
            continue
        for raw_line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            loc = raw_line.split("|", 1)[0].strip()
            key = normalize_key(loc)
            if loc and key and key not in seen_loc:
                seen_loc.add(key)
                merged_locs.append(loc)
                imported_locations += 1
    atomic_write_json(
        state_dir / "uploaded_locations.json",
        {"updated_at": datetime.now(timezone.utc).isoformat(), "locations": merged_locs},
    )

    media_raw = read_json(v1_dir / "media_hafiza.json", [])
    media_ids = [str(m).strip() for m in media_raw if isinstance(m, str) and m.strip()] if isinstance(media_raw, list) else []
    store.record_used_media_ids(media_ids)

    hashes_raw = read_json(v1_dir / "icerik_hafiza.json", [])
    clean_hashes = [str(h).strip() for h in hashes_raw if isinstance(h, str) and len(h.strip()) == 64] if isinstance(hashes_raw, list) else []
    merged_hashes = sorted(store.get_content_hashes() | set(clean_hashes))
    atomic_write_json(
        state_dir / "content_hashes.json",
        {"updated_at": datetime.now(timezone.utc).isoformat(), "hashes": merged_hashes},
    )

    # Import legacy documentaries while strictly stripping any local Windows file paths!
    legacy_docs = read_json(v1_dir / "belgesel_arsivi.json", {})
    archive = store.get_documentary_archive()
    docs_imported = 0
    if isinstance(legacy_docs, dict):
        for slug, row in legacy_docs.items():
            if not isinstance(row, dict):
                continue
            clean_slug = normalize_key(slug).replace(" ", "_")
            if clean_slug and clean_slug not in archive:
                archive[clean_slug] = {
                    "place": str(row.get("place") or slug),
                    "video_id": str(row.get("video_id") or ""),
                    "legacy_date": str(row.get("date") or ""),
                    "status": str(row.get("status") or "LEGACY"),
                }
                docs_imported += 1
    atomic_write_json(state_dir / "documentary_archive.json", archive)

    # Seed baseline analytics insights cleanly if channel_insights.json doesn't exist yet
    if not (state_dir / "channel_insights.json").is_file():
        growth = read_json(v1_dir / "KANAL_BUYUME_DURUM.json", {})
        totals = growth.get("channel_totals", {}) if isinstance(growth, dict) else {}
        baseline = {
            "source": "migrated_v1_baseline",
            "series_weights": dict(DEFAULT_SERIES_WEIGHTS),
            "rolling_30d": {
                "views": int(totals.get("views", 0) or 0),
                "avg_view_percentage": round(float(totals.get("averageViewPercentage", 47.5) or 47.5), 1),
                "net_subscribers": int(growth.get("net_subscribers", 0) or 0),
            },
            "summary_guidance": (
                "Baseline v1 Shorts averaged 47.5% AVP due to short encyclopedia-style narration and slow visual cuts. "
                "Prioritize instant 2-second curiosity hooks, 35-48s escalating narratives, and bold survival/wild-place takeaways."
            ),
        }
        store.save_channel_insights(baseline)

    return {
        "locations": len(merged_locs),
        "media_ids": len(store.get_used_media_ids()),
        "content_hashes": len(merged_hashes),
        "documentaries": len(archive),
        "newly_imported_locations": imported_locations,
        "newly_imported_docs": docs_imported,
    }


def cmd_migrate_state(args: argparse.Namespace, paths: StudioPaths, creds: ApiCredentials) -> int:
    paths.ensure_dirs()
    v1_dir = Path(args.from_v1).resolve()
    if not v1_dir.is_dir():
        raise FileNotFoundError(f"v1 directory not found: {v1_dir}")
    summary = migrate_v1_state(v1_dir, paths.state_dir)
    print(f"[MIGRATE] Clean v1 state imported: {json.dumps(summary)}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="campuncharted", description="CampUncharted Studio v2 autonomous pipeline")
    parser.add_argument("--repo-root", default=None, help="Repository root directory (defaults to CWD)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_short = sub.add_parser("produce-short", help="Generate and publish one viral 9:16 Short")
    p_short.add_argument("--dry-run", action="store_true", help="Render & QC video without uploading to YouTube")
    p_short.add_argument("--series", default="", help="Override series (e.g. CAMP_MISTAKES, WILD_STAYS)")
    p_short.add_argument("--topic", default="", help="Override topic ID or custom subject")
    p_short.add_argument("--publish-now", action="store_true", help="Publish immediately instead of peak UTC slot")
    p_short.add_argument("--skip-i18n", action="store_true", help="Skip immediate multi-language subtitle pass")
    p_short.add_argument(
        "--respect-daily-limit",
        action="store_true",
        help="Exit cleanly if SHORTS_DAILY_LIMIT has already been published today UTC (for catch-up crons)",
    )
    p_short.set_defaults(func=cmd_produce_short)

    p_doc = sub.add_parser("produce-doc", help="Generate and publish one 10-13 min 16:9 Story/Mystery Documentary")
    p_doc.add_argument("--dry-run", action="store_true", help="Render & QC documentary without uploading")
    p_doc.add_argument("--place", default="", help="Override documentary destination slug or name")
    p_doc.add_argument("--publish-now", action="store_true", help="Publish immediately instead of 16:00 UTC slot")
    p_doc.add_argument("--skip-i18n", action="store_true", help="Skip immediate subtitle pass")
    p_doc.set_defaults(func=cmd_produce_doc)

    p_comp = sub.add_parser("produce-compilation", help="Generate and publish a monthly 35-50 min 16:9 Ambient Marathon")
    p_comp.add_argument("--dry-run", action="store_true", help="Render & QC ambient marathon without uploading")
    p_comp.add_argument("--theme", default="", help="Override ambient theme slug or custom theme name")
    p_comp.add_argument(
        "--duration-minutes",
        type=int,
        default=COMPILATION_DEFAULT_MINUTES,
        help="Target duration in minutes (35-50 in live mode; 1-50 in dry-run)",
    )
    p_comp.add_argument("--publish-now", action="store_true", help="Publish immediately instead of 16:00 UTC slot")
    p_comp.set_defaults(func=cmd_produce_compilation)

    p_ana = sub.add_parser("optimize-analytics", help="Fetch YouTube Analytics & rebalance series weights")
    p_ana.add_argument("--lookback-days", type=int, default=30)
    p_ana.set_defaults(func=cmd_optimize_analytics)

    p_sub = sub.add_parser("backfill-subtitles", help="Process quota-safe multi-language subtitles & comments")
    p_sub.add_argument("--max-captions", type=int, default=None, help="Optional cap on captions uploaded in this run")
    p_sub.set_defaults(func=cmd_backfill_subtitles)

    p_tr = sub.add_parser("scan-trends", help="Scan live viral YouTube camping Shorts and synthesize fresh ideas")
    p_tr.add_argument("--days-back", type=int, default=21)
    p_tr.set_defaults(func=cmd_scan_trends)

    p_com = sub.add_parser("engage-comments", help="Autonomously reply to genuine viewer comments across the channel")
    p_com.add_argument("--dry-run", action="store_true", help="Classify and draft replies without posting to YouTube")
    p_com.add_argument("--max-replies", type=int, default=8, help="Maximum replies to post in one run")
    p_com.set_defaults(func=cmd_engage_comments)

    p_th = sub.add_parser("refresh-thumbnail", help="Generate and upload upgraded High-CTR thumbnails for existing videos")
    p_th.add_argument("--video-id", default="", help="Specific YouTube video ID to refresh")
    p_th.add_argument("--recent", type=int, default=1, help="Number of videos to refresh (1-8)")
    p_th.add_argument("--underperforming", action="store_true", help="Auto-pick lowest-performing videos from channel_insights.json")
    p_th.add_argument("--cooldown-days", type=int, default=THUMBNAIL_REFRESH_COOLDOWN_DAYS, help="Skip videos refreshed within N days")
    p_th.add_argument("--format", default="auto", choices=("auto", "documentary", "short"), help="Thumbnail format")
    p_th.add_argument("--hook", default="", help="Optional 2-3 word ALL-CAPS hook text override")
    p_th.add_argument("--label", default="", help="Optional kicker pill label override")
    p_th.add_argument("--dry-run", action="store_true", help="Render preview JPG only without uploading to YouTube")
    p_th.set_defaults(func=cmd_refresh_thumbnail)

    p_auth = sub.add_parser("verify-auth", help="Verify YouTube OAuth token & channel lock")
    p_auth.set_defaults(func=cmd_verify_auth)

    p_mig = sub.add_parser("migrate-state", help="Import clean deduplication state from legacy CampShorts v1")
    p_mig.add_argument("--from-v1", required=True, help="Path to unpacked legacy CampShorts folder")
    p_mig.set_defaults(func=cmd_migrate_state)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = StudioPaths.from_root(args.repo_root)
    creds = ApiCredentials()
    return int(args.func(args, paths, creds))


if __name__ == "__main__":
    sys.exit(main())
