"""Unit tests for CampUncharted Studio v2 core logic, guardrails, and safety locks."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.oauth2.credentials import Credentials

from campuncharted.analytics_engine import rebalance_series_weights
from campuncharted.audio_engine import BeatAudio, WordTiming, build_word_timings
from campuncharted.config import DEFAULT_SERIES_WEIGHTS, EXPECTED_CHANNEL_ID
from campuncharted.content_engine import (
    DocumentaryChapter,
    DocumentaryScript,
    ShortBeat,
    ShortScript,
    build_documentary_description,
    build_short_description,
    validate_and_polish_short_script,
)
from campuncharted.media_engine import sanitize_query
from campuncharted.state_store import StateStore, content_hash, normalize_key
from campuncharted.subtitle_engine import (
    beats_to_srt_cues,
    detect_bold_font_path,
    format_ass_time,
    format_srt_time,
    generate_documentary_chapters_ass,
    generate_shorts_karaoke_ass,
    group_words_into_bursts,
    write_srt,
)
from campuncharted.topic_catalog import (
    DOCUMENTARY_TOPICS,
    SHORT_TOPICS,
    pick_next_documentary_topic,
    pick_next_short_topic,
)
from campuncharted.youtube_engine import (
    _build_resumable_http,
    record_reserved_slot,
    reserve_publish_slot,
    verify_channel_ownership,
)


def test_normalize_key_handles_turkish_and_diacritics() -> None:
    assert normalize_key("Lençóis Maranhenses, Brazil") == "lencois maranhenses brazil"
    assert normalize_key("Borçka Karagöl, Türkiye") == "borcka karagol turkey"
    assert normalize_key("Sørvágsvatn, Faroe Islands") == "sorvagsvatn faroe islands"


def test_state_store_dedup_and_persistence(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "state")
    store.record_uploaded_location("Svalbard, Norway")
    assert store.is_location_uploaded("Svalbard, Norway")
    assert store.is_location_uploaded("svalbard")
    assert not store.is_location_uploaded("Banff National Park")

    store.record_used_media_ids(["pex_123", "pix_456"])
    assert store.get_used_media_ids() == {"pex_123", "pix_456"}

    digest = content_hash(["topic1", "Why Never Camp Here"])
    store.record_content_hash(digest)
    assert digest in store.get_content_hashes()


def test_series_rotation_avoids_back_to_back_repeats(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "state")
    first = pick_next_short_topic(store)
    store.record_topic(topic_id=first.topic_id, series=first.series, title="T1", format_type="short")
    second = pick_next_short_topic(store)
    assert second.topic_id != first.topic_id
    assert second.series != first.series


def test_documentary_picker_skips_archived_places(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "state")
    first_doc = DOCUMENTARY_TOPICS[0]
    store.record_documentary(first_doc.place, "vid123", "Title", 420.0)
    picked = pick_next_documentary_topic(store)
    assert picked.slug != first_doc.slug


def test_short_script_validation_rejects_banned_openings_and_short_scripts() -> None:
    topic = SHORT_TOPICS[0]
    bad_opening = ShortScript(
        title="Dead Trees In Forests #Shorts...",
        thumbnail_hook="watch out above",
        pill_label="camping safety",
        description_hook="Never ignore dead branches above your camp. Would you check first?",
        pinned_comment="Have you ever spotted a widowmaker at camp?",
        tags=["#camping", "shorts", "forest safety", "hiking"],
        beats=[
            ShortBeat(narration="Welcome to this video about dead standing trees in the forest.", visual_query="pine forest"),
            ShortBeat(narration="Experienced campers always scan the canopy directly above their tent pad.", visual_query="camping tent forest"),
            ShortBeat(narration="Dead pines lose root strength while looking totally solid from eye level.", visual_query="dead tree trunk"),
            ShortBeat(narration="Even a calm midnight gust can snap a heavy limb cleanly onto nylon.", visual_query="windy pine trees"),
            ShortBeat(narration="Rangers call these hanging branches widowmakers for a very grim reason.", visual_query="fallen tree woods"),
            ShortBeat(narration="Skip that thirty-foot canopy check overhead and...", visual_query="camper looking up"),
        ],
    )
    with pytest.raises(ValueError, match="banned generic phrasing"):
        validate_and_polish_short_script(bad_opening, topic)

    good = bad_opening.model_copy(
        update={
            "beats": [
                ShortBeat(
                    narration="Never pitch your tent until you stare straight up into the tree canopy.",
                    visual_query="tall pine trees looking up",
                ),
                *bad_opening.beats[1:],
            ]
        }
    )
    polished = validate_and_polish_short_script(good, topic)
    assert "#" not in polished.title
    assert "..." not in polished.title
    assert "shorts" not in polished.tags
    assert polished.thumbnail_hook == "WATCH OUT ABOVE"

    desc = build_short_description(polished, topic, [{"url": "https://en.wikipedia.org/wiki/Widowmaker_(forestry)"}])
    assert "CONTENT_HASH" not in desc
    assert "#Shorts" in desc


def test_documentary_description_includes_clickable_chapters() -> None:
    topic = DOCUMENTARY_TOPICS[0]
    script = DocumentaryScript(
        title="Why Banff's Glacial Lakes Glow Neon Turquoise",
        thumbnail_hook="NEON GLACIER LAKES",
        description_intro="Deep in the Canadian Rockies, rock flour and melting ice create impossible color.",
        pinned_comment="Which Rockies trail is on your bucket list?",
        tags=["banff", "rockies", "canada"],
        chapters=[
            DocumentaryChapter(chapter_title="Into The Rockies", narration="Word " * 170, visual_queries=["banff lake"]),
            DocumentaryChapter(chapter_title="Glacial Rock Flour", narration="Word " * 170, visual_queries=["glacier ice"]),
            DocumentaryChapter(chapter_title="Grizzly Country", narration="Word " * 170, visual_queries=["bear forest"]),
            DocumentaryChapter(chapter_title="Backcountry Reality", narration="Word " * 170, visual_queries=["alpine tent"]),
        ],
    )
    desc = build_documentary_description(
        script,
        topic,
        [(0.0, "Into The Rockies"), (82.4, "Glacial Rock Flour"), (168.0, "Grizzly Country")],
        [{"url": "https://parks.canada.ca/pn-np/ab/banff"}],
        ["Wikimedia Commons: Example Author (CC BY 4.0) https://commons.wikimedia.org/wiki/File:Test.webm"],
    )
    assert "00:00 Into The Rockies" in desc
    assert "01:22 Glacial Rock Flour" in desc
    assert "02:48 Grizzly Country" in desc
    assert "CONTENT_HASH" not in desc


def test_pixabay_query_sanitizer_prevents_http_400() -> None:
    long_dirty = "Sørvágsvatn / Faroe Islands: ultra-dramatic!! cliffs & ocean waves (4K) " * 3
    clean = sanitize_query(long_dirty, max_len=70)
    assert len(clean) <= 70
    assert "&" not in clean and "!" not in clean and "(" not in clean


def test_karaoke_ass_and_srt_generation(tmp_path: Path) -> None:
    assert detect_bold_font_path() is not None, "Expected bold TrueType font installed in Linux environment"
    words = build_word_timings(
        "Never pitch your tent inside a dry desert riverbed.",
        [],
        timeline_offset=0.0,
        clip_duration=3.2,
    )
    beats = [BeatAudio(index=0, text="Never pitch your tent inside a dry desert riverbed.", audio_path=tmp_path / "b.wav", start=0.0, duration=3.2, words=words)]
    bursts = group_words_into_bursts(words, max_words=3, max_chars=19)
    assert len(bursts) >= 2

    ass_path = generate_shorts_karaoke_ass(beats, tmp_path / "short.ass", pill_label="CANYON SAFETY")
    ass_text = ass_path.read_text(encoding="utf-8")
    assert "TopPill" in ass_text
    assert "CANYON SAFETY" in ass_text
    assert r"\c&H003BD4FF&" in ass_text

    doc_ass = generate_documentary_chapters_ass([(0.0, 60.0, 1, "Cold Open")], tmp_path / "doc.ass")
    assert "CHAPTER 01" in doc_ass.read_text(encoding="utf-8")

    cues = beats_to_srt_cues(beats)
    srt_path = write_srt(cues, tmp_path / "en.srt")
    assert "00:00:00,000 -->" in srt_path.read_text(encoding="utf-8")
    assert format_ass_time(65.25) == "0:01:05.25"
    assert format_srt_time(65.25) == "00:01:05,250"


def test_analytics_rebalance_rewards_retention_and_stays_bounded() -> None:
    stats = {
        "CAMP_MISTAKES": {"count": 5, "avg_views": 4500, "avg_avp": 94.0, "net_subs": 12},
        "WILD_STAYS": {"count": 4, "avg_views": 300, "avg_avp": 46.0, "net_subs": 0},
        "GEAR_AND_HACKS": {"count": 1, "avg_views": 99999, "avg_avp": 120.0, "net_subs": 50},  # ignored (<2 videos)
    }
    updated = rebalance_series_weights(stats, DEFAULT_SERIES_WEIGHTS)
    assert abs(sum(updated.values()) - 1.0) < 0.01
    assert updated["CAMP_MISTAKES"] > DEFAULT_SERIES_WEIGHTS["CAMP_MISTAKES"]
    assert updated["WILD_STAYS"] < DEFAULT_SERIES_WEIGHTS["WILD_STAYS"]
    for val in updated.values():
        assert 0.08 <= val <= 0.45


def test_youtube_channel_lock_and_http_308_fix(tmp_path: Path) -> None:
    class FakeChannels:
        def __init__(self, cid: str) -> None:
            self.cid = cid

        def list(self, **kwargs):
            return SimpleNamespace(
                execute=lambda: {
                    "items": [
                        {
                            "id": self.cid,
                            "snippet": {"title": "CampUncharted"},
                            "statistics": {"subscriberCount": "39", "viewCount": "31910", "videoCount": "241"},
                            "contentDetails": {"relatedPlaylists": {"uploads": "UUtest"}},
                        }
                    ]
                }
            )

    ok_yt = SimpleNamespace(channels=lambda: FakeChannels(EXPECTED_CHANNEL_ID))
    info = verify_channel_ownership(ok_yt, EXPECTED_CHANNEL_ID)
    assert info["channel_id"] == EXPECTED_CHANNEL_ID

    wrong_yt = SimpleNamespace(channels=lambda: FakeChannels("UC_WRONG_CHANNEL"))
    with pytest.raises(RuntimeError, match="CHANNEL SAFETY LOCK"):
        verify_channel_ownership(wrong_yt, EXPECTED_CHANNEL_ID)

    # Verify HTTP 308 fix is applied so resumable uploads never hang or leave stuck private shells
    dummy_creds = Credentials(token="dummy")
    authed_http = _build_resumable_http(dummy_creds)
    assert 308 not in authed_http.http.redirect_codes

    # Verify peak UTC slot scheduling never double-books
    store = StateStore(tmp_path / "sched")
    now = datetime(2026, 11, 20, 10, 0, 0, tzinfo=timezone.utc)
    slot1 = reserve_publish_slot(store, format_type="short", publish_now=False, now_utc=now)
    assert slot1 == "2026-11-20T11:30:00Z"
    record_reserved_slot(store, publish_at=slot1, format_type="short", video_id="v1", title="First")
    slot2 = reserve_publish_slot(store, format_type="short", publish_now=False, now_utc=now)
    assert slot2 == "2026-11-20T17:15:00Z"
    assert reserve_publish_slot(store, format_type="short", publish_now=True, now_utc=now) is None


def test_gemini_model_priority_and_404_fallback() -> None:
    from campuncharted.content_engine import (
        TranslationBatch,
        _generate_structured_with_fallback,
        list_candidate_gemini_models,
    )

    fake_models = [
        SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-3.8-flash", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-3.5-flash-lite", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-3.5-flash", supported_actions=["generateContent"]),
    ]
    called: list[str] = []

    class FakeModelsApi:
        def list(self):
            return fake_models

        def generate_content(self, *, model: str, contents: str, config: dict):
            called.append(model)
            if model == "gemini-3.5-flash":
                raise RuntimeError("504 DEADLINE_EXCEEDED: temporary spike")
            return SimpleNamespace(
                text='{"localized_title":"Test","localized_description":"Desc","translated_lines":["Line 1"]}'
            )

    fake_client = SimpleNamespace(models=FakeModelsApi())
    ordered = list_candidate_gemini_models(fake_client)
    assert ordered[0] == "gemini-3.5-flash"
    assert ordered[1] == "gemini-3.8-flash"

    used_model, parsed = _generate_structured_with_fallback(
        fake_client,
        prompt="test",
        schema=TranslationBatch,
        temperature=0.3,
    )
    assert called == ["gemini-3.5-flash", "gemini-3.8-flash"]
    assert used_model == "gemini-3.8-flash"
    assert parsed.localized_title == "Test"


def test_decode_json_secret_handles_all_playground_paste_variants() -> None:
    from campuncharted.youtube_engine import _decode_json_secret

    sample_rt = "1//04FAKE_REFRESH_TOKEN_FOR_UNIT_TEST_1234567890"
    # 1. Full Playground HTTP dump
    http_dump = f'HTTP/1.1 200 OK\nContent-Type: application/json\n\n{{"refresh_token": "{sample_rt}", "access_token": "ya29.test"}}'
    assert _decode_json_secret(http_dump)["refresh_token"] == sample_rt

    # 2. Partial JSON missing outer braces
    partial = f'"refresh_token": "{sample_rt}",'
    assert _decode_json_secret(partial)["refresh_token"] == sample_rt

    # 3. Bare refresh token
    assert _decode_json_secret(sample_rt)["refresh_token"] == sample_rt


def test_trend_radar_outlier_scoring_and_topic_blending(tmp_path: Path) -> None:
    from campuncharted.state_store import atomic_write_json
    from campuncharted.trend_radar import (
        compute_outlier_score,
        parse_iso8601_duration,
        select_daily_trend_queries,
    )

    assert parse_iso8601_duration("PT48S") == 48
    assert parse_iso8601_duration("PT1M15S") == 75
    assert len(select_daily_trend_queries(day_of_year=10, count=2)) == 2

    small_viral = compute_outlier_score(views=250_000, likes=12_000, comments=450, channel_subs=8_000, age_days=3.0)
    big_average = compute_outlier_score(views=25_000, likes=500, comments=10, channel_subs=1_500_000, age_days=14.0)
    assert small_viral["viral_score"] > big_average["viral_score"] * 2.0

    # Verify pick_next_short_topic alternates trending_topics.json ideas with evergreen catalog
    store = StateStore(tmp_path / "trend_state")
    atomic_write_json(
        store.state_dir / "trending_topics.json",
        {
            "topics": [
                {
                    "topic_id": "trend_winter_tent_candle_myth",
                    "series": "CAMP_MISTAKES",
                    "subject": "Does a Single Candle Really Heat a Freezing Winter Tent?",
                    "angle_hook": "Why the viral candle-in-a-tent winter hack can create a silent hazard",
                    "wiki_titles": ["Winter_camping"],
                    "visual_queries": ["winter snow tent glowing night"],
                    "mood": "CAMPFIRE_NIGHT",
                }
            ]
        },
    )
    picked_1 = pick_next_short_topic(store)
    assert picked_1.topic_id == "trend_winter_tent_candle_myth"
    store.record_topic(topic_id=picked_1.topic_id, series=picked_1.series, title="T1", format_type="short")
    picked_2 = pick_next_short_topic(store)
    assert not picked_2.topic_id.startswith("trend_")


def test_comment_engine_filters_spam_owner_and_replied_threads() -> None:
    from campuncharted.comment_engine import (
        filter_unreplied_viewer_threads,
        is_obvious_spam,
    )

    assert is_obvious_spam("Check out my channel sub4sub https://spam.example")
    assert is_obvious_spam("DM me on WhatsApp for crypto signals")
    assert not is_obvious_spam("Great tip! Never knew pine resin burned in rain 🔥")
    assert not is_obvious_spam("Harika video, kampa giderken mutlaka denerim!")

    threads = [
        # 1. Own channel starter comment -> MUST skip
        {
            "id": "th_own",
            "snippet": {
                "videoId": "vid1",
                "topLevelComment": {
                    "id": "c_own",
                    "snippet": {
                        "authorChannelId": {"value": EXPECTED_CHANNEL_ID},
                        "authorDisplayName": "CampUncharted",
                        "textOriginal": "Have you ever camped in rain?",
                    },
                },
            },
        },
        # 2. Viewer comment already replied by owner -> MUST skip
        {
            "id": "th_done",
            "snippet": {
                "videoId": "vid1",
                "topLevelComment": {
                    "id": "c_done",
                    "snippet": {
                        "authorChannelId": {"value": "UC_VIEWER_1"},
                        "authorDisplayName": "Alex",
                        "textOriginal": "Love this!",
                    },
                },
            },
            "replies": {
                "comments": [
                    {"snippet": {"authorChannelId": {"value": EXPECTED_CHANNEL_ID}, "textOriginal": "Thanks Alex!"}}
                ]
            },
        },
        # 3. Fresh unreplied viewer comment -> MUST include
        {
            "id": "th_new",
            "snippet": {
                "videoId": "vid2",
                "topLevelComment": {
                    "id": "c_new",
                    "snippet": {
                        "authorChannelId": {"value": "UC_VIEWER_2"},
                        "authorDisplayName": "Mert",
                        "textOriginal": "Çam reçinesi gerçekten ıslakken bile yanıyor mu?",
                    },
                },
            },
        },
    ]
    pending = filter_unreplied_viewer_threads(
        threads,
        owner_channel_id=EXPECTED_CHANNEL_ID,
        processed_thread_ids={"th_old"},
    )
    assert [p["thread_id"] for p in pending] == ["th_new"]
    assert pending[0]["video_id"] == "vid2"


def test_comment_engine_handles_viewer_replies_on_owner_starter_comment_and_paginates(tmp_path: Path) -> None:
    from campuncharted.comment_engine import (
        filter_unreplied_viewer_threads,
        run_comment_engagement,
    )

    starter_thread_with_viewer_reply = {
        "id": "th_starter",
        "snippet": {
            "videoId": "vid_short_1",
            "topLevelComment": {
                "id": "c_starter",
                "snippet": {
                    "authorChannelId": {"value": EXPECTED_CHANNEL_ID},
                    "authorDisplayName": "CampUncharted",
                    "textOriginal": "Have you ever been caught in soaked clothing on a freezing trail?",
                },
            },
        },
        "replies": {
            "comments": [
                {
                    "id": "rep_old_viewer",
                    "snippet": {
                        "authorChannelId": {"value": "UC_V1"},
                        "authorDisplayName": "OldViewer",
                        "textOriginal": "Yes once in 2022!",
                        "publishedAt": "2026-11-23T10:00:00Z",
                    },
                },
                {
                    "id": "rep_owner_ack",
                    "snippet": {
                        "authorChannelId": {"value": EXPECTED_CHANNEL_ID},
                        "authorDisplayName": "CampUncharted",
                        "textOriginal": "Glad you made it out warm!",
                        "publishedAt": "2026-11-23T11:00:00Z",
                    },
                },
                {
                    "id": "rep_new_viewer",
                    "snippet": {
                        "authorChannelId": {"value": "UC_V2"},
                        "authorDisplayName": "Deniz",
                        "textOriginal": "Kaçkar'da başıma geldi, merino yün hayat kurtarıyor!",
                        "publishedAt": "2026-11-23T12:00:00Z",
                    },
                },
            ]
        },
    }
    pending = filter_unreplied_viewer_threads(
        [starter_thread_with_viewer_reply],
        owner_channel_id=EXPECTED_CHANNEL_ID,
        processed_thread_ids=set(),
    )
    assert len(pending) == 1
    assert pending[0]["thread_id"] == "rep_new_viewer"
    assert pending[0]["parent_id"] == "c_starter"
    assert pending[0]["video_id"] == "vid_short_1"

    # Verify pagination reaches page 2 when page 1 only has owner starter comments
    page_calls: list[str | None] = []

    class FakeCommentThreads:
        def list(self, **kwargs):
            tok = kwargs.get("pageToken")
            page_calls.append(tok)
            if tok is None:
                return SimpleNamespace(
                    execute=lambda: {
                        "items": [
                            {
                                "id": "th_own_only",
                                "snippet": {
                                    "videoId": "v1",
                                    "topLevelComment": {
                                        "id": "c1",
                                        "snippet": {
                                            "authorChannelId": {"value": EXPECTED_CHANNEL_ID},
                                            "textOriginal": "Question?",
                                        },
                                    },
                                },
                            }
                        ],
                        "nextPageToken": "PAGE2",
                    }
                )
            return SimpleNamespace(execute=lambda: {"items": [starter_thread_with_viewer_reply]})

    class FakeVideos:
        def list(self, **kwargs):
            return SimpleNamespace(execute=lambda: {"items": [{"id": "vid_short_1", "snippet": {"title": "Cotton Rule"}}]})

    fake_yt = SimpleNamespace(commentThreads=lambda: FakeCommentThreads(), videos=lambda: FakeVideos())
    store = StateStore(tmp_path / "comment_state")
    stats = run_comment_engagement(fake_yt, store, api_key="", max_replies=8, dry_run=True)
    assert page_calls == [None, "PAGE2"]
    assert stats["scanned"] == 2
    assert stats["new_viewer_comments"] == 1


def test_subtitle_queue_decouples_comments_prevents_starvation_and_preserves_state(tmp_path: Path) -> None:
    from campuncharted.config import ApiCredentials
    from campuncharted.youtube_engine import (
        enqueue_video_for_post_processing,
        process_subtitle_queue,
    )

    store = StateStore(tmp_path / "sub_state")
    cues = [(0.0, 2.0, "Never camp on a dry canyon floor.")]
    enqueue_video_for_post_processing(
        store,
        video_id="vid_old",
        title="Old Video",
        description="Old desc",
        cues=cues,
        pinned_comment="Would you camp here?",
        comment_posted=False,
        publish_at="2026-11-23T13:15:00Z",
    )
    enqueue_video_for_post_processing(
        store,
        video_id="vid_new",
        title="New Video",
        description="New desc",
        cues=cues,
        pinned_comment="Have you tried this?",
        comment_posted=False,
        publish_at="2026-11-24T13:15:00Z",
    )

    # Re-enqueuing an existing video MUST NOT wipe done_langs or comment_posted
    q = store.get_subtitle_queue()
    q["videos"]["vid_old"]["done_langs"] = ["en"]
    q["videos"]["vid_old"]["localized_langs"] = ["es"]
    store.save_subtitle_queue(q)
    enqueue_video_for_post_processing(
        store,
        video_id="vid_old",
        title="Old Video",
        description="Old desc",
        cues=cues,
        pinned_comment="Would you camp here?",
        comment_posted=False,
    )
    q_after = store.get_subtitle_queue()
    assert q_after["videos"]["vid_old"]["done_langs"] == ["en"]
    assert q_after["videos"]["vid_old"]["localized_langs"] == ["es"]

    # Even when today's caption quota is ALREADY FULL (1800/1800), due delayed comment MUST STILL BE POSTED!
    q_after["quota"] = {"2026-11-24": 1800}
    store.save_subtitle_queue(q_after)

    posted_comments: list[str] = []
    uploaded_captions: list[tuple[str, str]] = []

    class FakeComments:
        def insert(self, **kwargs):
            vid = kwargs["body"]["snippet"]["videoId"]
            posted_comments.append(vid)
            return SimpleNamespace(execute=lambda: {"id": "c_posted"})

    class FakeCaptions:
        def insert(self, **kwargs):
            snip = kwargs["body"]["snippet"]
            uploaded_captions.append((snip["videoId"], snip["language"]))
            return SimpleNamespace(execute=lambda: {"id": "cap_id"})

    fake_yt = SimpleNamespace(commentThreads=lambda: FakeComments(), captions=lambda: FakeCaptions())
    now = datetime(2026, 11, 24, 5, 0, 0, tzinfo=timezone.utc)
    stats_full = process_subtitle_queue(
        fake_yt,
        store,
        ApiCredentials(gemini_api_key=""),
        tmp_path / "work1",
        now_utc=now,
    )
    assert posted_comments == ["vid_old"]  # vid_new is scheduled for 13:15 UTC so not due yet
    assert stats_full["comments_posted"] == 1
    assert stats_full["captions_uploaded"] == 0

    # On a fresh day with max_captions=1, vid_new gets English caption without burning all daily budget
    next_day = datetime(2026, 11, 25, 8, 0, 0, tzinfo=timezone.utc)
    stats_fresh = process_subtitle_queue(
        fake_yt,
        store,
        ApiCredentials(gemini_api_key=""),
        tmp_path / "work2",
        max_captions=1,
        now_utc=next_day,
    )
    assert uploaded_captions == [("vid_new", "en")]
    assert stats_fresh["captions_uploaded"] == 1
    assert stats_fresh["comments_posted"] == 1  # vid_new is now past 2026-11-24T13:15Z!
    assert stats_fresh["quota_used_today"] == 400


def test_analytics_preserves_live_trends_and_deduplicates_daily_snapshots(tmp_path: Path) -> None:
    from campuncharted.analytics_engine import run_analytics_optimization

    store = StateStore(tmp_path / "ana_state")
    store.save_channel_insights(
        {
            "series_weights": dict(DEFAULT_SERIES_WEIGHTS),
            "live_youtube_trends": [
                "Visual contrast between fatal mistakes and survival hacks drives saves.",
                "Short fire-starting bushcraft physics hooks viewers in 2 seconds.",
            ],
        }
    )

    class FakeReports:
        def query(self, **kwargs):
            if "dimensions" in kwargs:
                return SimpleNamespace(execute=lambda: {"columnHeaders": [], "rows": []})
            return SimpleNamespace(
                execute=lambda: {
                    "columnHeaders": [
                        {"name": "views"},
                        {"name": "estimatedMinutesWatched"},
                        {"name": "averageViewDuration"},
                        {"name": "averageViewPercentage"},
                        {"name": "subscribersGained"},
                        {"name": "subscribersLost"},
                        {"name": "likes"},
                        {"name": "comments"},
                    ],
                    "rows": [[2500, 380.0, 24.0, 38.5, 10, 2, 40, 3]],
                }
            )

    fake_yt = SimpleNamespace(videos=lambda: SimpleNamespace(list=lambda **kw: SimpleNamespace(execute=lambda: {"items": []})))
    fake_ana = SimpleNamespace(reports=lambda: FakeReports())
    ch_info = {"subscribers": 30, "views": 35000, "video_count": 245}

    out1 = run_analytics_optimization(fake_yt, fake_ana, store, ch_info)
    assert len(out1["live_youtube_trends"]) == 2
    assert "Live YouTube trends:" in out1["summary_guidance"]

    # Running a second time on the same UTC day must NOT create duplicate date entries
    run_analytics_optimization(fake_yt, fake_ana, store, ch_info)
    hist = store.get_analytics_history()["snapshots"]
    assert len(hist) == 1


def test_trend_radar_and_catalog_block_duplicate_concepts_and_locations(tmp_path: Path) -> None:
    import json
    from campuncharted.state_store import atomic_write_json
    from campuncharted.trend_radar import synthesize_trending_topics

    store = StateStore(tmp_path / "dedup_trends")
    store.record_topic(
        topic_id="trend_pine_resin_tinder_survival_hack",
        series="GEAR_AND_HACKS",
        title="Why Wise Campers Collect Pine Resin in Rain",
        video_id="tfYyd6e93jM",
        format_type="short",
    )
    # Record one evergreen short afterwards so pick_next_short_topic prefers unused_trending
    store.record_topic(
        topic_id="eurasia_goygol_azerbaijan",
        series="TURKEY_AND_EURASIA_HIDDEN",
        title="The Mountain Lake Born From a Catastrophic Earthquake",
        video_id="eM9KEwi1S1M",
        format_type="short",
    )
    atomic_write_json(
        store.state_dir / "trending_topics.json",
        {
            "topics": [
                {
                    "topic_id": "trend_pine_resin_fatwood_fire",
                    "series": "GEAR_AND_HACKS",
                    "subject": "Harvesting pine resin fatwood for wet fire starting",
                    "angle_hook": "Natural waterproof fire starter",
                    "location_name": "",
                },
                {
                    "topic_id": "trend_kackar_1",
                    "series": "TURKEY_AND_EURASIA_HIDDEN",
                    "subject": "Glacial lakes of Kaçkar Mountains",
                    "angle_hook": "Alpine tarns",
                    "location_name": "Kaçkar Mountains National Park, Turkey",
                },
                {
                    "topic_id": "trend_kackar_2",
                    "series": "TURKEY_AND_EURASIA_HIDDEN",
                    "subject": "Hidden turquoise lakes in Kaçkar Mountains",
                    "angle_hook": "Alpine tarns 2",
                    "location_name": "Kaçkar Mountains National Park, Turkey",
                },
                {
                    "topic_id": "trend_unique_compass_declination",
                    "series": "CAMP_MISTAKES",
                    "subject": "Why ignoring magnetic declination leads hikers miles off course",
                    "angle_hook": "Your compass does not point to true north",
                    "location_name": "",
                },
            ]
        },
    )

    # Pine resin duplicate must NEVER be selected even when trending pool is preferred
    picked = pick_next_short_topic(store)
    assert picked.topic_id != "trend_pine_resin_fatwood_fire"
    assert picked.topic_id in {"trend_kackar_1", "trend_unique_compass_declination"}

    # Verify synthesize_trending_topics injects covered topics into prompt and prunes duplicates
    prompts_seen: list[str] = []

    class FakeTrendModels:
        def list(self):
            return [SimpleNamespace(name="models/gemini-3.5-flash", supported_actions=["generateContent"])]

        def generate_content(self, *, model: str, contents: str, config: dict):
            prompts_seen.append(contents)
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "trend_patterns": ["Practical navigation rules earn high saves."],
                        "ideas": [
                            {
                                "topic_id": "trend_pine_resin_duplicate_2",
                                "series": "GEAR_AND_HACKS",
                                "subject": "Collecting pine resin for wet campfire ignition",
                                "angle_hook": "Pine resin burns in rain",
                                "wiki_titles": ["Pine_resin"],
                                "visual_queries": ["pine tree resin"],
                                "location_name": "",
                                "mood": "FOREST_RAIN",
                                "inspired_by_pattern": "Bushcraft fire hack",
                            },
                            {
                                "topic_id": "trend_kackar_duplicate_3",
                                "series": "TURKEY_AND_EURASIA_HIDDEN",
                                "subject": "Backcountry camping in Kaçkar Mountains",
                                "angle_hook": "Alpine ridge",
                                "wiki_titles": ["Kaçkar_Mountains"],
                                "visual_queries": ["kackar mountains turkey"],
                                "location_name": "Kaçkar Mountains National Park, Turkey",
                                "mood": "ALPINE_WIND",
                                "inspired_by_pattern": "Hidden Eurasia spot",
                            },
                            {
                                "topic_id": "trend_altitude_boil_cooking_myth",
                                "series": "EXTREME_WEATHER_NATURE",
                                "subject": "Why boiling water at high altitude leaves backcountry meals undercooked",
                                "angle_hook": "Lower air pressure changes boiling physics",
                                "wiki_titles": ["High-altitude_cooking"],
                                "visual_queries": ["camping stove mountain snow"],
                                "location_name": "",
                                "mood": "ALPINE_WIND",
                                "inspired_by_pattern": "Counter-intuitive mountain physics",
                            },
                            {
                                "topic_id": "trend_paracord_wet_stretch_guylines",
                                "series": "GEAR_AND_HACKS",
                                "subject": "Why nylon paracord sags in overnight rain while dyneema guylines stay taut",
                                "angle_hook": "Hydrophilic fibers silently collapse taut tarps",
                                "wiki_titles": ["Parachute_cord"],
                                "visual_queries": ["rain tarp guyline forest"],
                                "location_name": "",
                                "mood": "FOREST_RAIN",
                                "inspired_by_pattern": "Practical shelter rigging physics",
                            },
                        ],
                    }
                )
            )

    import campuncharted.trend_radar as trend_radar_mod

    orig_client = trend_radar_mod.genai.Client
    trend_radar_mod.genai.Client = lambda **kw: SimpleNamespace(models=FakeTrendModels())
    try:
        res = synthesize_trending_topics(
            [
                {
                    "title": "Camping hack #shorts",
                    "views": 50000,
                    "age_days": 3.0,
                    "views_per_day": 16666.0,
                    "outlier_ratio": 12.0,
                    "duration_sec": 35,
                }
            ],
            store,
            api_key="dummy",
        )
    finally:
        trend_radar_mod.genai.Client = orig_client

    assert prompts_seen and "Pine Resin" in prompts_seen[0]
    assert res["added"] == 1  # Only genuinely new paracord idea added; pine resin, Kackar & catalog boiling duplicates rejected!
    saved = json.loads((store.state_dir / "trending_topics.json").read_text(encoding="utf-8"))
    saved_ids = [t["topic_id"] for t in saved["topics"]]
    assert "trend_paracord_wet_stretch_guylines" in saved_ids
    assert "trend_altitude_boil_cooking_myth" not in saved_ids
    assert "trend_pine_resin_fatwood_fire" not in saved_ids
    assert "trend_pine_resin_duplicate_2" not in saved_ids
    assert "trend_kackar_2" not in saved_ids
    assert "trend_kackar_duplicate_3" not in saved_ids


def test_wikimedia_asset_key_is_deterministic_sha256() -> None:
    import hashlib
    from campuncharted.media_engine import search_wikimedia_commons

    title = "File:Banff_Moraine_Lake_Sunrise.webm"
    expected_key = f"wmc_{hashlib.sha256(title.encode('utf-8')).hexdigest()[:12]}"

    class FakeResp:
        status_code = 200

        def json(self):
            return {
                "query": {
                    "pages": {
                        "1": {
                            "title": title,
                            "imageinfo": [
                                {
                                    "mime": "video/webm",
                                    "width": 1920,
                                    "height": 1080,
                                    "size": 5_000_000,
                                    "duration": 14.0,
                                    "url": "https://upload.wikimedia.org/test.webm",
                                    "descriptionurl": "https://commons.wikimedia.org/wiki/" + title,
                                    "extmetadata": {
                                        "LicenseShortName": {"value": "CC BY 4.0"},
                                        "Artist": {"value": "Jane Doe"},
                                    },
                                }
                            ],
                        }
                    }
                }
            }

    fake_session = SimpleNamespace(get=lambda *a, **kw: FakeResp())
    assets = search_wikimedia_commons("Banff lake", session=fake_session)
    assert len(assets) == 1
    assert assets[0].asset_key == expected_key


def test_doc_validation_chunked_translation_and_invalid_json_fallback() -> None:
    import json
    from campuncharted.content_engine import (
        TranslationBatch,
        _generate_structured_with_fallback,
        translate_subtitles_and_metadata,
        validate_and_polish_documentary_script,
    )

    topic = DOCUMENTARY_TOPICS[0]
    raw_doc = DocumentaryScript(
        title="Banff Hidden Glacial Valleys #Documentary...",
        thumbnail_hook="NEON GLACIER LAKES",
        description_intro="Deep in the Canadian Rockies.",
        pinned_comment="Have you hiked Banff?",
        tags=["#banff", "<script>", "rockies", "banff", "a" * 40],
        chapters=[
            DocumentaryChapter(chapter_title="Chapter 1: Into The Ice", narration="Chapter 1: " + ("glacial " * 130), visual_queries=[]),
            DocumentaryChapter(chapter_title="Chapter 2: Rock Flour", narration="mineral " * 130, visual_queries=["banff lake"]),
            DocumentaryChapter(chapter_title="Chapter 3: Grizzly Trails", narration="wildlife " * 130, visual_queries=["bear forest"]),
            DocumentaryChapter(chapter_title="Chapter 4: Alpine Dusk", narration="mountain " * 130, visual_queries=["alpine dusk"]),
        ],
    )
    polished = validate_and_polish_documentary_script(raw_doc, topic)
    assert "#" not in polished.title and "..." not in polished.title
    assert all("<" not in t and ">" not in t and "#" not in t and len(t) <= 30 for t in polished.tags)
    assert polished.chapters[0].chapter_title == "Into The Ice"
    assert not polished.chapters[0].narration.startswith("Chapter 1:")
    assert len(polished.chapters[0].visual_queries) >= 1

    # Verify _generate_structured_with_fallback falls back on empty / malformed JSON response
    models_called: list[str] = []

    class FakeFallbackModels:
        def list(self):
            return [
                SimpleNamespace(name="models/gemini-3.5-flash", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/gemini-3.8-flash", supported_actions=["generateContent"]),
            ]

        def generate_content(self, *, model: str, contents: str, config: dict):
            models_called.append(model)
            if model == "gemini-3.5-flash":
                return SimpleNamespace(text="")  # Empty response -> must fall back, not crash!
            return SimpleNamespace(
                text=json.dumps({"localized_title": "Ok", "localized_description": "Desc", "translated_lines": ["A"]})
            )

    used, parsed = _generate_structured_with_fallback(
        SimpleNamespace(models=FakeFallbackModels()),
        prompt="hi",
        schema=TranslationBatch,
        temperature=0.2,
    )
    assert models_called == ["gemini-3.5-flash", "gemini-3.8-flash"]
    assert used == "gemini-3.8-flash"
    assert parsed.localized_title == "Ok"

    # Verify chunked subtitle translation handles 60 lines in chunks of 25 (25 + 25 + 10)
    chunk_sizes_seen: list[int] = []

    class FakeChunkModels:
        def list(self):
            return [SimpleNamespace(name="models/gemini-3.5-flash", supported_actions=["generateContent"])]

        def generate_content(self, *, model: str, contents: str, config: dict):
            json_blob = contents.split("INPUT JSON:\n", 1)[1].strip()
            data = json.loads(json_blob)
            lines = data["lines"]
            chunk_sizes_seen.append(len(lines))
            if "title" in data:
                out = {
                    "localized_title": "Titulo",
                    "localized_description": "Descripcion",
                    "translated_lines": [f"ES:{x}" for x in lines],
                }
            else:
                out = {"translated_lines": [f"ES:{x}" for x in lines]}
            return SimpleNamespace(text=json.dumps(out))

    res = translate_subtitles_and_metadata(
        title="Doc Title",
        description="Long documentary description with chapters",
        lines=[f"Line {i}" for i in range(60)],
        target_lang="es",
        api_key="dummy",
        chunk_size=25,
        client=SimpleNamespace(models=FakeChunkModels()),
    )
    assert chunk_sizes_seen == [25, 25, 10]
    assert len(res.translated_lines) == 60
    assert res.translated_lines[0] == "ES:Line 0"
    assert res.translated_lines[-1] == "ES:Line 59"


def test_ass_hook_banner_hex_and_word_timing_bounds(tmp_path: Path) -> None:
    # Verify 8-digit ASS BackColour hex literal in HookBanner
    words = build_word_timings(
        "Stay dry out there.",
        [
            {"type": "WordBoundary", "offset_sec": 0.1, "duration_sec": 0.3, "text": "Stay"},
            # Overshooting offset past clip_duration must clamp cleanly so end >= start
            {"type": "WordBoundary", "offset_sec": 5.0, "duration_sec": 0.2, "text": "dry"},
        ],
        timeline_offset=0.0,
        clip_duration=1.5,
    )
    assert all(w.end >= w.start for w in words)
    beats = [BeatAudio(index=0, text="Stay dry", audio_path=tmp_path / "b.wav", start=0.0, duration=1.5, words=words)]
    ass_path = generate_shorts_karaoke_ass(beats, tmp_path / "hook.ass", hook_banner="STAY DRY")
    ass_text = ass_path.read_text(encoding="utf-8")
    assert "&HA0000000," in ass_text
    assert "&HA000000," not in ass_text


def test_v3_short_script_guardrails_enforce_fast_hook_and_seamless_loop() -> None:
    from campuncharted.topic_catalog import ShortTopic

    topic = ShortTopic(
        topic_id="mistake_sleeping_bag_ground_cold_test",
        series="CAMP_MISTAKES",
        subject="Compressed Down Sleeping Bag Ground Heat Loss",
        angle_hook="Why a $500 sleeping bag still freezes you without an insulated pad",
        visual_queries=("winter tent snow", "sleeping bag tent"),
    )

    def _make_script(first_line: str, last_line: str, extra_beats: int = 0) -> ShortScript:
        beats = [
            ShortBeat(narration=first_line, visual_query="winter tent snow"),
            ShortBeat(narration="Your body weight crushes lofted down insulation completely flat against cold earth.", visual_query="sleeping bag tent"),
            ShortBeat(narration="Frozen soil pulls core heat away sixty times faster than still night air.", visual_query="frozen ground frost"),
            ShortBeat(narration="That silent conductive drain triggers dangerous uncontrollable shivering inside an hour.", visual_query="snowy pine forest"),
            ShortBeat(narration="Slide an insulated sleeping pad or thick evergreen pine boughs underneath first.", visual_query="pine tree branches"),
        ]
        for i in range(extra_beats):
            beats.append(
                ShortBeat(
                    narration=f"Extra rambling filler beat number {i} that adds way too many unnecessary words to stretch the runtime.",
                    visual_query="mountain forest",
                )
            )
        beats.append(ShortBeat(narration=last_line, visual_query="winter campsite morning"))
        return ShortScript(
            title="Why a $500 Sleeping Bag Still Freezes You",
            thumbnail_hook="NEVER SKIP THIS LAYER PLEASE",
            pill_label="WINTER SURVIVAL RULE",
            description_hook="Ground cold beats expensive bags. What pad do you pack?",
            pinned_comment="What R-value pad do you trust below freezing?",
            tags=["winter camping", "sleeping pad", "camping mistakes"],
            beats=beats,
        )

    # 1. Beat 1 over 13 words must be rejected (too slow for 2s hook)
    slow_hook = _make_script(
        "This really expensive winter sleeping bag you just bought online at the store will completely fail you tonight.",
        "Skip that thin pad underneath and...",
    )
    with pytest.raises(ValueError, match="too slow"):
        validate_and_polish_short_script(slow_hook, topic)

    # 2. Swipe-triggering "Would you...?" closing question must be rejected
    bad_closer = _make_script(
        "A five-hundred-dollar sleeping bag can still freeze you.",
        "Would you ever sleep on snow without a pad?",
    )
    with pytest.raises(ValueError, match="closing question"):
        validate_and_polish_short_script(bad_closer, topic)

    # 3. Valid V3/V6 seamless-loop script trims excess beats into 58-78w, caps thumbnail_hook, and activates punch_zoom
    valid_verbose = _make_script(
        "A five-hundred-dollar sleeping bag can still freeze you.",
        "Skip that one thin layer underneath and...",
        extra_beats=3,
    )
    polished = validate_and_polish_short_script(valid_verbose, topic, series_number=7)
    word_count = sum(len(b.narration.split()) for b in polished.beats)
    assert 58 <= word_count <= 78
    assert polished.beats[0].punch_zoom is True
    assert polished.beats[-2].punch_zoom is True
    assert len(polished.thumbnail_hook) <= 18
    assert polished.pill_label == "RULE #07"
    assert polished.beats[-1].narration.startswith("Skip that one thin layer")


def test_v3_karaoke_ass_alert_highlight_and_clean_hook_banner(tmp_path: Path) -> None:
    line = "Never pay 500 dollars for a deadly trap."
    words = build_word_timings(line, [], timeline_offset=0.0, clip_duration=2.4)
    beats = [BeatAudio(index=0, text=line, audio_path=tmp_path / "b.wav", start=0.0, duration=2.4, words=words)]
    ass_path = generate_shorts_karaoke_ass(
        beats,
        tmp_path / "viral.ass",
        pill_label="WINTER TRAP",
        hook_banner="NEVER DO THIS",
    )
    ass_text = ass_path.read_text(encoding="utf-8")
    # HookBanner present without competing TopPill dialogue at t=0
    assert "Dialogue: 2,0:00:00.00,0:00:01.35,HookBanner" in ass_text
    assert "Dialogue: 1,0:00:00.00" not in ass_text
    # Alert words (NEVER / 500 / DEADLY / TRAP) pop in coral-red, normal words in viral gold
    assert r"\c&H003B4DFF&" in ass_text
    assert r"\c&H003BD4FF&" in ass_text


def test_v3_topic_picker_focuses_on_core_viral_series_unless_overridden(tmp_path: Path) -> None:
    from campuncharted.config import SHORTS_ACTIVE_VIRAL_SERIES

    store = StateStore(tmp_path / "viral_series_state")
    for i in range(6):
        picked = pick_next_short_topic(store)
        assert picked.series in SHORTS_ACTIVE_VIRAL_SERIES
        store.record_topic(topic_id=picked.topic_id, series=picked.series, title=f"Short {i}", format_type="short")

    # Explicit override still allows WILD_STAYS when manually requested
    manual = pick_next_short_topic(store, series_override="WILD_STAYS")
    assert manual.series == "WILD_STAYS"


def test_v3_fetch_beat_synced_clips_matches_every_beat_and_skips_dark_hook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import campuncharted.media_engine as media_mod
    from campuncharted.config import ApiCredentials
    from campuncharted.media_engine import MediaAsset, fetch_beat_synced_clips

    store = StateStore(tmp_path / "media_state")
    queries_searched: list[str] = []

    def fake_pexels(query: str, *, orientation: str, api_key: str, store: StateStore, per_page: int = 10, session=None):
        queries_searched.append(query)
        slug = query.replace(" ", "_")
        return [
            MediaAsset(
                asset_key=f"pex_{slug}_dark",
                provider="Pexels",
                asset_id=f"{slug}_dark",
                download_url=f"https://example.com/{slug}_dark.mp4",
                page_url="",
                title=slug,
                author="A",
                license_name="Pexels",
                width=1080,
                height=1920,
                duration=12.0,
            ),
            MediaAsset(
                asset_key=f"pex_{slug}_bright1",
                provider="Pexels",
                asset_id=f"{slug}_bright1",
                download_url=f"https://example.com/{slug}_bright1.mp4",
                page_url="",
                title=slug,
                author="B",
                license_name="Pexels",
                width=1080,
                height=1920,
                duration=14.0,
            ),
            MediaAsset(
                asset_key=f"pex_{slug}_bright2",
                provider="Pexels",
                asset_id=f"{slug}_bright2",
                download_url=f"https://example.com/{slug}_bright2.mp4",
                page_url="",
                title=slug,
                author="C",
                license_name="Pexels",
                width=1080,
                height=1920,
                duration=15.0,
            ),
        ]

    def fake_download(asset: MediaAsset, dest_path: Path, *, session=None) -> bool:
        dest_path.write_bytes(b"fake-mp4-bytes")
        asset.local_path = dest_path
        return True

    def fake_probe(path: Path, duration: float, probe_dir: Path, tag: str):
        if "_dark" in path.name:
            return (12.0, 20.0)  # Dark clip must be skipped!
        return (125.0, 48.0)  # Bright, high-contrast clip passes

    monkeypatch.setattr(media_mod, "search_pexels", fake_pexels)
    monkeypatch.setattr(media_mod, "search_pixabay", lambda *a, **kw: [])
    monkeypatch.setattr(media_mod, "download_asset", fake_download)

    beat_queries = ["winter tent snow", "sleeping bag floor", "frozen ground ice", "pine branches forest"]
    matched = fetch_beat_synced_clips(
        beat_queries,
        orientation="portrait",
        work_dir=tmp_path / "work",
        creds=ApiCredentials(pexels_api_key="dummy"),
        store=store,
        clips_per_beat=1,
        hook_clips=2,
        brightness_probe=fake_probe,
    )

    assert len(matched) == 4
    # Every single beat query was searched (no stopping after Beat 2!)
    assert queries_searched == beat_queries
    # Beat 0 skipped the dark clip and got 2 bright clips from Beat 0's own query
    assert len(matched[0]) == 2
    assert all("winter_tent_snow_bright" in c.asset_key for c in matched[0])
    assert all(c.beat_index == 0 for c in matched[0])
    # Beat 3 got a bright clip matching Beat 3's own query
    assert len(matched[3]) == 1
    assert "pine_branches_forest_bright" in matched[3][0].asset_key
    assert matched[3][0].beat_index == 3


def test_v3_subtitle_queue_reserves_daily_quota_for_english_cc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import campuncharted.youtube_engine as yt_mod
    from campuncharted.config import ApiCredentials
    from campuncharted.content_engine import TranslationBatch
    from campuncharted.youtube_engine import enqueue_video_for_post_processing, process_subtitle_queue

    store = StateStore(tmp_path / "reserve_state")
    cues = [(0.0, 2.0, "Never camp under dead trees.")]
    enqueue_video_for_post_processing(
        store,
        video_id="vid_existing",
        title="Existing Short",
        description="Desc",
        cues=cues,
        comment_posted=True,
    )
    # Mark 'en' already done so backfill tries non-English languages (es, tr, de, fr)
    q = store.get_subtitle_queue()
    q["videos"]["vid_existing"]["done_langs"] = ["en"]
    q["videos"]["vid_existing"]["localized_langs"] = ["es", "tr", "de", "fr"]
    store.save_subtitle_queue(q)

    uploaded: list[tuple[str, str]] = []

    class FakeCaptions:
        def insert(self, **kwargs):
            snip = kwargs["body"]["snippet"]
            uploaded.append((snip["videoId"], snip["language"]))
            return SimpleNamespace(execute=lambda: {"id": "cap"})

    fake_yt = SimpleNamespace(captions=lambda: FakeCaptions())
    monkeypatch.setattr(
        yt_mod,
        "translate_subtitles_and_metadata",
        lambda **kw: TranslationBatch(localized_title="T", localized_description="D", translated_lines=["L"]),
    )

    now = datetime(2026, 11, 25, 10, 0, 0, tzinfo=timezone.utc)
    # Daily budget 1800 with 1250 EN reserve -> non-English backfill caps at 550 (max 1x400 = 400 units)
    stats_backfill = process_subtitle_queue(
        fake_yt,
        store,
        ApiCredentials(gemini_api_key="dummy"),
        tmp_path / "work_bf",
        daily_budget=1800,
        now_utc=now,
    )
    assert stats_backfill["quota_used_today"] == 400
    assert len(uploaded) == 1  # Left 1400 units unspent for 2 daily Shorts + 1 Documentary EN CC + localizations!

    # Later the same day, 2 fresh Shorts + 1 Documentary are uploaded -> ALL THREE get English CC!
    for vid_id in ("vid_fresh_short_1", "vid_fresh_short_2", "vid_fresh_doc_1"):
        enqueue_video_for_post_processing(
            store,
            video_id=vid_id,
            title=f"Fresh {vid_id}",
            description="Desc",
            cues=cues,
            comment_posted=True,
        )
        stats_fresh = process_subtitle_queue(
            fake_yt,
            store,
            ApiCredentials(gemini_api_key=""),
            tmp_path / f"work_{vid_id}",
            daily_budget=1800,
            max_captions=1,
            now_utc=now,
        )
        assert (vid_id, "en") in uploaded
        assert stats_fresh["captions_uploaded"] == 1
    assert stats_fresh["quota_used_today"] == 1600


def test_pro_thumbnail_ai_discovery_generation_fallback_and_compositor(tmp_path: Path) -> None:
    import io
    from PIL import Image
    from campuncharted.cli import _derive_hook_from_title
    from campuncharted.thumbnail_engine import (
        build_thumbnail_scene_prompt,
        generate_ai_thumbnail_background,
        generate_thumbnail,
        list_candidate_image_models,
        resolve_thumbnail_background,
    )

    # Create a real high-contrast synthetic landscape JPEG payload for mock Gemini/Imagen responses
    from PIL import ImageDraw

    buf = io.BytesIO()
    img = Image.new("RGB", (1280, 720), (18, 42, 74))
    dr = ImageDraw.Draw(img)
    dr.rectangle([0, 0, 1280, 340], fill=(235, 158, 72))
    dr.polygon([(520, 720), (880, 180), (1280, 720)], fill=(230, 238, 245))
    dr.ellipse([360, 400, 820, 620], fill=(24, 198, 205))
    img.save(buf, "JPEG", quality=90)
    valid_jpeg_bytes = buf.getvalue()

    fake_models = [
        SimpleNamespace(name="models/gemini-3.5-flash", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-3.1-flash-image-preview", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/imagen-4.0-generate-001", supported_actions=["predict"]),
    ]

    # 1. Verify dynamic image model discovery prioritizes Gemini image then Imagen, excluding text-only models
    class FakeGeminiImageClient:
        def __init__(self, fail_gemini: bool = False, fail_all: bool = False) -> None:
            self.fail_gemini = fail_gemini
            self.fail_all = fail_all
            self.calls: list[tuple[str, str]] = []
            self.models = self

        def list(self):
            return fake_models

        def generate_content(self, *, model: str, contents: str, config: object):
            self.calls.append(("gemini_image", model))
            if self.fail_gemini or self.fail_all:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            part = SimpleNamespace(inline_data=SimpleNamespace(data=valid_jpeg_bytes))
            return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])

        def generate_images(self, *, model: str, prompt: str, config: object):
            self.calls.append(("imagen", model))
            if self.fail_all:
                raise RuntimeError("503 UNAVAILABLE")
            return SimpleNamespace(generated_images=[SimpleNamespace(image=SimpleNamespace(image_bytes=valid_jpeg_bytes))])

    c1 = FakeGeminiImageClient()
    discovered = list_candidate_image_models(c1)
    assert discovered[0] == ("gemini_image", "gemini-3.1-flash-image-preview")
    assert ("imagen", "imagen-4.0-generate-001") in discovered
    assert all(m != "gemini-3.5-flash" for _, m in discovered)

    # Prompt strictly enforces zero text and format-specific composition
    doc_prompt = build_thumbnail_scene_prompt(
        title="Why Banff's Lakes Turn Turquoise",
        hook_text="NEON GLACIER LAKES",
        format_type="documentary",
    )
    assert "NO text" in doc_prompt and "RIGHT 55%" in doc_prompt

    # 2. Gemini native image path succeeds
    ai_doc = generate_ai_thumbnail_background(
        tmp_path / "ai_doc.png",
        title="Banff Turquoise Lakes",
        hook_text="NEON GLACIER LAKES",
        format_type="documentary",
        client=c1,
    )
    assert ai_doc is not None and ai_doc.is_file()
    assert c1.calls == [("gemini_image", "gemini-3.1-flash-image-preview")]

    # 3. Gemini 429 automatically falls back to Imagen
    c2 = FakeGeminiImageClient(fail_gemini=True)
    ai_short = generate_ai_thumbnail_background(
        tmp_path / "ai_short.png",
        title="Why Bear Bags Fail",
        hook_text="BEAR BAG FAIL",
        format_type="short",
        client=c2,
    )
    assert ai_short is not None and ai_short.is_file()
    assert c2.calls == [
        ("gemini_image", "gemini-3.1-flash-image-preview"),
        ("imagen", "imagen-4.0-generate-001"),
    ]

    # 4. When ALL AI models fail, resolve_thumbnail_background returns None/falls back gracefully
    c3 = FakeGeminiImageClient(fail_all=True)
    assert (
        generate_ai_thumbnail_background(
            tmp_path / "ai_fail.png",
            title="Test",
            client=c3,
        )
        is None
    )
    bg_path, source_kind = resolve_thumbnail_background(
        work_dir=tmp_path / "resolve_ok",
        title="Banff",
        format_type="documentary",
        client=c1,
    )
    assert source_kind == "ai" and bg_path.is_file()

    # 5. Compositor renders both 16:9 discovery (gold) and 9:16 danger (coral-red) cleanly under 1.9 MB
    doc_jpg = generate_thumbnail(
        ai_doc,
        tmp_path / "final_doc.jpg",
        hook_text="NEON GLACIER LAKES",
        sub_label="BANFF NATIONAL PARK",
        format_type="documentary",
    )
    short_jpg = generate_thumbnail(
        ai_short,
        tmp_path / "final_short.jpg",
        hook_text="NEVER DO THIS",
        sub_label="CAMPING MISTAKE",
        format_type="short",
    )
    with Image.open(doc_jpg) as im_doc:
        assert im_doc.size == (1280, 720)
    with Image.open(short_jpg) as im_short:
        assert im_short.size == (1080, 1920)
    assert 10_000 < doc_jpg.stat().st_size <= 1_900_000
    assert 10_000 < short_jpg.stat().st_size <= 1_900_000

    # 6. Fallback title -> hook derivation produces crisp <=3 word ALL-CAPS hook
    derived = _derive_hook_from_title("Why Your 10-Foot Bear Bag Is Failing You")
    assert 1 <= len(derived.split()) <= 3
    assert derived == derived.upper()


def test_hd_stock_photo_thumbnail_engine_filters_tourists_and_scores_best(tmp_path: Path) -> None:
    import io
    from PIL import Image, ImageDraw
    from campuncharted.thumbnail_engine import (
        build_photo_search_queries,
        fetch_best_stock_photo_background,
        resolve_thumbnail_background,
        search_pexels_photos,
        search_pixabay_photos,
    )

    def _make_jpeg_bytes(kind: str) -> bytes:
        buf = io.BytesIO()
        if kind == "epic_vivid":
            # Crisp high-contrast turquoise glacier lake + sharp mountain ridges on the right half
            im = Image.new("RGB", (1400, 900), (14, 34, 62))
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 0, 1400, 420], fill=(240, 165, 68))
            dr.polygon([(520, 900), (880, 140), (1240, 900)], fill=(238, 245, 250))
            dr.polygon([(820, 900), (1160, 190), (1400, 900)], fill=(205, 224, 242))
            dr.rectangle([0, 560, 1400, 900], fill=(16, 196, 206))
            for x in range(620, 1360, 36):
                dr.line([(x, 570), (x + 22, 860)], fill=(255, 248, 210), width=5)
        else:
            # Dull low-contrast foggy flat gray image
            im = Image.new("RGB", (1400, 900), (128, 132, 134))
            dr = ImageDraw.Draw(im)
            dr.rectangle([0, 450, 1400, 900], fill=(102, 108, 112))
        im.save(buf, "JPEG", quality=92)
        return buf.getvalue()

    epic_bytes = _make_jpeg_bytes("epic_vivid")
    dull_bytes = _make_jpeg_bytes("dull")

    # 1. Query builder strips question filler words and prioritizes place + scenic nouns + curated queries
    banff_queries = build_photo_search_queries(
        title="Why Banff's Lakes Turn Turquoise: Inside Canada's Wildest Park",
        place_label="BANFF NATIONAL PARK",
        visual_queries=("banff turquoise glacier lake mountains", "canadian rockies moraine lake sunrise"),
        format_type="documentary",
    )
    assert banff_queries
    assert all("why" not in q.lower().split() and "wildest" not in q.lower().split() for q in banff_queries)
    assert "banff" in banff_queries[0].lower() and "turquoise" in banff_queries[0].lower()

    # Generic series labels must be ignored as place labels
    short_queries = build_photo_search_queries(
        title="Why Your 10-Foot Bear Bag Is Failing You",
        place_label="CAMPING MISTAKE",
        visual_queries=("grizzly bear forest wilderness",),
        format_type="short",
    )
    assert all("mistake" not in q.lower() for q in short_queries)
    assert "grizzly bear forest wilderness" in [q.lower() for q in short_queries]

    # 2. Mock Pexels + Pixabay responses with tourist/portrait/canoe shots alongside pure wilderness shots
    class FakeResp:
        def __init__(self, status_code: int = 200, payload: dict | None = None, content: bytes = b"") -> None:
            self.status_code = status_code
            self._payload = payload or {}
            self.content = content

        def json(self):
            return self._payload

    class FakeSession:
        def __init__(self) -> None:
            self.urls_called: list[str] = []

        def get(self, url: str, headers=None, params=None, timeout=15):
            self.urls_called.append(url)
            if "api.pexels.com/v1/search" in url:
                return FakeResp(
                    payload={
                        "photos": [
                            {
                                "id": 101,
                                "width": 4000,
                                "height": 2667,
                                "url": "https://www.pexels.com/photo/smiling-tourist-portrait-banff-101/",
                                "alt": "Smiling woman tourist selfie by Banff lake",
                                "src": {"large2x": "https://img.test/tourist_101.jpg"},
                            },
                            {
                                "id": 102,
                                "width": 4000,
                                "height": 2667,
                                "url": "https://www.pexels.com/photo/woman-sitting-in-canoe-banff-102/",
                                "alt": "Woman sitting in a pink jacket in a canoe on a lake",
                                "src": {"large2x": "https://img.test/canoe_102.jpg"},
                            },
                            {
                                "id": 103,
                                "width": 4000,
                                "height": 2667,
                                "url": "https://www.pexels.com/photo/foggy-mountain-banff-103/",
                                "alt": "Foggy mountain lake in Banff",
                                "src": {"large2x": "https://img.test/dull_103.jpg"},
                            },
                            {
                                "id": 104,
                                "width": 800,
                                "height": 1200,
                                "url": "https://www.pexels.com/photo/vertical-lake-104/",
                                "alt": "Turquoise alpine lake",
                                "src": {"large2x": "https://img.test/wrong_orient_104.jpg"},
                            },
                        ]
                    }
                )
            if "pixabay.com/api/" in url:
                return FakeResp(
                    payload={
                        "hits": [
                            {
                                "id": 201,
                                "imageWidth": 5000,
                                "imageHeight": 3333,
                                "likes": 900,
                                "tags": "tourist, selfie, couple, lake, banff",
                                "pageURL": "https://pixabay.com/photos/tourist-couple-201/",
                                "largeImageURL": "https://img.test/pix_tourist_201.jpg",
                            },
                            {
                                "id": 202,
                                "imageWidth": 5000,
                                "imageHeight": 3333,
                                "likes": 750,
                                "tags": "banff, moraine lake, turquoise, glacier, mountains",
                                "pageURL": "https://pixabay.com/photos/banff-turquoise-glacier-lake-202/",
                                "largeImageURL": "https://img.test/epic_202.jpg",
                            },
                        ]
                    }
                )
            if "epic_202.jpg" in url:
                return FakeResp(content=epic_bytes)
            return FakeResp(content=dull_bytes)

    sess = FakeSession()
    pex = search_pexels_photos("Banff turquoise lake", orientation="landscape", api_key="pex", session=sess)
    assert [c.photo_id for c in pex] == ["103", "102"]  # 101 hard-rejected (tourist/selfie), 104 wrong orientation, 103 tier-0 before 102 tier-1!
    assert pex[0].purity_tier == 0 and pex[1].purity_tier == 1

    pix = search_pixabay_photos("Banff turquoise lake", orientation="landscape", api_key="pix", session=sess)
    assert [c.photo_id for c in pix] == ["202"]  # 201 hard-rejected (tourist/selfie/couple)
    assert pix[0].purity_tier == 0

    # 3. fetch_best_stock_photo_background downloads & scores both providers and picks epic_202 over dull_103 / canoe_102
    best = fetch_best_stock_photo_background(
        tmp_path / "photo_pick",
        title="Why Banff's Lakes Turn Turquoise: Inside Canada's Wildest Park",
        place_label="BANFF NATIONAL PARK",
        format_type="documentary",
        pexels_api_key="pex",
        pixabay_api_key="pix",
        session=sess,
    )
    assert best is not None and best.is_file()
    assert "pixabay_202" in best.name

    # 4. resolve_thumbnail_background falls back cleanly from failed Gemini AI (429) -> 4K stock_photo
    class FailingAIClient:
        def __init__(self) -> None:
            self.models = self

        def list(self):
            return [SimpleNamespace(name="models/gemini-2.5-flash-image", supported_actions=["generateContent"])]

        def generate_content(self, **kwargs):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    bg_path, source_kind = resolve_thumbnail_background(
        work_dir=tmp_path / "resolve_photo",
        title="Why Banff's Lakes Turn Turquoise",
        place_label="BANFF NATIONAL PARK",
        format_type="documentary",
        api_key="dummy",
        pexels_api_key="pex",
        pixabay_api_key="pix",
        client=FailingAIClient(),
        http_session=sess,
    )
    assert source_kind == "stock_photo"
    assert bg_path.is_file() and "pixabay_202" in bg_path.name


def test_v4_documentary_bridge_batched_i18n_health_cooldown_and_progress_bar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    import subprocess
    from PIL import Image
    from campuncharted.content_engine import (
        build_short_description,
        reset_model_cooldowns,
        translate_metadata_multi_lang,
    )
    from campuncharted.subtitle_engine import generate_shorts_karaoke_ass, is_danger_hook
    from campuncharted.topic_catalog import (
        find_unbridged_documentary_short,
        get_latest_uploaded_documentary,
        pick_next_short_topic,
    )
    from campuncharted.video_engine import _finalize_master, create_gradient_scrim
    import campuncharted.youtube_engine as yt_mod
    from campuncharted.config import ApiCredentials
    from campuncharted.youtube_engine import enqueue_video_for_post_processing, process_subtitle_queue

    # 1. Autonomous Documentary-Bridge Engine picks an unbridged uploaded documentary once, then returns to normal rotation
    store = StateStore(tmp_path / "v4_state")
    store.record_documentary(
        "Banff National Park",
        "kvyT0KvImr4",
        "Why Banff's Lakes Turn Turquoise: Inside Canada's Wildest Park",
        391.2,
    )
    latest_doc = get_latest_uploaded_documentary(store)
    assert latest_doc is not None and latest_doc["video_id"] == "kvyT0KvImr4"

    bridge_topic = pick_next_short_topic(store)
    assert bridge_topic.topic_id == "bridge_doc_banff_national_park"
    assert bridge_topic.related_video_id == "kvyT0KvImr4"
    assert "Banff" in bridge_topic.location_name

    sample_script = ShortScript(
        title="Why Banff Lakes Glow Neon Turquoise",
        thumbnail_hook="NEON GLACIER",
        pill_label="BANFF PARK",
        description_hook="Glacial rock flour reflects electric blue sunlight.",
        pinned_comment="Would you hike Banff in autumn?",
        tags=["banff", "glacier", "nature"],
        beats=[
            ShortBeat(narration="Banff lakes glow neon blue without any dye.", visual_query="banff turquoise lake"),
            ShortBeat(narration="Ancient glaciers grind mountain rock into fine dust.", visual_query="glacier ice mountain"),
            ShortBeat(narration="Suspended flour scatters blue and green sunlight back.", visual_query="mountain lake reflection"),
            ShortBeat(narration="In winter the ice locks that color away.", visual_query="snowy alpine lake"),
            ShortBeat(narration="When summer melt hits the valley floor...", visual_query="glacier river valley"),
        ],
    )
    bridge_desc = build_short_description(sample_script, bridge_topic, [], featured_documentary=latest_doc)
    assert "Watch the Full Documentary:" in bridge_desc
    assert "Related Video" in bridge_desc
    assert "4K" not in bridge_desc
    assert "https://youtu.be/" not in bridge_desc

    # Once bridge Short is recorded, next pick MUST return to normal viral Shorts (never duplicate the bridge)
    store.record_topic(
        topic_id=bridge_topic.topic_id,
        series=bridge_topic.series,
        title=sample_script.title,
        video_id="short_bridge_1",
        format_type="short",
    )
    assert find_unbridged_documentary_short(store) is None
    next_topic = pick_next_short_topic(store)
    assert not next_topic.topic_id.startswith("bridge_doc_")
    regular_desc = build_short_description(sample_script, next_topic, [], featured_documentary=latest_doc)
    assert "Full Wilderness Documentary (Related Video):" in regular_desc
    assert "4K" not in regular_desc
    assert "https://youtu.be/" not in regular_desc

    # 2. Gemini in-process health soft-demotion + single-call batched multi-language translation
    reset_model_cooldowns()
    calls_made: list[str] = []

    class FakeFlakyModels:
        def list(self):
            return [
                SimpleNamespace(name="models/gemini-3.5-flash", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/gemini-3.5-flash-lite", supported_actions=["generateContent"]),
            ]

        def generate_content(self, *, model: str, contents: str, config: dict):
            calls_made.append(model)
            if model == "gemini-3.5-flash":
                raise RuntimeError("504 DEADLINE_EXCEEDED")
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "items": [
                            {"lang": "es", "localized_title": "Lagos Turquesa Banff", "localized_description": "Desc ES"},
                            {"lang": "tr", "localized_title": "Banff Turkuaz Gölleri", "localized_description": "Desc TR"},
                            {"lang": "de", "localized_title": "Banff Türkise Seen", "localized_description": "Desc DE"},
                            {"lang": "fr", "localized_title": "Lacs Turquoises Banff", "localized_description": "Desc FR"},
                        ]
                    }
                )
            )

    fake_client = SimpleNamespace(models=FakeFlakyModels())
    res1 = translate_metadata_multi_lang(
        title="Banff Turquoise Lakes",
        description="Desc EN",
        target_langs=["es", "tr", "de", "fr"],
        api_key="dummy",
        client=fake_client,
    )
    assert set(res1.keys()) == {"es", "tr", "de", "fr"}
    assert calls_made == ["gemini-3.5-flash", "gemini-3.5-flash-lite"]

    # Second call in same process MUST skip cooled-down gemini-3.5-flash and hit healthy model immediately!
    calls_made.clear()
    res2 = translate_metadata_multi_lang(
        title="Banff Turquoise Lakes",
        description="Desc EN",
        target_langs=["es", "tr"],
        api_key="dummy",
        client=fake_client,
    )
    assert set(res2.keys()) == {"es", "tr"}
    assert calls_made == ["gemini-3.5-flash-lite"]
    reset_model_cooldowns()

    # Verify process_subtitle_queue PASS 3 invokes translate_metadata_multi_lang once for all 4 languages
    q_store = StateStore(tmp_path / "batch_i18n_state")
    enqueue_video_for_post_processing(
        q_store,
        video_id="vid_batch",
        title="Test Short",
        description="Desc",
        cues=[(0.0, 2.0, "Never camp under dead trees.")],
        comment_posted=True,
    )
    q_data = q_store.get_subtitle_queue()
    q_data["videos"]["vid_batch"]["done_langs"] = ["en", "es", "tr", "de", "fr"]
    q_store.save_subtitle_queue(q_data)

    batch_calls: list[list[str]] = []
    updated_locs: list[dict] = []

    def fake_batch(**kw):
        batch_calls.append(list(kw["target_langs"]))
        return {code: {"title": f"{code.upper()} Title", "description": f"{code.upper()} Desc"} for code in kw["target_langs"]}

    class FakeVideos:
        def list(self, **kw):
            return SimpleNamespace(execute=lambda: {"items": [{"snippet": {"title": "Test"}, "localizations": {}}]})

        def update(self, **kw):
            updated_locs.append(kw["body"]["localizations"])
            return SimpleNamespace(execute=lambda: {"id": "vid_batch"})

    monkeypatch.setattr(yt_mod, "translate_metadata_multi_lang", fake_batch)
    stats = process_subtitle_queue(
        SimpleNamespace(videos=lambda: FakeVideos()),
        q_store,
        ApiCredentials(gemini_api_key="dummy"),
        tmp_path / "batch_work",
        max_captions=1,
    )
    assert len(batch_calls) == 1 and set(batch_calls[0]) == {"es", "tr", "de", "fr"}
    assert stats["localizations_updated"] == 4
    assert len(updated_locs) == 1 and set(updated_locs[0].keys()) == {"es", "tr", "de", "fr"}

    # 3. Danger-matched HookBanner color + real FFmpeg completion progress bar verification
    assert is_danger_hook("NEVER DO THIS") is True
    assert is_danger_hook("NEON GLACIER") is False
    words = build_word_timings("Never camp there.", [], timeline_offset=0.0, clip_duration=2.0)
    beats = [BeatAudio(index=0, text="Never camp there.", audio_path=tmp_path / "a.wav", start=0.0, duration=2.0, words=words)]
    danger_ass = generate_shorts_karaoke_ass(beats, tmp_path / "danger.ass", hook_banner="NEVER DO THIS")
    safe_ass = generate_shorts_karaoke_ass(beats, tmp_path / "safe.ass", hook_banner="NEON GLACIER")
    assert "Style: HookBanner," in danger_ass.read_text(encoding="utf-8")
    assert ",96,&H003B4DFF," in danger_ass.read_text(encoding="utf-8")
    assert ",96,&H003BD4FF," in safe_ass.read_text(encoding="utf-8")

    from campuncharted.video_engine import compute_progress_bar_geometry

    # Render a tiny 2-second 360x640 video with safe-zone red progress bar and verify pixels at t=1.0s
    stitched = tmp_path / "tiny_in.mp4"
    audio = tmp_path / "tiny_in.m4a"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=0x102030:s=360x640:d=2:r=30", "-c:v", "libx264", "-preset", "ultrafast", str(stitched)],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=stereo", "-t", "2", "-c:a", "aac", str(audio)],
        check=True,
    )
    scrim = create_gradient_scrim(tmp_path / "scrim.png", width=360, height=640)
    final_mp4 = _finalize_master(
        stitched,
        audio,
        scrim,
        None,
        tmp_path / "tiny_out.mp4",
        total_duration=2.0,
        preset="ultrafast",
        show_progress_bar=True,
        progress_color="0xFF453A",
        width=360,
        height=640,
    )
    mid_png = tmp_path / "mid_bar.png"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", "1.0", "-i", str(final_mp4), "-frames:v", "1", str(mid_png)],
        check=True,
    )
    bar_x, bar_y, bar_w, bar_h = compute_progress_bar_geometry(360, 640)
    assert bar_y >= 40 and bar_x >= 16  # Safely inside notch/status-bar & horizontal safe zone
    mid_y = bar_y + (bar_h // 2)
    with Image.open(mid_png) as im:
        rgb = im.convert("RGB")
        r_left, g_left, _ = rgb.getpixel((bar_x + bar_w // 4, mid_y))
        r_right, _, _ = rgb.getpixel((bar_x + (3 * bar_w) // 4, mid_y))
        r_top_notch, _, _ = rgb.getpixel((60, 4))
        r_left_margin, _, _ = rgb.getpixel((4, mid_y))
    assert r_left > 200 and g_left < 110  # Filled coral-red bar on left half inside safe zone at t=50%
    assert r_right < 60  # Unfilled dark track on right half inside safe zone at t=50%
    assert r_top_notch < 60  # Unsafe top notch zone (y=4) stays untouched!
    assert r_left_margin < 60  # Left safe margin outside bar stays untouched!


def test_short_description_and_youtube_sanitizer_strip_angle_brackets() -> None:
    from campuncharted.content_engine import ShortBeat, ShortScript, build_short_description
    from campuncharted.topic_catalog import ShortTopic
    from campuncharted.youtube_engine import sanitize_youtube_text

    script = ShortScript(
        title="Why Rain Tarp Angles Matter",
        thumbnail_hook="STOP DOING THIS",
        pill_label="GEAR HACK",
        description_hook="One small tarp pitch mistake floods your camp overnight.",
        key_takeaway="Pitch ridge lines taut with a drip line.",
        faq_question="Does tarp angle stop condensation?",
        faq_answer="Yes, airflow and steep pitch cut interior moisture.",
        pinned_comment="Have you ever woken up to a flooded tent?",
        tags=["camping", "tarp", "outdoors"],
        beats=[ShortBeat(narration="Pitch it wrong and water pours in.", visual_query="camping tarp rain")],
    )
    topic = ShortTopic(
        topic_id="gear_tarp_test",
        series="GEAR_AND_HACKS",
        subject="Tarp ventilation",
        angle_hook="Condensation physics",
        visual_queries=("camping tarp rain",),
    )
    desc = build_short_description(
        script,
        topic,
        [{"url": "https://en.wikipedia.org/wiki/Tarp_tent"}],
        featured_documentary={"video_id": "AjZ0yI5TIKw", "title": "Yellowstone Documentary"},
    )
    assert "<" not in desc and ">" not in desc
    assert "Yellowstone Documentary" in desc
    assert "https://youtu.be/" not in desc
    assert "4K" not in desc
    assert sanitize_youtube_text("Watch -> https://youtu.be/abc <tag>", max_len=100) == "Watch — https://youtu.be/abc tag"


def test_phase1_orphan_repair_fifo_650_limit_and_no_empty_commits(tmp_path: Path) -> None:
    import json
    from campuncharted.comment_engine import run_comment_engagement
    from campuncharted.config import ApiCredentials, DAILY_EN_CAPTION_RESERVE, MAX_USED_MEDIA_IDS
    from campuncharted.youtube_engine import enqueue_video_for_post_processing, process_subtitle_queue

    # 1. Config constants match Faz 1 specifications
    assert DAILY_EN_CAPTION_RESERVE == 1250
    assert MAX_USED_MEDIA_IDS == 650

    # 2. Repo state cleanly repaired orphan video BIrh6btPydk and trimmed used_media_ids to 650 FIFO
    repo_state = Path(__file__).resolve().parents[1] / "state"
    topics = json.loads((repo_state / "topic_history.json").read_text(encoding="utf-8"))["topics"]
    birh_rows = [row for row in topics if row.get("video_id") == "BIrh6btPydk"]
    assert len(birh_rows) == 1
    assert birh_rows[0]["topic_id"] == "trend_bear_hang_branch_breakage"
    assert birh_rows[0]["series"] == "CAMP_MISTAKES"
    assert birh_rows[0]["duration_seconds"] == 21.6

    sched_slots = json.loads((repo_state / "publish_schedule.json").read_text(encoding="utf-8"))["slots"]
    assert any(s.get("video_id") == "BIrh6btPydk" for s in sched_slots)

    used_media = json.loads((repo_state / "used_media_ids.json").read_text(encoding="utf-8"))
    assert used_media["count"] == len(used_media["media_ids"]) <= 650

    # 3. Rolling 650-clip FIFO cap preserves insertion order, evicts oldest first, and refreshes re-used IDs to tail
    fifo_store = StateStore(tmp_path / "fifo_state")
    batch1 = [f"pex_{i:04d}" for i in range(600)]
    fifo_store.record_used_media_ids(batch1)
    assert len(fifo_store.get_used_media_ids_ordered()) == 600
    assert fifo_store.get_used_media_ids_ordered()[0] == "pex_0000"

    batch2 = [f"pex_{i:04d}" for i in range(600, 700)]
    fifo_store.record_used_media_ids(batch2)
    ordered = fifo_store.get_used_media_ids_ordered()
    assert len(ordered) == 650
    assert ordered[0] == "pex_0050"  # Oldest 50 evicted!
    assert ordered[-1] == "pex_0699"  # Newest preserved at tail!
    assert "pex_0000" not in ordered and "pex_0049" not in ordered

    # Re-recording an existing ID refreshes it to the newest tail without duplicating
    fifo_store.record_used_media_ids(["pex_0050"])
    ordered2 = fifo_store.get_used_media_ids_ordered()
    assert len(ordered2) == 650
    assert ordered2[-1] == "pex_0050"
    assert ordered2[0] == "pex_0051"

    # 4. No-op run_comment_engagement MUST NOT rewrite comment_replies.json (prevents empty commits)
    com_store = StateStore(tmp_path / "noop_com")
    com_path = com_store.state_dir / "comment_replies.json"
    initial_com = {
        "updated_at": "2026-11-30T00:00:00+00:00",
        "quota": {"2026-11-30": 50},
        "processed": {"th_existing": {"video_id": "v1", "status": "REPLIED", "at": "2026-11-30T00:00:00+00:00"}},
    }
    com_path.write_text(json.dumps(initial_com, indent=2) + "\n", encoding="utf-8")
    before_com_raw = com_path.read_text(encoding="utf-8")

    fake_yt_empty_comments = SimpleNamespace(
        commentThreads=lambda: SimpleNamespace(list=lambda **kw: SimpleNamespace(execute=lambda: {"items": []}))
    )
    com_stats = run_comment_engagement(fake_yt_empty_comments, com_store, api_key="dummy", dry_run=False)
    assert com_stats["replied"] == 0 and com_stats["skipped"] == 0
    assert com_path.read_text(encoding="utf-8") == before_com_raw  # Byte-for-byte untouched!

    # 5. No-op process_subtitle_queue MUST NOT rewrite subtitle_queue.json (prevents empty commits)
    sub_store = StateStore(tmp_path / "noop_sub")
    enqueue_video_for_post_processing(
        sub_store,
        video_id="vid_done",
        title="Done Short",
        description="Desc",
        cues=[(0.0, 2.0, "All done.")],
        comment_posted=True,
    )
    q = sub_store.get_subtitle_queue()
    q["quota"] = {"2026-11-30": 400}
    q["videos"]["vid_done"]["done_langs"] = ["en", "es", "tr", "de", "fr"]
    q["videos"]["vid_done"]["localized_langs"] = ["es", "tr", "de", "fr"]
    sub_store.save_subtitle_queue(q)
    sub_path = sub_store.state_dir / "subtitle_queue.json"
    before_sub_raw = sub_path.read_text(encoding="utf-8")

    noop_stats = process_subtitle_queue(
        SimpleNamespace(),
        sub_store,
        ApiCredentials(gemini_api_key="dummy"),
        tmp_path / "noop_work",
        now_utc=datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc),
    )
    assert noop_stats["captions_uploaded"] == 0
    assert noop_stats["localizations_updated"] == 0
    assert noop_stats["comments_posted"] == 0
    assert sub_path.read_text(encoding="utf-8") == before_sub_raw  # Byte-for-byte untouched!


def test_v5_video_car_city_filter_and_chapter_synced_fetching(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import campuncharted.media_engine as media_mod
    from campuncharted.config import ApiCredentials
    from campuncharted.media_engine import (
        MediaAsset,
        fetch_beat_synced_clips,
        fetch_chapter_synced_clips,
        is_off_topic_video_clip,
        search_pexels,
        search_pixabay,
        video_wilderness_penalty,
    )

    # 1. Hard-reject cars, cities, traffic, indoor/office, soap bubbles while preserving wilderness & carabiner/savanna
    assert is_off_topic_video_clip("cars-driving-on-highway-traffic-12345", query="mountain pine forest") is True
    assert is_off_topic_video_clip("aerial-city-skyline-buildings-sunset-67890", query="alpine sunset") is True
    assert is_off_topic_video_clip("vibrant-iridescent-soap-bubble-art-36319023", query="yellowstone hot spring") is True
    assert is_off_topic_video_clip("man-typing-laptop-office-desk-11111", query="camping gear") is True
    assert is_off_topic_video_clip("carabiner-rope-knot-lock-outdoor-8726715", query="climbing rope") is False
    assert is_off_topic_video_clip("savanna-acacia-tree-sunset-22222", query="wilderness sunset") is False
    assert is_off_topic_video_clip("misty-pine-forest-camping-tent-99999", query="forest tent") is False
    # Query-aware escape hatch: if query itself explicitly asked for a car, allow it
    assert is_off_topic_video_clip("car-camping-forest-trail-1234", query="car camping") is False
    assert video_wilderness_penalty("mountain-forest-road-view", query="mountain forest") == 1
    assert video_wilderness_penalty("misty-pine-forest-lake", query="mountain forest") == 0

    # 2. Pexels & Pixabay search providers filter out car/city/abstract clips automatically
    class FakeResp:
        def __init__(self, payload: dict) -> None:
            self.status_code = 200
            self.headers: dict[str, str] = {}
            self._payload = payload

        def json(self):
            return self._payload

    class FakeMediaSession:
        def get(self, url: str, params=None, headers=None, timeout=None):
            if "api.pexels.com" in url:
                return FakeResp(
                    {
                        "videos": [
                            {
                                "id": 1001,
                                "duration": 12,
                                "url": "https://www.pexels.com/video/cars-traffic-city-highway-1001/",
                                "user": {"name": "UrbanShooter"},
                                "video_files": [{"link": "https://v/1001.mp4", "file_type": "video/mp4", "width": 1920, "height": 1080}],
                            },
                            {
                                "id": 1002,
                                "duration": 14,
                                "url": "https://www.pexels.com/video/alpine-glacier-lake-sunrise-1002/",
                                "user": {"name": "Carson"},  # Author name containing 'Car' must NEVER cause false reject!
                                "video_files": [{"link": "https://v/1002.mp4", "file_type": "video/mp4", "width": 1920, "height": 1080}],
                            },
                        ]
                    }
                )
            return FakeResp(
                {
                    "hits": [
                        {
                            "id": 2001,
                            "duration": 11,
                            "tags": "city, street, car, night traffic",
                            "pageURL": "https://pixabay.com/videos/city-street-2001/",
                            "user": "CityCam",
                            "videos": {"large": {"url": "https://v/2001.mp4", "width": 1920, "height": 1080}},
                        },
                        {
                            "id": 2002,
                            "duration": 15,
                            "tags": "forest, pine trees, morning mist, wilderness",
                            "pageURL": "https://pixabay.com/videos/forest-mist-2002/",
                            "user": "WildCam",
                            "videos": {"large": {"url": "https://v/2002.mp4", "width": 1920, "height": 1080}},
                        },
                    ]
                }
            )

    store = StateStore(tmp_path / "filter_state")
    sess = FakeMediaSession()
    pex_res = search_pexels("alpine lake", orientation="landscape", api_key="k", store=store, session=sess)
    assert [a.asset_key for a in pex_res] == ["pex_1002"]
    pix_res = search_pixabay("pine forest", orientation="landscape", api_key="k", store=store, session=sess)
    assert [a.asset_key for a in pix_res] == ["pix_2002"]

    # 3. beat_durations fetches 2 distinct clips for long Shorts beats (>3.0s) & chapter fetcher aligns per chapter
    def fake_search_pexels(query: str, *, orientation: str, api_key: str, store: StateStore, per_page: int = 10, session=None):
        slug = query.replace(" ", "_")
        return [
            MediaAsset(
                asset_key=f"pex_{slug}_{idx}",
                provider="Pexels",
                asset_id=f"{slug}_{idx}",
                download_url=f"https://v/{slug}_{idx}.mp4",
                page_url=f"https://pexels.com/video/{slug}-{idx}/",
                title=f"{slug}-{idx}",
                author="Wild",
                license_name="Pexels",
                width=1920 if orientation == "landscape" else 1080,
                height=1080 if orientation == "landscape" else 1920,
                duration=14.0,
            )
            for idx in range(1, 5)
        ]

    def fake_dl(asset: MediaAsset, dest_path: Path, *, session=None) -> bool:
        dest_path.write_bytes(b"mp4")
        asset.local_path = dest_path
        return True

    monkeypatch.setattr(media_mod, "search_pexels", fake_search_pexels)
    monkeypatch.setattr(media_mod, "search_pixabay", lambda *a, **kw: [])
    monkeypatch.setattr(media_mod, "search_wikimedia_commons", lambda *a, **kw: [])
    monkeypatch.setattr(media_mod, "download_asset", fake_dl)

    beat_buckets = fetch_beat_synced_clips(
        ["glacier creek", "campfire pot", "frosty tent"],
        orientation="portrait",
        work_dir=tmp_path / "beat_dur_work",
        creds=ApiCredentials(pexels_api_key="k"),
        store=store,
        clips_per_beat=1,
        hook_clips=2,
        beat_durations=[2.1, 4.2, 2.0],  # Beat 1 > 3.0s -> must fetch 2 distinct clips!
        brightness_probe=lambda *a: (110.0, 45.0),
    )
    assert len(beat_buckets[0]) == 2  # Hook always 2 clips
    assert len(beat_buckets[1]) == 2  # Long beat (>3.0s) fetches 2 distinct clips to avoid jump-cuts!
    assert len(beat_buckets[2]) == 1  # Short beat keeps 1 clip

    ch_buckets = fetch_chapter_synced_clips(
        [["yellowstone geyser steam", "thermal pool"], ["grizzly bear forest", "elk meadow"], ["caldera sunset", "starry sky"]],
        orientation="landscape",
        clips_per_chapter=2,
        work_dir=tmp_path / "doc_ch_work",
        creds=ApiCredentials(pexels_api_key="k"),
        store=store,
        brightness_probe=lambda *a: (115.0, 50.0),
    )
    assert len(ch_buckets) == 3
    assert all(len(b) == 2 for b in ch_buckets)
    assert all(c.beat_index == 0 and ("geyser" in c.asset_key or "thermal" in c.asset_key) for c in ch_buckets[0])
    assert all(c.beat_index == 1 and ("bear" in c.asset_key or "elk" in c.asset_key) for c in ch_buckets[1])
    assert all(c.beat_index == 2 and ("caldera" in c.asset_key or "starry" in c.asset_key) for c in ch_buckets[2])


def test_v5_cinematic_sub_bass_strings_and_assets_music_support(tmp_path: Path) -> None:
    import math
    import wave
    import numpy as np
    from campuncharted.audio_engine import find_music_track, generate_nature_soundscape

    # 1. Procedural V5 cinematic score has strong deep sub-bass (45-100 Hz) + warm bowed-string energy (120-750 Hz)
    synth_wav = generate_nature_soundscape(
        tmp_path / "v5_synth.wav",
        6.5,
        mood="EPIC_DISCOVERY",
        include_hook_swell=False,
        loop_snappy=False,
    )
    with wave.open(str(synth_wav), "rb") as wf:
        sr = wf.getframerate()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    mono = pcm.reshape(-1, 2).mean(axis=1)
    spec = np.abs(np.fft.rfft(mono))
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sr)
    sub_bass_energy = float(np.mean(spec[(freqs >= 45.0) & (freqs <= 100.0)]))
    string_energy = float(np.mean(spec[(freqs >= 120.0) & (freqs <= 750.0)]))
    assert sub_bass_energy > 5.0, f"Expected deep cinematic sub-bass energy, got {sub_bass_energy}"
    assert string_energy > 5.0, f"Expected warm bowed-string harmonic energy, got {string_energy}"

    # 2. assets/music/ discovery matches mood/format and seamlessly loops custom track shorter than target duration
    music_dir = tmp_path / "assets" / "music"
    (music_dir / "shorts").mkdir(parents=True)
    (music_dir / "documentary").mkdir(parents=True)

    def _write_tone_wav(path: Path, hz: float, secs: float = 2.0) -> Path:
        n = int(44100 * secs)
        t = np.linspace(0.0, secs, n, endpoint=False, dtype=np.float32)
        sig = (np.sin(2.0 * math.pi * hz * t) * 0.45 * 32767.0).astype(np.int16)
        stereo = np.stack([sig, sig], axis=1)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(44100)
            wf.writeframes(stereo.tobytes())
        return path

    campfire_short = _write_tone_wav(music_dir / "shorts" / "campfire_night_pulse.wav", 440.0, secs=2.0)
    doc_epic = _write_tone_wav(music_dir / "documentary" / "epic_alpine_score.wav", 330.0, secs=2.0)
    # Tiny/corrupt stub should be ignored by discovery
    (music_dir / "tiny_stub.wav").write_bytes(b"too-small")

    assert find_music_track(music_dir, mood="CAMPFIRE_NIGHT", format_type="short") == campfire_short
    assert find_music_track(music_dir, mood="EPIC_DISCOVERY", format_type="documentary") == doc_epic
    assert find_music_track(tmp_path / "nonexistent", mood="ALPINE_WIND") is None

    # Blend 2.0s custom 440Hz track looped into a 5.0s Shorts bed -> 440Hz custom tone dominates cleanly
    custom_wav = generate_nature_soundscape(
        tmp_path / "v5_custom_bed.wav",
        5.0,
        mood="CAMPFIRE_NIGHT",
        include_hook_swell=False,
        loop_snappy=True,
        music_dir=music_dir,
        format_type="short",
        seed_key="test_short",
    )
    with wave.open(str(custom_wav), "rb") as wf:
        c_sr = wf.getframerate()
        c_frames = wf.getnframes()
        c_pcm = np.frombuffer(wf.readframes(c_frames), dtype=np.int16).astype(np.float32) / 32768.0
    assert c_frames / c_sr >= 5.0
    c_mono = c_pcm.reshape(-1, 2).mean(axis=1)
    c_spec = np.abs(np.fft.rfft(c_mono))
    c_freqs = np.fft.rfftfreq(len(c_mono), d=1.0 / c_sr)
    peak_hz = float(c_freqs[int(np.argmax(c_spec))])
    assert abs(peak_hz - 440.0) < 5.0, f"Expected custom 440Hz music bed to dominate, got peak at {peak_hz:.1f}Hz"


def test_v6_content_engine_word_floor_loop_qa_source_consistency_and_series_badges(tmp_path: Path) -> None:
    from campuncharted.content_engine import (
        SHORT_HARD_MAX_WORDS,
        SHORT_MAX_WORDS,
        SHORT_MIN_WORDS,
        build_short_description,
        format_series_badge,
        validate_loop_closing,
        validate_source_consistency,
    )
    from campuncharted.subtitle_engine import generate_shorts_karaoke_ass
    from campuncharted.topic_catalog import ShortTopic

    assert SHORT_MIN_WORDS == 58
    assert SHORT_MAX_WORDS == 78
    assert SHORT_HARD_MAX_WORDS == 86

    # 1. Series badge formatting
    assert format_series_badge("CAMP_MISTAKES", 4) == "RULE #04"
    assert format_series_badge("EXTREME_WEATHER_NATURE", 12) == "TRAP #12"
    assert format_series_badge("GEAR_AND_HACKS", 3) == "HACK #03"
    assert format_series_badge("WILD_STAYS", 9) == "WILD #09"
    assert format_series_badge("WILD_STAYS", 9, is_bridge=True) == "FULL DOC"

    # 2. Grammatical loop closing QA
    validate_loop_closing(
        "Never pitch your tent inside a dry desert canyon.",
        "Ignore those distant storm clouds upstream and...",
    )
    with pytest.raises(ValueError, match="closed sentence"):
        validate_loop_closing(
            "Never pitch your tent inside a dry desert canyon.",
            "Always camp high on the ridge above the wash.",
        )
    with pytest.raises(ValueError, match="closing question"):
        validate_loop_closing(
            "Never pitch your tent inside a dry desert canyon.",
            "Would you risk camping down in that canyon?",
        )
    with pytest.raises(ValueError, match="Loop seam repeats word"):
        validate_loop_closing(
            "Why this silent cloud means danger.",
            "That sudden pressure drop is exactly why...",
        )

    # 3. Word floor (<58 rejected) + source consistency gate
    topic = ShortTopic(
        topic_id="nature_flash_flood_canyon_test",
        series="EXTREME_WEATHER_NATURE",
        subject="Dry Desert Canyon Flash Floods",
        angle_hook="Storms miles away send walls of water down dry slot canyons",
        visual_queries=("desert slot canyon", "flash flood canyon"),
    )
    sources = [
        {
            "title": "Flash Flood Safety",
            "url": "https://www.weather.gov/safety/flood",
            "extract": (
                "Dry desert canyons channel rainfall from storms 20 miles away into sudden walls of water. "
                "Even clear skies overhead cannot protect campers pitched inside narrow washes."
            ),
        }
    ]

    short_script = ShortScript(
        title="Never Pitch Your Tent In a Dry Canyon",
        thumbnail_hook="DRY CANYON TRAP",
        pill_label="NATURE",
        description_hook="Blue sky overhead can hide a flash flood miles upstream.",
        pinned_comment="Have you ever seen a dry wash flood suddenly?",
        tags=["camping", "flash flood", "canyon"],
        beats=[
            ShortBeat(narration="Never pitch your tent inside a dry desert canyon.", visual_query="desert slot canyon"),
            ShortBeat(narration="Storms twenty miles upstream dump rain fast.", visual_query="dark storm clouds"),
            ShortBeat(narration="Bare bedrock cannot absorb that sudden water.", visual_query="wet canyon rock"),
            ShortBeat(narration="A wall of mud arrives without warning.", visual_query="muddy river flood"),
            ShortBeat(narration="Ignore distant rain clouds upstream and...", visual_query="canyon sunset"),
        ],
    )
    with pytest.raises(ValueError, match="Short script too short"):
        validate_and_polish_short_script(short_script, topic, sources=sources, series_number=5)

    grounded_script = ShortScript(
        title="Never Pitch Your Tent In a Dry Canyon 4K",
        thumbnail_hook="DRY CANYON TRAP",
        pill_label="NATURE",
        description_hook="Blue sky overhead can hide a flash flood miles upstream.",
        pinned_comment="Have you ever checked upstream radar before camping?",
        tags=["camping", "flash flood", "canyon"],
        beats=[
            ShortBeat(narration="Never pitch your tent inside a dry desert canyon.", visual_query="desert slot canyon"),
            ShortBeat(narration="Clear blue skies directly overhead fool hikers into setting camp on flat sand.", visual_query="camping desert canyon"),
            ShortBeat(narration="Meanwhile a summer thunderstorm twenty miles upstream dumps rain onto bare bedrock.", visual_query="dark storm clouds mountains"),
            ShortBeat(narration="Narrow sandstone walls funnel every drop into a roaring wall of mud and boulders.", visual_query="rushing muddy river"),
            ShortBeat(narration="By the time you hear thunder echoing down the canyon gorge, all exit routes vanish.", visual_query="narrow canyon cliffs"),
            ShortBeat(narration="Always climb onto high rocky benches before dark, because...", visual_query="camp high mountain ridge"),
        ],
    )
    polished = validate_and_polish_short_script(grounded_script, topic, sources=sources, series_number=5)
    wc = sum(len(b.narration.split()) for b in polished.beats)
    assert SHORT_MIN_WORDS <= wc <= SHORT_MAX_WORDS
    assert polished.pill_label == "TRAP #05"
    assert "4K" not in polished.title

    # Hallucinated year / casualty / fake free-camping law must be blocked by source consistency gate
    hallucinated_year = grounded_script.model_copy(
        update={
            "beats": [
                grounded_script.beats[0],
                ShortBeat(narration="In 1987 rangers recorded a massive surge down this narrow desert wash.", visual_query="desert canyon"),
                *grounded_script.beats[2:],
            ]
        }
    )
    with pytest.raises(ValueError, match="unverified historical year"):
        validate_source_consistency(hallucinated_year, topic, sources)

    hallucinated_deaths = grounded_script.model_copy(
        update={
            "beats": [
                grounded_script.beats[0],
                ShortBeat(narration="Over 42 hikers died inside this exact dry canyon last summer.", visual_query="desert canyon"),
                *grounded_script.beats[2:],
            ]
        }
    )
    with pytest.raises(ValueError, match="unverified casualty"):
        validate_source_consistency(hallucinated_deaths, topic, sources)

    hallucinated_free_camp = grounded_script.model_copy(
        update={
            "beats": [
                grounded_script.beats[0],
                ShortBeat(narration="You can wild camp completely free legally anywhere along this canyon rim.", visual_query="desert canyon"),
                *grounded_script.beats[2:],
            ]
        }
    )
    with pytest.raises(ValueError, match="free/legal unrestricted camping"):
        validate_source_consistency(hallucinated_free_camp, topic, sources)

    # 4. Numbered series TopPill renders AFTER HookBanner fades (1.40s-3.60s) with zero t=0 overlap
    words = build_word_timings("Never pitch your tent inside a canyon.", [], timeline_offset=0.0, clip_duration=4.0)
    beats = [BeatAudio(index=0, text="Never pitch your tent inside a canyon.", audio_path=tmp_path / "b.wav", start=0.0, duration=4.0, words=words)]
    ass_path = generate_shorts_karaoke_ass(
        beats,
        tmp_path / "v6_series.ass",
        pill_label="TRAP #05",
        hook_banner="DRY CANYON TRAP",
    )
    ass_text = ass_path.read_text(encoding="utf-8")
    assert "Dialogue: 2,0:00:00.00,0:00:01.35,HookBanner" in ass_text
    assert "Dialogue: 1,0:00:01.40,0:00:03.60,TopPill" in ass_text
    assert "TRAP #05" in ass_text

    # 5. Bridge Short description has Related Video pointer, no 4K, no dead youtu.be URL
    bridge_topic = ShortTopic(
        topic_id="bridge_doc_patagonia",
        series="WILD_STAYS",
        subject="Patagonia Windstorms",
        angle_hook="Katabatic gusts flatten tents in seconds",
        visual_queries=("patagonia wind mountain",),
        location_name="Torres del Paine, Chile",
        related_video_id="doc12345678",
        related_video_title="Patagonia's Deadliest Wind Corridor",
    )
    bridge_desc = build_short_description(polished, bridge_topic, sources)
    assert "Related Video" in bridge_desc
    assert "Patagonia's Deadliest Wind Corridor" in bridge_desc
    assert "4K" not in bridge_desc
    assert "https://youtu.be/" not in bridge_desc


def test_v6_trend_radar_clickfarm_dedup_english_and_pexels_shootability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import campuncharted.trend_radar as trend_mod
    from campuncharted.trend_radar import (
        MIN_COMMENT_VIEW_RATIO,
        MIN_LIKE_VIEW_RATIO,
        canonical_outlier_title,
        is_clickfarm_spam,
        is_english_title,
        is_idea_pexels_shootable,
        scan_youtube_camping_trends,
    )

    assert MIN_LIKE_VIEW_RATIO == 0.015
    assert MIN_COMMENT_VIEW_RATIO == 0.0005

    # 1. Clickfarm spam filter catches bought views (low like/view or low comment/view)
    assert is_clickfarm_spam(views=1_200_000, likes=3_600, comments=120) is True  # 0.30% likes, 0.01% comments
    assert is_clickfarm_spam(views=500_000, likes=12_000, comments=50) is True   # 2.4% likes, 0.01% comments
    assert is_clickfarm_spam(views=200_000, likes=2_000, comments=400) is True   # 1.0% likes, 0.20% comments
    assert is_clickfarm_spam(views=200_000, likes=6_000, comments=300) is False  # 3.0% likes, 0.15% comments

    # 2. English language guard rejects non-English viral spam while keeping real English titles
    assert is_english_title("Never Pitch Your Tent Under Dead Pine Trees #shorts") is True
    assert is_english_title("Solo Winter Camping in Montana Snowstorm") is True
    assert is_english_title("Kış Kampında Çadır Kurarken Yapılan En Büyük Hata") is False
    assert is_english_title("Cómo acampar en la montaña sin pasar frío en invierno") is False
    assert is_english_title("Cắm trại một mình trong rừng sâu giữa cơn bão") is False
    assert is_english_title("Зимний кемпинг в горах при минус 30") is False

    # 3. Canonical title deduplication normalizes hashtags/punctuation/casing
    assert canonical_outlier_title("Solo Camping In Rain! #shorts #camping") == canonical_outlier_title(
        "solo camping in rain #fyp"
    )

    # 4. Pexels shootability check blocks DIY/urban/household concepts offline and probes Pexels when key + store given
    assert is_idea_pexels_shootable(
        ["diy plastic bottle jerrycan camp sink", "camping forest"],
        subject="Plastic Jerrycan Sink DIY",
        pexels_api_key="",
    ) is False
    assert is_idea_pexels_shootable(
        ["winter camping tent snowstorm", "alpine pine trees blizzard"],
        subject="Snow Storm Tent Pitch",
        pexels_api_key="",
    ) is True

    probe_store = StateStore(tmp_path / "pexels_probe_state")

    def _fake_search_pexels(query: str, *, orientation: str, api_key: str, store: StateStore, per_page: int, session=None):
        if "lightning" in query.lower():
            return [{"id": 999, "duration": 8}]
        return []

    monkeypatch.setattr(trend_mod, "search_pexels", _fake_search_pexels)
    assert is_idea_pexels_shootable(
        ["storm lightning mountain tent", "dark clouds ridge"],
        subject="Lightning Tent Mistake",
        pexels_api_key="fake_key",
        store=probe_store,
    ) is True
    assert is_idea_pexels_shootable(
        ["completely nonexistent xyzzy footage"],
        subject="Obscure Invisible Concept",
        pexels_api_key="fake_key",
        store=probe_store,
    ) is False

    # 5. scan_youtube_camping_trends filters clickfarm spam, non-English, and duplicate titles
    class _Exec:
        def __init__(self, payload: dict):
            self._payload = payload

        def execute(self) -> dict:
            return self._payload

    class FakeYouTube:
        def search(self):
            return self

        def list(self, **kwargs):
            if "q" in kwargs:
                return _Exec(
                    {
                        "items": [
                            {"id": {"videoId": "spam_vid"}},
                            {"id": {"videoId": "tr_vid"}},
                            {"id": {"videoId": "dup_1"}},
                            {"id": {"videoId": "dup_2"}},
                            {"id": {"videoId": "good_2"}},
                        ]
                    }
                )
            if "id" in kwargs and "contentDetails" in kwargs.get("part", ""):
                return _Exec(
                    {
                        "items": [
                            {
                                "id": "spam_vid",
                                "snippet": {"title": "Crazy Camping Trick #shorts", "channelId": "ch_spam", "channelTitle": "SpamFarm", "publishedAt": "2026-12-01T00:00:00Z"},
                                "statistics": {"viewCount": "1000000", "likeCount": "3000", "commentCount": "100"},
                                "contentDetails": {"duration": "PT35S"},
                            },
                            {
                                "id": "tr_vid",
                                "snippet": {"title": "Ormanda Çadır Kurarken Bunu Asla Yapma", "channelId": "ch_tr", "channelTitle": "KampTR", "publishedAt": "2026-12-01T00:00:00Z"},
                                "statistics": {"viewCount": "250000", "likeCount": "12000", "commentCount": "400"},
                                "contentDetails": {"duration": "PT30S"},
                            },
                            {
                                "id": "dup_1",
                                "snippet": {"title": "Never Pitch Your Tent In a Dry Creek #shorts", "channelId": "ch_a", "channelTitle": "WildA", "publishedAt": "2026-12-01T00:00:00Z"},
                                "statistics": {"viewCount": "180000", "likeCount": "7200", "commentCount": "320"},
                                "contentDetails": {"duration": "PT38S"},
                            },
                            {
                                "id": "dup_2",
                                "snippet": {"title": "Never Pitch Your Tent In a Dry Creek!! #camping", "channelId": "ch_b", "channelTitle": "WildB", "publishedAt": "2026-12-01T00:00:00Z"},
                                "statistics": {"viewCount": "120000", "likeCount": "4800", "commentCount": "200"},
                                "contentDetails": {"duration": "PT36S"},
                            },
                            {
                                "id": "good_2",
                                "snippet": {"title": "Why Cold Ground Freezes Your Sleeping Bag", "channelId": "ch_c", "channelTitle": "AlpineC", "publishedAt": "2026-12-01T00:00:00Z"},
                                "statistics": {"viewCount": "95000", "likeCount": "3800", "commentCount": "190"},
                                "contentDetails": {"duration": "PT42S"},
                            },
                        ]
                    }
                )
            return _Exec(
                {
                    "items": [
                        {"id": cid, "statistics": {"subscriberCount": "15000"}}
                        for cid in ("ch_spam", "ch_tr", "ch_a", "ch_b", "ch_c")
                    ]
                }
            )

        def videos(self):
            return self

        def channels(self):
            return self

    outliers = scan_youtube_camping_trends(FakeYouTube(), queries=["camping safety"])
    outlier_ids = [o["video_id"] for o in outliers]
    assert "spam_vid" not in outlier_ids
    assert "tr_vid" not in outlier_ids
    assert outlier_ids == ["dup_1", "good_2"]


def test_v6_catalog_dedup_hypothermia_cooldown_and_high_stakes_wild_stays(tmp_path: Path) -> None:
    from campuncharted.config import HYPOTHERMIA_COOLDOWN_SHORTS, SHORTS_ACTIVE_VIRAL_SERIES
    from campuncharted.state_store import detect_topic_themes
    from campuncharted.topic_catalog import SHORT_TOPICS, pick_next_short_topic

    # 1. Duplicate catalog topics removed
    all_ids = {t.topic_id for t in SHORT_TOPICS}
    assert "mistake_mylar_blanket_air_gap" not in all_ids
    assert "nature_lenticular_cloud_ridge_wind" not in all_ids

    # 2. High-stakes WILD_STAYS re-enabled while soft sightseeing WILD_STAYS stay marked high_stakes=False
    assert "WILD_STAYS" in SHORTS_ACTIVE_VIRAL_SERIES
    wild_topics = [t for t in SHORT_TOPICS if t.series == "WILD_STAYS"]
    assert any(t.high_stakes for t in wild_topics)
    assert any(not t.high_stakes for t in wild_topics)

    store = StateStore(tmp_path / "v6_cat_state")
    picked_wild = pick_next_short_topic(store, series_override="WILD_STAYS")
    assert picked_wild.series == "WILD_STAYS"
    assert picked_wild.high_stakes is True

    # 3. Near-duplicate guard applies to unused_evergreen topics too
    store_dup = StateStore(tmp_path / "v6_dup_state")
    store_dup.record_topic(
        topic_id="trend_custom_widowmaker_dead_standing_trees",
        series="CAMP_MISTAKES",
        title="Dead Standing Trees Widowmakers Above Campsites",
        video_id="vid_dup_widow",
        format_type="short",
    )
    picked_cm = pick_next_short_topic(store_dup, series_override="CAMP_MISTAKES")
    assert picked_cm.topic_id != "mistake_widowmaker_trees"

    # 4. Hypothermia theme cooldown blocks cold/hypothermia topics for HYPOTHERMIA_COOLDOWN_SHORTS Shorts
    assert HYPOTHERMIA_COOLDOWN_SHORTS == 4
    assert "hypothermia" in detect_topic_themes("mistake_cotton_kills", "Cotton Kills Hypothermia in Cold Rain")

    store_hypo = StateStore(tmp_path / "v6_hypo_state")
    store_hypo.record_topic(
        topic_id="mistake_cotton_kills_recent",
        series="CAMP_MISTAKES",
        title="Why Cotton Kills in Cold Backcountry Rain Hypothermia",
        video_id="vid_hypo_1",
        format_type="short",
    )
    assert store_hypo.is_theme_in_cooldown("hypothermia", cooldown_shorts=HYPOTHERMIA_COOLDOWN_SHORTS) is True

    picked_during_cooldown = pick_next_short_topic(store_hypo, series_override="CAMP_MISTAKES")
    assert "hypothermia" not in detect_topic_themes(
        picked_during_cooldown.topic_id,
        picked_during_cooldown.subject,
        picked_during_cooldown.angle_hook,
    )

    # After 4 non-hypothermia Shorts, cooldown clears
    for idx in range(HYPOTHERMIA_COOLDOWN_SHORTS):
        store_hypo.record_topic(
            topic_id=f"nature_clear_{idx}",
            series="EXTREME_WEATHER_NATURE",
            title=f"Desert Slot Canyon Flash Flood Safety Rule {idx}",
            video_id=f"vid_clear_{idx}",
            format_type="short",
        )
    assert store_hypo.is_theme_in_cooldown("hypothermia", cooldown_shorts=HYPOTHERMIA_COOLDOWN_SHORTS) is False

    # 5. Series episode numbering increments per series cleanly
    assert store_hypo.next_series_episode_number("CAMP_MISTAKES") == 2
    assert store_hypo.next_series_episode_number("EXTREME_WEATHER_NATURE") == 5
    assert store_hypo.next_series_episode_number("WILD_STAYS") == 1


def test_v7_documentary_catalog_26_topics_10_13min_story_prompt_and_compilation_themes(tmp_path: Path) -> None:
    from campuncharted.cli import build_parser
    from campuncharted.content_engine import (
        DOC_MIN_CHAPTERS_V7,
        DOC_MIN_WORDS_V7,
        DOC_TARGET_MAX_WORDS,
        DOC_TARGET_MIN_WORDS,
        build_compilation_description,
        validate_and_polish_documentary_script,
    )
    from campuncharted.topic_catalog import (
        COMPILATION_THEMES,
        DOCUMENTARY_TOPICS,
        pick_next_compilation_theme,
    )

    # 1. Documentary catalog has 24+ unique destinations with valid metadata
    assert len(DOCUMENTARY_TOPICS) >= 24
    slugs = [d.slug for d in DOCUMENTARY_TOPICS]
    assert len(slugs) == len(set(slugs))
    assert all(len(d.visual_queries) >= 4 and d.hook_angle for d in DOCUMENTARY_TOPICS)

    # 2. V7 10-13 min Story/Mystery validation enforces >=6 chapters & >=1150 words when V7 thresholds passed
    assert DOC_MIN_CHAPTERS_V7 == 6
    assert DOC_MIN_WORDS_V7 == 1150
    assert DOC_TARGET_MIN_WORDS == 1450 and DOC_TARGET_MAX_WORDS == 1950

    topic = DOCUMENTARY_TOPICS[12]  # Yosemite
    short_doc = DocumentaryScript(
        title="Why Yosemite Granite Traps Storms 4K",
        thumbnail_hook="GRANITE STORM TRAP",
        description_intro="Granite cliffs create violent afternoon lightning storms.",
        pinned_comment="Have you hiked Yosemite backcountry?",
        tags=["yosemite", "wilderness", "camping"],
        chapters=[
            DocumentaryChapter(chapter_title=f"Part {i}", narration="granite " * 110, visual_queries=["yosemite cliff"])
            for i in range(5)
        ],
    )
    with pytest.raises(ValueError, match="too few valid chapters"):
        validate_and_polish_documentary_script(
            short_doc,
            topic,
            min_chapters=DOC_MIN_CHAPTERS_V7,
            min_words=DOC_MIN_WORDS_V7,
        )

    long_story_doc = short_doc.model_copy(
        update={
            "chapters": [
                DocumentaryChapter(
                    chapter_title=f"Chapter {i}: Storm Tension",
                    narration="granite " * 205,
                    visual_queries=["yosemite valley granite", "sierra storm clouds"],
                )
                for i in range(1, 9)
            ]
        }
    )
    polished = validate_and_polish_documentary_script(
        long_story_doc,
        topic,
        min_chapters=DOC_MIN_CHAPTERS_V7,
        min_words=DOC_MIN_WORDS_V7,
    )
    assert len(polished.chapters) == 8
    assert sum(len(c.narration.split()) for c in polished.chapters) == 8 * 205
    assert "4K" not in polished.title

    # 3. Compilation themes rotate without duplicates and format descriptions cleanly
    assert len(COMPILATION_THEMES) >= 6
    store = StateStore(tmp_path / "v7_comp_state")
    t1 = pick_next_compilation_theme(store)
    store.record_compilation(t1.slug, t1.title, "vid_comp_1", 2520.0)
    assert store.is_compilation_done(t1.slug) is True
    t2 = pick_next_compilation_theme(store)
    assert t2.slug != t1.slug

    desc = build_compilation_description(
        t1,
        [(0.0, t1.chapter_titles[0]), (420.0, t1.chapter_titles[1]), (2100.0, t1.chapter_titles[-1])],
        42,
        ["Pexels: Jane Doe (Free License)"],
    )
    assert "00:00 " in desc and "07:00 " in desc and "35:00 " in desc
    assert "Full HD (1080p)" in desc
    assert "4K" not in desc

    # 4. CLI parser supports produce-compilation
    parser = build_parser()
    parsed = parser.parse_args(["produce-compilation", "--duration-minutes", "45", "--dry-run"])
    assert parsed.command == "produce-compilation"
    assert parsed.duration_minutes == 45
    assert parsed.dry_run is True


def test_v8_separate_avp_analytics_underperforming_thumbnails_earlier_slots_and_persistent_gemini_cooldown(
    tmp_path: Path,
) -> None:
    import json
    from campuncharted.analytics_engine import run_analytics_optimization
    from campuncharted.cli import build_parser, select_underperforming_thumbnail_targets
    from campuncharted.config import SHORTS_UTC_SLOTS
    from campuncharted.content_engine import (
        MetadataTranslation,
        _generate_structured_with_fallback,
        configure_model_cooldown_store,
        reset_model_cooldowns,
    )

    # 1. Earlier Shorts slots + workflow cron verification
    assert SHORTS_UTC_SLOTS == ((11, 30), (17, 15), (21, 30))
    repo_root = Path(__file__).resolve().parents[1]
    assert "19 9,15 * * *" in (repo_root / ".github" / "workflows" / "shorts-factory.yml").read_text(encoding="utf-8")
    assert "37 13 * * 1" in (repo_root / ".github" / "workflows" / "thumbnail-studio.yml").read_text(encoding="utf-8")
    assert "19 6 1 * *" in (repo_root / ".github" / "workflows" / "compilation-factory.yml").read_text(encoding="utf-8")

    # 2. Separate Shorts vs Documentary AVP + Shorts-only weight rebalancing + underperforming cover flagging
    store = StateStore(tmp_path / "v8_state")
    store.record_topic(topic_id="s1", series="CAMP_MISTAKES", title="Short Mistake High", video_id="sh_hi", format_type="short")
    store.record_topic(topic_id="s2", series="CAMP_MISTAKES", title="Short Mistake Low", video_id="sh_lo", format_type="short")
    store.record_topic(topic_id="s3", series="WILD_STAYS", title="Short Wild Fresh", video_id="sh_new", format_type="short")
    store.record_documentary("Banff National Park", "doc_1", "Why Banff Lakes Glow", 680.0)
    store.record_topic(topic_id="doc_banff", series="DOCUMENTARY", title="Why Banff Lakes Glow", video_id="doc_1", format_type="documentary")

    old_iso = "2026-11-20T12:00:00Z"
    fresh_iso = "2099-01-01T00:00:00Z"  # <48h old -> must NOT be flagged for thumbnail refresh

    class FakeReports:
        def query(self, **kwargs):
            if "dimensions" in kwargs:
                return SimpleNamespace(
                    execute=lambda: {
                        "columnHeaders": [
                            {"name": "video"},
                            {"name": "views"},
                            {"name": "estimatedMinutesWatched"},
                            {"name": "averageViewDuration"},
                            {"name": "averageViewPercentage"},
                            {"name": "subscribersGained"},
                            {"name": "subscribersLost"},
                            {"name": "likes"},
                            {"name": "comments"},
                        ],
                        "rows": [
                            ["sh_hi", 1500, 420.0, 22.0, 88.0, 8, 0, 70, 5],
                            ["sh_lo", 140, 35.0, 15.0, 52.0, 0, 0, 4, 0],
                            ["sh_new", 60, 12.0, 14.0, 50.0, 0, 0, 2, 0],
                            ["doc_1", 90, 360.0, 240.0, 36.0, 3, 0, 9, 2],
                        ],
                    }
                )
            return SimpleNamespace(
                execute=lambda: {
                    "columnHeaders": [
                        {"name": "views"},
                        {"name": "estimatedMinutesWatched"},
                        {"name": "averageViewDuration"},
                        {"name": "averageViewPercentage"},
                        {"name": "subscribersGained"},
                        {"name": "subscribersLost"},
                        {"name": "likes"},
                        {"name": "comments"},
                    ],
                    "rows": [[1790, 827.0, 28.0, 56.5, 11, 0, 85, 7]],
                }
            )

    class FakeVideosApi:
        def list(self, **kwargs):
            return SimpleNamespace(
                execute=lambda: {
                    "items": [
                        {"id": "sh_hi", "snippet": {"title": "Short Mistake High", "publishedAt": old_iso}, "contentDetails": {"duration": "PT25S"}},
                        {"id": "sh_lo", "snippet": {"title": "Short Mistake Low", "publishedAt": old_iso}, "contentDetails": {"duration": "PT26S"}},
                        {"id": "sh_new", "snippet": {"title": "Short Wild Fresh", "publishedAt": fresh_iso}, "contentDetails": {"duration": "PT24S"}},
                        {"id": "doc_1", "snippet": {"title": "Why Banff Lakes Glow", "publishedAt": old_iso}, "contentDetails": {"duration": "PT11M20S"}},
                    ]
                }
            )

    fake_yt = SimpleNamespace(videos=lambda: FakeVideosApi())
    fake_ana = SimpleNamespace(reports=lambda: FakeReports())
    insights = run_analytics_optimization(fake_yt, fake_ana, store, {"subscribers": 45, "views": 50000, "video_count": 250})

    assert insights["format_metrics"]["shorts"]["count"] == 3
    assert insights["format_metrics"]["shorts"]["avg_avp"] == round((88.0 + 52.0 + 50.0) / 3.0, 1)
    assert insights["format_metrics"]["documentary"]["count"] == 1
    assert insights["format_metrics"]["documentary"]["avg_avp"] == 36.0
    assert insights["format_metrics"]["documentary"]["watch_hours"] == 6.0
    assert "DOCUMENTARY" not in insights["series_metrics"]
    assert insights["rolling_30d"]["shorts_avg_avp"] == insights["format_metrics"]["shorts"]["avg_avp"]
    assert insights["rolling_30d"]["documentary_avg_avp"] == 36.0

    # Underperforming videos: doc_1 (prioritized first) + sh_lo flagged; fresh sh_new skipped!
    under_ids = [u["video_id"] for u in insights["underperforming_videos"]]
    assert under_ids == ["doc_1", "sh_lo"]
    assert "sh_new" not in under_ids

    # 3. Weekly thumbnail refresh selector respects 14-day cooldown
    picked1 = select_underperforming_thumbnail_targets(store, limit=2, cooldown_days=14)
    assert [p["video_id"] for p in picked1] == ["doc_1", "sh_lo"]
    store.record_thumbnail_refresh("doc_1", title="Why Banff Lakes Glow", hook="NEON GLACIER", source_kind="stock_photo", views_before=90)
    assert store.was_thumbnail_refreshed_recently("doc_1", cooldown_days=14) is True
    picked2 = select_underperforming_thumbnail_targets(store, limit=2, cooldown_days=14)
    assert [p["video_id"] for p in picked2] == ["sh_lo"]

    parser = build_parser()
    parsed = parser.parse_args(["refresh-thumbnail", "--underperforming", "--recent", "2", "--cooldown-days", "14"])
    assert parsed.underperforming is True and parsed.cooldown_days == 14

    # 4. Persistent Gemini model cooldown survives a simulated fresh process restart
    reset_model_cooldowns()
    configure_model_cooldown_store(store)
    calls_made: list[str] = []

    class FakePersistentFlakyModels:
        def list(self):
            return [
                SimpleNamespace(name="models/gemini-3.5-flash", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/gemini-3.8-flash", supported_actions=["generateContent"]),
            ]

        def generate_content(self, *, model: str, contents: str, config: dict):
            calls_made.append(model)
            if model == "gemini-3.5-flash":
                raise RuntimeError("503 UNAVAILABLE")
            return SimpleNamespace(text=json.dumps({"localized_title": "T", "localized_description": "D"}))

    client1 = SimpleNamespace(models=FakePersistentFlakyModels())
    used1, _ = _generate_structured_with_fallback(client1, prompt="p", schema=MetadataTranslation, temperature=0.1)
    assert used1 == "gemini-3.8-flash"
    assert calls_made == ["gemini-3.5-flash", "gemini-3.8-flash"]
    assert "gemini-3.5-flash" in store.get_gemini_model_cooldowns()

    # Clear ONLY in-process memory (simulating a brand-new GitHub Actions run reading state/gemini_cooldowns.json)
    reset_model_cooldowns(keep_store=True)
    calls_made.clear()
    client2 = SimpleNamespace(models=FakePersistentFlakyModels())
    used2, _ = _generate_structured_with_fallback(client2, prompt="p", schema=MetadataTranslation, temperature=0.1)
    assert used2 == "gemini-3.8-flash"
    assert calls_made == ["gemini-3.8-flash"]  # Skipped cooled-down 3.5-flash immediately!
    reset_model_cooldowns()


def test_v9a_cinema_grading_vignette_fonts_kinetic_subs_semantic_author_and_thumb_cooldown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import re
    from typing import Any
    import campuncharted.media_engine as media_mod
    from PIL import Image
    from campuncharted.config import ApiCredentials
    from campuncharted.media_engine import (
        MediaAsset,
        clip_semantic_relevance_score,
        fetch_beat_synced_clips,
        fetch_chapter_synced_clips,
    )
    from campuncharted.subtitle_engine import (
        detect_ass_font_family,
        detect_bold_font_path,
        detect_custom_fonts_dir,
        generate_documentary_chapters_ass,
        generate_shorts_karaoke_ass,
    )
    from campuncharted.thumbnail_engine import (
        configure_image_cooldown_store,
        generate_ai_thumbnail_background,
        reset_image_cooldowns,
    )
    from campuncharted.video_engine import (
        MOOD_COLOR_GRADES,
        VisualCut,
        build_camera_motion_filter,
        build_clip_grade_filter,
        create_gradient_scrim,
        plan_chapter_synced_cuts,
    )

    # 1. All 5 mood grading palettes + luminance-adaptive exposure/gamma + light unsharp
    expected_moods = {"ALPINE_WIND", "FOREST_RAIN", "CAMPFIRE_NIGHT", "CANYON_BREEZE", "EPIC_DISCOVERY"}
    assert set(MOOD_COLOR_GRADES.keys()) == expected_moods
    rendered_filters = {m: build_clip_grade_filter(m, mean_luminance=112.0) for m in expected_moods}
    assert len(set(rendered_filters.values())) == 5
    for flt in rendered_filters.values():
        assert "colorbalance=" in flt and "unsharp=" in flt and "setsar=1" in flt

    dark_flt = build_clip_grade_filter("CAMPFIRE_NIGHT", mean_luminance=42.0)
    bright_flt = build_clip_grade_filter("ALPINE_WIND", mean_luminance=208.0)
    dark_gamma = float(re.search(r"gamma=([0-9.]+)", dark_flt).group(1))
    bright_gamma = float(re.search(r"gamma=([0-9.]+)", bright_flt).group(1))
    assert dark_gamma > 1.15, f"Dark clip should lift gamma, got {dark_flt}"
    assert bright_gamma < 0.90, f"Overbright snow clip should lower gamma, got {bright_flt}"

    # 2. Radial cinematic corner vignette inside create_gradient_scrim (zero extra FFmpeg cost)
    scrim_path = create_gradient_scrim(tmp_path / "v9a_scrim.png", width=320, height=180)
    with Image.open(scrim_path) as im:
        rgba = im.convert("RGBA")
        center_a = rgba.getpixel((160, 90))[3]
        top_mid_a = rgba.getpixel((160, 0))[3]
        top_corner_a = rgba.getpixel((0, 0))[3]
        mid_edge_a = rgba.getpixel((0, 90))[3]
    assert center_a == 0
    assert top_corner_a > top_mid_a  # Corner darkened softly beyond pure vertical top scrim
    assert mid_edge_a > center_a     # Radial edge falloff present at sides

    # 3. Sinusoidal camera motion physics + controlled slow zoom-in (1.00 -> 1.07)
    dummy_mp4 = tmp_path / "dummy.mp4"
    dummy_mp4.write_bytes(b"mp4")
    dummy_asset = MediaAsset(
        asset_key="m1", provider="Pexels", asset_id="1", download_url="", page_url="",
        title="pine", author="A", license_name="CC0", width=1920, height=1080, duration=15.0, local_path=dummy_mp4,
    )
    pan_vf = build_camera_motion_filter(
        VisualCut(index=0, asset=dummy_asset, source_start=0.0, duration=5.0, motion_mode=0),
        width=1920, height=1080, fps=30,
    )
    zoom_vf = build_camera_motion_filter(
        VisualCut(index=2, asset=dummy_asset, source_start=0.0, duration=6.0, motion_mode=2),
        width=1920, height=1080, fps=30,
    )
    assert "0.5-0.5*cos(PI*min(1" in pan_vf
    assert "zoompan=" in zoom_vf and "1+0.07*(0.5-0.5*cos(PI*min(1" in zoom_vf

    # 4. Documentary Chapter 1 45s cold-open acceleration (~3.8s cuts) + 6.5-8.5s body + 0.6s fadeblack chapter boundaries
    c1a = MediaAsset("c1a", "Pexels", "1a", "", "", "a", "A1", "CC0", 1920, 1080, 20.0, dummy_mp4)
    c1b = MediaAsset("c1b", "Pexels", "1b", "", "", "b", "A2", "CC0", 1920, 1080, 20.0, dummy_mp4)
    c2a = MediaAsset("c2a", "Pexels", "2a", "", "", "c", "A3", "CC0", 1920, 1080, 20.0, dummy_mp4)
    c3a = MediaAsset("c3a", "Pexels", "3a", "", "", "d", "A4", "CC0", 1920, 1080, 20.0, dummy_mp4)
    planned = plan_chapter_synced_cuts(
        [[c1a, c1b], [c2a], [c3a]],
        [(0.0, 75.0), (75.0, 45.0), (120.0, 45.0)],
        total_duration=165.0,
    )
    ch0_cuts = [c for c in planned if c.chapter_index == 0]
    ch1_cuts = [c for c in planned if c.chapter_index == 1]
    # First ~45s of Ch 1 should have ~12 fast cuts (~3.75s visible), followed by ~7.5s cuts!
    ch0_vis = [c.duration - c.transition_duration for c in ch0_cuts]
    ch1_vis = [c.duration - c.transition_duration for c in ch1_cuts]
    assert sum(1 for v in ch0_vis[:10] if 3.0 <= v <= 4.4) >= 9
    assert all(6.2 <= v <= 8.8 for v in ch1_vis)
    # Chapter boundaries MUST use 0.6s fadeblack; intra-chapter cuts MUST use 0.5s fade!
    boundary_cuts = [c for idx, c in enumerate(planned[:-1]) if planned[idx + 1].chapter_index != c.chapter_index]
    intra_cuts = [c for idx, c in enumerate(planned[:-1]) if planned[idx + 1].chapter_index == c.chapter_index]
    assert len(boundary_cuts) == 2
    assert all(c.transition_after == "fadeblack" and abs(c.transition_duration - 0.6) < 1e-6 for c in boundary_cuts)
    assert len(intra_cuts) >= 10
    assert all(c.transition_after == "fade" and abs(c.transition_duration - 0.5) < 1e-6 for c in intra_cuts)
    net_dur = sum(c.duration for c in planned) - sum(c.transition_duration for c in planned[:-1])
    assert abs(net_dur - 165.0) < 0.05

    # 5. Bundled SIL OFL brand font prioritized for both Pillow and libass, with graceful fallback if absent
    fonts_dir = detect_custom_fonts_dir()
    assert fonts_dir is not None and (fonts_dir / "Montserrat-ExtraBold.ttf").is_file()
    assert detect_bold_font_path() == fonts_dir / "Montserrat-ExtraBold.ttf"
    assert detect_ass_font_family() == "Montserrat ExtraBold"
    empty_fonts = tmp_path / "empty_fonts"
    empty_fonts.mkdir()
    fallback_font = detect_bold_font_path(fonts_dir=empty_fonts)
    assert fallback_font is not None and fallback_font.is_file()

    # 6. Shorts 2026 safe-zone MarginV=625 + kinetic pop-in + Documentary sliding dark-glass editorial chapter cards
    words = build_word_timings("Never camp inside dry canyons.", [], timeline_offset=0.0, clip_duration=3.0)
    beats = [BeatAudio(index=0, text="Never camp inside dry canyons.", audio_path=tmp_path / "a.wav", start=0.0, duration=3.0, words=words)]
    short_ass = generate_shorts_karaoke_ass(beats, tmp_path / "v9a_short.ass", pill_label="RULE #09", hook_banner="DRY CANYON")
    short_text = short_ass.read_text(encoding="utf-8")
    assert ",64,64,625,1" in short_text
    assert r"\t(0,65,\fscx110\fscy110)\t(65,130,\fscx100\fscy100)" in short_text
    assert "Montserrat ExtraBold" in short_text

    doc_ass = generate_documentary_chapters_ass([(0.0, 20.0, 1, "Into The Storm")], tmp_path / "v9a_doc.ass")
    doc_text = doc_ass.read_text(encoding="utf-8")
    assert "Style: ChapterCardBg," in doc_text
    assert "Style: ChapterAccentBar," in doc_text
    assert r"\move(" in doc_text
    assert r"\1c&H003BD4FF&" in doc_text

    # 7. Semantic relevance score + max 1 clip per author in Shorts and per Documentary chapter
    assert clip_semantic_relevance_score("campfire-river-stones-flames-123", "campfire river stones") > clip_semantic_relevance_score(
        "generic-green-hills-clouds-456", "campfire river stones"
    )

    def _fake_pexels_semantic(query: str, *, orientation: str, api_key: str, store: StateStore, per_page: int = 10, session=None):
        w, h = (1080, 1920) if orientation == "portrait" else (1920, 1080)
        return [
            # Generic clip with ideal 14s duration from AuthorAlpha
            MediaAsset(f"pex_gen_{query[:4]}_1", "Pexels", f"g1_{query[:4]}", "https://v/1.mp4", "https://p/generic-clouds", "generic-clouds", "AuthorAlpha", "Pexels", w, h, 14.0),
            # Semantically relevant clip #1 from AuthorAlpha
            MediaAsset(f"pex_rel_{query[:4]}_1", "Pexels", f"r1_{query[:4]}", "https://v/2.mp4", f"https://p/{query.replace(' ', '-')}", f"{query.replace(' ', '-')}-1", "AuthorAlpha", "Pexels", w, h, 18.0, tags=query),
            # Semantically relevant clip #2 ALSO from AuthorAlpha (must be skipped in favor of distinct author!)
            MediaAsset(f"pex_rel_{query[:4]}_2", "Pexels", f"r2_{query[:4]}", "https://v/3.mp4", f"https://p/{query.replace(' ', '-')}-2", f"{query.replace(' ', '-')}-2", "AuthorAlpha", "Pexels", w, h, 17.0, tags=query),
            # Semantically relevant clip from AuthorBeta
            MediaAsset(f"pex_rel_{query[:4]}_3", "Pexels", f"r3_{query[:4]}", "https://v/4.mp4", f"https://p/{query.replace(' ', '-')}-3", f"{query.replace(' ', '-')}-3", "AuthorBeta", "Pexels", w, h, 16.0, tags=query),
            # Semantically relevant clip from AuthorGamma
            MediaAsset(f"pex_rel_{query[:4]}_4", "Pexels", f"r4_{query[:4]}", "https://v/5.mp4", f"https://p/{query.replace(' ', '-')}-4", f"{query.replace(' ', '-')}-4", "AuthorGamma", "Pexels", w, h, 15.0, tags=query),
        ]

    def _fake_dl(asset: MediaAsset, dest_path: Path, *, session=None) -> bool:
        dest_path.write_bytes(b"mp4")
        asset.local_path = dest_path
        return True

    monkeypatch.setattr(media_mod, "search_pexels", _fake_pexels_semantic)
    monkeypatch.setattr(media_mod, "search_pixabay", lambda *a, **kw: [])
    monkeypatch.setattr(media_mod, "search_wikimedia_commons", lambda *a, **kw: [])
    monkeypatch.setattr(media_mod, "download_asset", _fake_dl)

    m_store = StateStore(tmp_path / "v9a_media_state")
    short_buckets = fetch_beat_synced_clips(
        ["campfire river stones", "wet camping tent"],
        orientation="portrait",
        work_dir=tmp_path / "v9a_short_media",
        creds=ApiCredentials(pexels_api_key="k"),
        store=m_store,
        clips_per_beat=1,
        hook_clips=2,
        brightness_probe=lambda *a: (110.0, 40.0),
    )
    short_flat = [c for b in short_buckets for c in b]
    # First hook clip MUST be semantically matched clip (not generic-clouds), and ALL 3 clips MUST have distinct authors!
    assert "rel" in short_flat[0].asset_key
    short_authors = [c.author for c in short_flat]
    assert len(short_authors) == 3 and len(set(short_authors)) == 3

    doc_buckets = fetch_chapter_synced_clips(
        [["glacier lake mountain", "pine forest mist"]],
        orientation="landscape",
        clips_per_chapter=3,
        work_dir=tmp_path / "v9a_doc_media",
        creds=ApiCredentials(pexels_api_key="k"),
        store=m_store,
        brightness_probe=lambda *a: (110.0, 40.0),
    )
    ch0_authors = [c.author for c in doc_buckets[0]]
    assert len(ch0_authors) == 3 and len(set(ch0_authors)) == 3

    # 8. Thumbnail Gemini image 429 persistent cooldown via StateStore survives fresh process restart
    import io
    reset_image_cooldowns()
    t_store = StateStore(tmp_path / "v9a_thumb_state")
    configure_image_cooldown_store(t_store)
    img_calls: list[str] = []

    from PIL import ImageDraw
    buf = io.BytesIO()
    im = Image.new("RGB", (1280, 720), (22, 48, 86))
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 1280, 320], fill=(240, 175, 72))
    dr.polygon([(520, 720), (880, 140), (1240, 720)], fill=(235, 244, 252))
    dr.rectangle([0, 480, 1280, 720], fill=(18, 176, 188))
    im.save(buf, "PNG")
    valid_png_bytes = buf.getvalue()

    class FakeFlakyImageModels:
        def list(self):
            return [
                SimpleNamespace(name="models/gemini-3.1-flash-image-preview", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/gemini-2.5-flash-image", supported_actions=["generateContent"]),
            ]

        def generate_content(self, *, model: str, contents: str, config: Any):
            img_calls.append(model)
            if model == "gemini-3.1-flash-image-preview":
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            return SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(
                            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=valid_png_bytes))]
                        )
                    )
                ]
            )

    ai_out1 = generate_ai_thumbnail_background(
        tmp_path / "ai1.png",
        title="Banff Turquoise Lakes",
        format_type="documentary",
        api_key="dummy",
        client=SimpleNamespace(models=FakeFlakyImageModels()),
        store=t_store,
    )
    assert ai_out1 is not None and ai_out1.is_file()
    assert img_calls == ["gemini-3.1-flash-image-preview", "gemini-2.5-flash-image"]
    assert "gemini-3.1-flash-image-preview" in t_store.get_gemini_model_cooldowns()

    # Simulate brand-new workflow process: in-process cache cleared, StateStore cooldown skips 429 model immediately!
    reset_image_cooldowns(keep_store=True)
    img_calls.clear()
    ai_out2 = generate_ai_thumbnail_background(
        tmp_path / "ai2.png",
        title="Banff Turquoise Lakes",
        format_type="documentary",
        api_key="dummy",
        client=SimpleNamespace(models=FakeFlakyImageModels()),
        store=t_store,
    )
    assert ai_out2 is not None and ai_out2.is_file()
    assert img_calls == ["gemini-2.5-flash-image"]
    reset_image_cooldowns()


def test_v9b_wiki_coords_map_tiles_archival_search_callouts_and_editorial_injection(
    tmp_path: Path,
) -> None:
    import io
    import numpy as np
    from PIL import Image
    from campuncharted.cli import _find_location_beat_index, _select_archival_chapter_indices
    from campuncharted.content_engine import (
        DocumentaryChapter,
        ShortScript,
        ShortVisualCallout,
        StatCallout,
        _sanitize_short_visual_callout,
        _sanitize_stat_callout,
    )
    from campuncharted.fact_researcher import extract_coordinates_from_sources, fetch_wikipedia_extract
    from campuncharted.graphics_engine import (
        _derive_photo_category,
        _format_archival_attribution,
        _is_allowed_archival_license,
        compute_callout_safe_position,
        fetch_map_tile_canvas,
        format_gps_coords,
        generate_procedural_topo_map_canvas,
        lat_lon_to_tile_xy,
        render_callout_overlay_png,
        search_wikimedia_photos,
    )
    from campuncharted.media_engine import MediaAsset
    from campuncharted.video_engine import (
        inject_editorial_cuts_into_documentary,
        inject_map_anchor_into_short_cuts,
        plan_beat_synced_cuts,
        plan_chapter_synced_cuts,
    )

    # 1. Wikipedia single-request extracts|coordinates extraction
    wiki_calls: list[dict[str, Any]] = []

    class FakeResp:
        def __init__(self, status_code: int = 200, payload: dict | None = None, content: bytes = b"") -> None:
            self.status_code = status_code
            self._payload = payload or {}
            self.content = content

        def json(self):
            return self._payload

    class FakeWikiSession:
        def get(self, url: str, params=None, headers=None, timeout=None):
            wiki_calls.append(dict(params or {}))
            return FakeResp(
                payload={
                    "query": {
                        "pages": [
                            {
                                "title": "Banff National Park",
                                "extract": "Banff National Park is Canada's oldest national park, established in 1885 in the Rocky Mountains. "
                                * 6,
                                "coordinates": [{"lat": 51.4968, "lon": -115.9281, "primary": True}],
                            }
                        ]
                    }
                }
            )

    wiki_src = fetch_wikipedia_extract("Banff_National_Park", session=FakeWikiSession())
    assert wiki_src is not None
    assert len(wiki_calls) == 1, "Coordinates MUST come from the single existing Wikipedia API call"
    assert wiki_calls[0].get("prop") == "extracts|coordinates"
    assert wiki_src["lat"] == pytest.approx(51.4968, abs=1e-4)
    assert wiki_src["lon"] == pytest.approx(-115.9281, abs=1e-4)
    assert extract_coordinates_from_sources([{"title": "No coords"}, wiki_src]) == (
        pytest.approx(51.4968, abs=1e-4),
        pytest.approx(-115.9281, abs=1e-4),
    )
    assert extract_coordinates_from_sources([{"lat": "bad", "lon": 999}]) is None

    # 2. GPS tile math, mocked tile stitcher, graceful network fallback & procedural topo canvas
    tx, ty = lat_lon_to_tile_xy(51.4968, -115.9281, 8)
    assert 40.0 < tx < 50.0 and 80.0 < ty < 95.0
    gps_str = format_gps_coords(51.4968, -115.9281)
    assert "51.4968° N" in gps_str and "115.9281° W" in gps_str

    tile_buf = io.BytesIO()
    Image.new("RGB", (256, 256), (48, 86, 62)).save(tile_buf, "PNG")
    tile_png = tile_buf.getvalue()

    class FakeTileSession:
        def get(self, url: str, headers=None, timeout=None):
            return FakeResp(status_code=200, content=tile_png)

    stitched_res = fetch_map_tile_canvas(51.4968, -115.9281, width=640, height=360, zoom=8, session=FakeTileSession())
    assert stitched_res is not None
    stitched_im, provider_name = stitched_res
    assert stitched_im.size == (640, 360) and provider_name == "ESRI World Imagery"

    class FailingTileSession:
        def get(self, url: str, *args, **kwargs):
            raise requests.ConnectionError("offline tile server")

    assert fetch_map_tile_canvas(51.4968, -115.9281, width=640, height=360, session=FailingTileSession()) is None
    topo_im = generate_procedural_topo_map_canvas(51.4968, -115.9281, 640, 360)
    assert topo_im.size == (640, 360)
    topo_arr = np.asarray(topo_im, dtype=np.float32)
    assert float(topo_arr.std()) > 6.0, "Procedural topo map must have visible contour texture"

    # 3. Wikimedia Commons archival photo search: category derivation, geosearch, licenses, >=1600px, people/map rejection
    assert _derive_photo_category("Category:Videos of Banff National Park") == "Category:Banff National Park"
    assert _is_allowed_archival_license("PD-USGov-NPS") is True
    assert _is_allowed_archival_license("CC0") is True
    assert _is_allowed_archival_license("CC BY 4.0") is True
    assert _is_allowed_archival_license("CC BY-SA 4.0") is False
    assert _is_allowed_archival_license("All rights reserved") is False
    assert _format_archival_attribution("National Park Service", "PD-USGov-NPS") == "NPS · Public Domain"

    wm_params_seen: list[dict[str, Any]] = []

    class FakeWikimediaSession:
        def get(self, url: str, params=None, headers=None, timeout=None):
            p = dict(params or {})
            wm_params_seen.append(p)
            if p.get("generator") == "categorymembers":
                return FakeResp(
                    payload={
                        "query": {
                            "pages": {
                                "1": {
                                    "title": "File:Banff_Glacier_Lake_NPS.jpg",
                                    "imageinfo": [
                                        {
                                            "mime": "image/jpeg",
                                            "width": 2400,
                                            "height": 1350,
                                            "size": 1_200_000,
                                            "url": "https://upload.test/nps_banff.jpg",
                                            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Banff_Glacier_Lake_NPS.jpg",
                                            "extmetadata": {
                                                "LicenseShortName": {"value": "PD-USGov-NPS"},
                                                "Artist": {"value": "National Park Service"},
                                                "ImageDescription": {"value": "Turquoise glacier lake and alpine peaks at sunrise"},
                                            },
                                        }
                                    ],
                                },
                                "2": {
                                    "title": "File:Banff_CC_BY_SA_Rejected.jpg",
                                    "imageinfo": [
                                        {
                                            "mime": "image/jpeg",
                                            "width": 2400,
                                            "height": 1600,
                                            "size": 900_000,
                                            "url": "https://upload.test/sa.jpg",
                                            "extmetadata": {
                                                "LicenseShortName": {"value": "CC BY-SA 4.0"},
                                                "Artist": {"value": "Someone"},
                                            },
                                        }
                                    ],
                                },
                                "3": {
                                    "title": "File:Banff_Small_Rejected.jpg",
                                    "imageinfo": [
                                        {
                                            "mime": "image/jpeg",
                                            "width": 1200,
                                            "height": 800,
                                            "size": 400_000,
                                            "url": "https://upload.test/small.jpg",
                                            "extmetadata": {"LicenseShortName": {"value": "CC0"}},
                                        }
                                    ],
                                },
                                "4": {
                                    "title": "File:Banff_Tourist_Selfie_Rejected.jpg",
                                    "imageinfo": [
                                        {
                                            "mime": "image/jpeg",
                                            "width": 2400,
                                            "height": 1600,
                                            "size": 900_000,
                                            "url": "https://upload.test/selfie.jpg",
                                            "extmetadata": {
                                                "LicenseShortName": {"value": "CC0"},
                                                "ImageDescription": {"value": "Smiling tourist selfie portrait at visitor center"},
                                            },
                                        }
                                    ],
                                },
                            }
                        }
                    }
                )
            if p.get("generator") == "geosearch":
                return FakeResp(
                    payload={
                        "query": {
                            "pages": {
                                "5": {
                                    "title": "File:Moraine_Valley_CCBY.jpg",
                                    "imageinfo": [
                                        {
                                            "mime": "image/jpeg",
                                            "width": 2200,
                                            "height": 1400,
                                            "size": 1_100_000,
                                            "url": "https://upload.test/moraine.jpg",
                                            "descriptionurl": "https://commons.wikimedia.org/wiki/File:Moraine_Valley_CCBY.jpg",
                                            "extmetadata": {
                                                "LicenseShortName": {"value": "CC BY 4.0"},
                                                "Artist": {"value": "Jane Wilderness"},
                                                "ImageDescription": {"value": "Misty spruce forest valley below snowy peaks"},
                                            },
                                        }
                                    ],
                                }
                            }
                        }
                    }
                )
            return FakeResp(payload={"query": {"pages": {}}})

    archival_hits = search_wikimedia_photos(
        "Banff National Park",
        commons_category="Category:Videos of Banff National Park",
        lat=51.4968,
        lon=-115.9281,
        limit=8,
        session=FakeWikimediaSession(),
    )
    assert len(archival_hits) == 2
    assert archival_hits[0].attribution_label == "NPS · Public Domain"
    assert archival_hits[1].attribution_label == "Jane Wilderness · CC BY 4.0"
    assert any(p.get("gcmtitle") == "Category:Banff National Park" for p in wm_params_seen)
    assert any("ggscoord" in p for p in wm_params_seen)
    assert search_wikimedia_photos("Banff", session=FailingTileSession()) == []

    # 4. Content Engine optional callout schemas & sanitizers
    ch_with_stat = DocumentaryChapter(
        chapter_title="Glacial Fury",
        narration="The summit endures extreme winds.",
        visual_queries=["alpine ridge snowstorm"],
        stat_callout=StatCallout(value="231 MPH", label="RECORD SUMMIT WIND GUST"),
    )
    assert ch_with_stat.stat_callout is not None and ch_with_stat.stat_callout.value == "231 MPH"
    ch_without_stat = DocumentaryChapter(chapter_title="Quiet Valley", narration="Calm pine valley.", visual_queries=["pine valley"])
    assert ch_without_stat.stat_callout is None
    assert _sanitize_stat_callout(StatCallout(value="", label="empty")) is None
    clean_vc = _sanitize_short_visual_callout(
        ShortVisualCallout(mode="vs", wrong="wet river rocks", right="dry granite ring", target_beat=99),
        num_beats=6,
    )
    assert clean_vc is not None and clean_vc.mode == "vs" and clean_vc.target_beat == 4
    assert _sanitize_short_visual_callout(ShortVisualCallout(mode="vs", wrong="", right=""), num_beats=6) is None

    # 5. Callout PNG cards & guaranteed non-overlapping safe-zone positions
    stat_png = render_callout_overlay_png(
        tmp_path / "doc_stat.png",
        mode="stat",
        value="231 MPH",
        label="RECORD SUMMIT WIND GUST",
        width=1920,
        height=1080,
        is_short=False,
    )
    vs_png = render_callout_overlay_png(
        tmp_path / "short_vs.png",
        mode="vs",
        wrong="WET RIVER ROCKS",
        right="DRY GRANITE RING",
        width=1080,
        height=1920,
        is_short=True,
    )
    with Image.open(stat_png) as s_im:
        sw, sh = s_im.size
    doc_x, doc_y = compute_callout_safe_position(sw, sh, frame_w=1920, frame_h=1080, is_short=False, corner="top_right")
    # Upper-right corner: right half of 1920x1080, strictly above bottom chapter-card zone (y < 300)
    assert doc_x > 960 and doc_y < 120 and (doc_y + sh) < 340

    with Image.open(vs_png) as v_im:
        vw, vh = v_im.size
    sh_x, sh_y = compute_callout_safe_position(vw, vh, frame_w=1080, frame_h=1920, is_short=True)
    # Shorts safe band: strictly below progress bar (y=144) & TopPill (y=245), strictly above MarginV=625 karaoke captions (y≈1175)
    assert sh_y >= 420 and (sh_y + vh) <= 1050 and sh_x >= 16

    # 6. Editorial cut injection timing invariants (8-ch Doc map in 0:45-1:05 + 3 archival photos; Short map anchor)
    assert _select_archival_chapter_indices(8, 3) == [1, 4, 6]
    assert _find_location_beat_index(
        ["One tiny mistake freezes hikers.", "High on Mount Denali winds hit 100 mph.", "Pack wool layers."],
        "Denali National Park",
    ) == 1

    dummy_mp4 = tmp_path / "dummy.mp4"
    dummy_mp4.write_bytes(b"mp4")
    doc_clips = [
        MediaAsset(f"c{i}", "Pexels", str(i), "", "", f"clip{i}", f"A{i}", "Pexels", 1920, 1080, 15.0, local_path=dummy_mp4)
        for i in range(4)
    ]
    chapter_specs = [(i * 60.0, 60.0) for i in range(8)]
    chapter_clips = [doc_clips for _ in range(8)]
    base_doc_cuts = plan_chapter_synced_cuts(
        chapter_clips,
        chapter_specs,
        480.0,
        target_cut_seconds=7.5,
        min_cut_seconds=5.5,
        xfade_seconds=0.5,
        chapter_xfade_seconds=0.6,
    )
    net_before = sum(c.duration - c.transition_duration for c in base_doc_cuts)

    map_asset = MediaAsset("map_doc", "Editorial Map", "m1", "", "", "Map", "CG", "PD", 1920, 1080, 5.5, local_path=dummy_mp4)
    archival_map = {
        ch_idx: MediaAsset(f"arch_{ch_idx}", "Wikimedia Commons", f"a{ch_idx}", "", "", f"Arch {ch_idx}", "NPS", "PD", 1920, 1080, 6.5, local_path=dummy_mp4)
        for ch_idx in _select_archival_chapter_indices(8, 3)
    }
    enriched_doc = inject_editorial_cuts_into_documentary(base_doc_cuts, map_asset=map_asset, archival_assets=archival_map)
    net_after = sum(c.duration - c.transition_duration for c in enriched_doc)
    assert abs(net_after - net_before) < 0.05, f"Net documentary timing drifted: {net_before} -> {net_after}"

    # Verify GPS map sits strictly inside the 0:45-1:05 band and 3 strategic chapters received archival clips
    t_cur = 0.0
    map_start = None
    archival_chs: list[int] = []
    for c in enriched_doc:
        vis = c.duration - c.transition_duration
        if c.asset.asset_key == "map_doc":
            map_start = t_cur
            assert c.prebuilt is True
        elif c.asset.asset_key.startswith("arch_"):
            archival_chs.append(c.chapter_index)
            assert c.prebuilt is True
        t_cur += vis
    assert map_start is not None and 44.0 <= map_start <= 66.0, f"Map placed at {map_start:.1f}s outside 0:45-1:05 band"
    assert sorted(archival_chs) == [1, 4, 6]

    # Verify Short map anchor (1.8-2.2s) injection preserves exact total duration
    short_beat_specs = [(0.0, 2.4, True), (2.4, 3.2, False), (5.6, 2.4, False)]
    short_cuts = plan_beat_synced_cuts([doc_clips[:2], [doc_clips[2]], [doc_clips[3]]], short_beat_specs, 8.0)
    short_before = sum(c.duration for c in short_cuts)
    short_map_asset = MediaAsset("map_short", "Editorial Map", "ms1", "", "", "Map", "CG", "PD", 1080, 1920, 2.0, local_path=dummy_mp4)
    enriched_short = inject_map_anchor_into_short_cuts(
        short_cuts,
        short_beat_specs,
        target_beat=1,
        map_asset=short_map_asset,
        anchor_duration=2.0,
    )
    assert abs(sum(c.duration for c in enriched_short) - short_before) < 0.02
    short_map_cuts = [c for c in enriched_short if c.asset.asset_key == "map_short"]
    assert len(short_map_cuts) == 1 and short_map_cuts[0].prebuilt is True and 1.8 <= short_map_cuts[0].duration <= 2.2


def test_v10_viral_breakout_title_diversity_tts_loop_gimmick_filter_i18n_unblock_and_daily_catchup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import argparse
    import io
    from PIL import Image

    import campuncharted.graphics_engine as gfx_mod
    import campuncharted.youtube_engine as yt_mod
    from campuncharted.analytics_engine import find_underperforming_videos, run_analytics_optimization
    from campuncharted.audio_engine import prepare_tts_spoken_text
    from campuncharted.cli import build_parser, cmd_produce_short
    from campuncharted.config import (
        ApiCredentials,
        GEMINI_IMAGE_MODEL_COOLDOWN_SECONDS,
        GEMINI_ZERO_QUOTA_COOLDOWN_SECONDS,
        StudioPaths,
    )
    from campuncharted.content_engine import (
        ShortBeat,
        ShortScript,
        TranslationBatch,
        build_short_description,
        check_v10_short_viral_style,
        check_viral_title_diversity,
        list_candidate_gemini_models,
        validate_and_polish_short_script,
    )
    from campuncharted.graphics_engine import ArchivalPhoto
    from campuncharted.state_store import StateStore, atomic_write_json, is_unshootable_diy_or_gimmick, read_json
    from campuncharted.thumbnail_engine import (
        _is_image_model_rate_limited_or_unavailable,
        fetch_best_stock_photo_background,
    )
    from campuncharted.topic_catalog import SHORT_TOPICS, _load_trending_short_topics, pick_next_short_topic
    from campuncharted.youtube_engine import enqueue_video_for_post_processing, process_subtitle_queue

    # 1. Title-opener diversity & V10 viral style guardrails + mid-script anti-ellipsis normalization
    with pytest.raises(ValueError, match="Title-opener fatigue"):
        check_viral_title_diversity(
            "Why Wet River Rocks Explode Near Fire",
            recent_titles=["Why Dry Canyons Flood Fast", "Never Sleep on Bare Ground"],
        )
    # Rotating to an Imperative Warning or Consequence title passes cleanly
    check_viral_title_diversity(
        "Never Put Wet River Rocks Around Your Fire",
        recent_titles=["Why Dry Canyons Flood Fast", "Why Tent Vents Freeze"],
    )

    topic = SHORT_TOPICS[6]  # mistake_river_rocks_campfire
    raw_script = ShortScript(
        title="Never Put Wet River Rocks Around Your Fire",
        thumbnail_hook="EXPLODING ROCKS",
        pill_label="RULE #07",
        description_hook="Smooth creek stones trap hidden water pockets inside.",
        pinned_comment="Have you ever heard a river stone crack in a fire ring?",
        tags=["campfire", "bushcraft", "camping safety"],
        beats=[
            ShortBeat(narration="Never build a campfire ring with wet river stones.", visual_query="campfire river stones"),
            ShortBeat(narration="Smooth creek rocks soak cold water deep into tiny hidden cracks...", visual_query="stream stones water"),
            ShortBeat(narration="Your campfire heats that trapped moisture past boiling within minutes.", visual_query="campfire flames wood"),
            ShortBeat(narration="Extreme steam pressure builds until the rock shatters like hot shrapnel.", visual_query="fire sparks night"),
            ShortBeat(narration="Always gather dry hillside rocks far above the river high-water line.", visual_query="forest rocks camp"),
            ShortBeat(narration="Toss one soaked creek stone beside hot coals and...", visual_query="glowing campfire embers"),
        ],
    )
    polished = validate_and_polish_short_script(raw_script, topic, series_number=7)
    # Non-final Beat 2 trailing '...' normalized to '.', while Final Beat keeps '...' loop lead-in!
    assert polished.beats[1].narration.endswith("cracks.")
    assert polished.beats[-1].narration.endswith("and...")
    check_v10_short_viral_style(polished, recent_titles=["Why Dry Canyons Flood Fast"])

    jargon_script = polished.model_copy(
        update={
            "beats": [
                polished.beats[0],
                polished.beats[1].model_copy(update={"narration": "Rapid convective heat transfer triggers thermodynamic shock."}),
                *polished.beats[2:],
            ]
        }
    )
    with pytest.raises(ValueError, match="V10 plain-English gate"):
        check_v10_short_viral_style(jargon_script)

    # Mobile @CampUncharted CTA + preserved Related Video phrases
    desc = build_short_description(
        polished,
        topic,
        [],
        featured_documentary={"video_id": "lU84VAdD12U", "title": "Inside Zion's Deadliest Slot Canyon"},
    )
    assert "@CampUncharted" in desc and "Full Wilderness Documentary (Related Video):" in desc

    # 2. Edge-TTS spoken prosody stripper removes loop-killing trailing ellipses/dashes
    assert prepare_tts_spoken_text("Toss one soaked creek stone beside hot coals and...") == (
        "Toss one soaked creek stone beside hot coals and"
    )
    assert prepare_tts_spoken_text("Skip that foam pad—") == "Skip that foam pad"

    # 3. DIY / debunked survival myth filter + repo trending_topics.json hygiene + BRIDGE_COOLDOWN_SHORTS
    assert is_unshootable_diy_or_gimmick("How to Saw Wood With Paracord")
    assert is_unshootable_diy_or_gimmick("Polishing an aluminum beverage can with chocolate")
    assert is_unshootable_diy_or_gimmick("Melting beeswax and raw linseed oil")
    assert is_unshootable_diy_or_gimmick("thermal-weld polyethylene canteen")
    assert not is_unshootable_diy_or_gimmick("Shaving dry inner heartwood feather sticks in pouring rain")

    repo_root = Path(__file__).resolve().parents[1]
    live_trends = read_json(repo_root / "state" / "trending_topics.json", {}).get("topics") or []
    assert all(
        not is_unshootable_diy_or_gimmick(
            r.get("topic_id", ""),
            r.get("subject", ""),
            r.get("angle_hook", ""),
            " ".join(r.get("wiki_titles") or []),
        )
        for r in live_trends
    )

    t_store = StateStore(tmp_path / "v10_trends")
    atomic_write_json(
        t_store.state_dir / "trending_topics.json",
        {
            "topics": [
                {"topic_id": "trend_paracord_saw", "subject": "How to saw wood with paracord friction"},
                {"topic_id": "trend_clean_feather_stick", "subject": "Carving dry heartwood curls in rain"},
            ]
        },
    )
    loaded_trends = _load_trending_short_topics(t_store)
    assert [t.topic_id for t in loaded_trends] == ["trend_clean_feather_stick"]

    # Bridge cooldown: after 1 bridge Short + only 1 standalone Short, a 2nd unbridged doc waits until 3 standalone Shorts pass
    b_store = StateStore(tmp_path / "v10_bridge_cd")
    b_store.record_documentary("Banff National Park", "doc1", "Banff Mystery", 620.0)
    b_store.record_documentary("Zion National Park", "doc2", "Zion Flood Trap", 640.0)
    b_store.record_topic(topic_id="bridge_doc_zion_national_park", series="EXTREME_WEATHER_NATURE", title="T1", video_id="s1")
    b_store.record_topic(topic_id="mistake_river_rocks_campfire", series="CAMP_MISTAKES", title="T2", video_id="s2")
    picked_during_cd = pick_next_short_topic(b_store)
    assert not picked_during_cd.topic_id.startswith("bridge_doc_")
    b_store.record_topic(topic_id="hack_split_wet_log_dry_core", series="GEAR_AND_HACKS", title="T3", video_id="s3")
    b_store.record_topic(topic_id="mistake_lone_tree_lightning", series="CAMP_MISTAKES", title="T4", video_id="s4")
    picked_after_cd = pick_next_short_topic(b_store)
    assert picked_after_cd.topic_id == "bridge_doc_banff_national_park"

    # 4. Fix 8-day non-English caption deadlock when morning upload already spent 450 units on English CC + localizations
    q_store = StateStore(tmp_path / "v10_i18n")
    cues = [(0.0, 2.0, "Never camp in a dry slot canyon.")]
    enqueue_video_for_post_processing(q_store, video_id="v_morning", title="Morning Short", description="Desc", cues=cues, comment_posted=True)
    uploaded_caps: list[tuple[str, str]] = []

    class FakeCaps:
        def insert(self, **kwargs):
            s = kwargs["body"]["snippet"]
            uploaded_caps.append((s["videoId"], s["language"]))
            return SimpleNamespace(execute=lambda: {"id": "cap_ok"})

    class FakeVids:
        def list(self, **kwargs):
            return SimpleNamespace(execute=lambda: {"items": [{"id": kwargs["id"], "snippet": {"title": "T", "description": "D"}, "localizations": {}}]})

        def update(self, **kwargs):
            return SimpleNamespace(execute=lambda: {"id": kwargs["body"]["id"]})

    fake_yt = SimpleNamespace(captions=lambda: FakeCaps(), videos=lambda: FakeVids())
    monkeypatch.setattr(
        yt_mod,
        "translate_subtitles_and_metadata",
        lambda **kw: TranslationBatch(localized_title="Titulo", localized_description="Desc", translated_lines=["Linea"]),
    )
    monkeypatch.setattr(
        yt_mod,
        "translate_metadata_multi_lang",
        lambda **kw: {code: {"title": f"T_{code}", "description": f"D_{code}"} for code in kw["target_langs"]},
    )

    ref_day = datetime(2026, 12, 15, 9, 30, 0, tzinfo=timezone.utc)
    morning_stats = process_subtitle_queue(
        fake_yt,
        q_store,
        ApiCredentials(gemini_api_key="dummy"),
        tmp_path / "w_morn",
        daily_budget=1800,
        en_reserve=1250,
        max_captions=1,
        now_utc=ref_day,
    )
    assert morning_stats["quota_used_today"] == 450  # 400 EN caption + 50 batched metadata localization
    assert uploaded_caps == [("v_morning", "en")]

    # Afternoon optimizer run on the SAME UTC day now unblocks Spanish CC (850 <= 1800 - (1250 - 450) = 1000)!
    afternoon_stats = process_subtitle_queue(
        fake_yt,
        q_store,
        ApiCredentials(gemini_api_key="dummy"),
        tmp_path / "w_aft",
        daily_budget=1800,
        en_reserve=1250,
        now_utc=ref_day.replace(hour=14),
    )
    assert ("v_morning", "es") in uploaded_caps
    assert afternoon_stats["captions_uploaded"] == 1
    assert afternoon_stats["quota_used_today"] == 850

    # 5. Analytics #Shorts legacy format classification & active non-LEGACY thumbnail refresh prioritization
    under = find_underperforming_videos(
        [
            {"video_id": "leg1", "title": "Old Spot #Shorts #Camp", "format": "short", "series": "LEGACY", "views": 80, "published_at": "2026-10-10T10:00:00Z"},
            {"video_id": "doc_zion", "title": "Inside Zion's Flood Canyon", "format": "documentary", "series": "DOCUMENTARY", "views": 14, "published_at": "2026-12-07T16:00:00Z"},
            {"video_id": "sh_v2", "title": "Never Touch a Wet Tent Wall", "format": "short", "series": "CAMP_MISTAKES", "views": 110, "published_at": "2026-12-08T11:30:00Z"},
            {"video_id": "sh_top", "title": "Top Short", "format": "short", "series": "CAMP_MISTAKES", "views": 1350, "published_at": "2026-12-08T17:15:00Z"},
            {"video_id": "doc_top", "title": "Top Doc", "format": "documentary", "series": "DOCUMENTARY", "views": 400, "published_at": "2026-12-01T16:00:00Z"},
        ],
        now_utc=datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc),
    )
    assert [u["video_id"] for u in under[:3]] == ["doc_zion", "sh_v2", "leg1"]

    a_store = StateStore(tmp_path / "v10_ana")
    class FakeAnaReports:
        def query(self, **kwargs):
            if "dimensions" not in kwargs:
                return SimpleNamespace(
                    execute=lambda: {
                        "columnHeaders": [{"name": "views"}, {"name": "estimatedMinutesWatched"}, {"name": "averageViewDuration"}, {"name": "averageViewPercentage"}, {"name": "subscribersGained"}, {"name": "subscribersLost"}, {"name": "likes"}, {"name": "comments"}],
                        "rows": [[500, 10.0, 20.0, 65.0, 5, 1, 20, 2]],
                    }
                )
            return SimpleNamespace(
                execute=lambda: {
                    "columnHeaders": [{"name": "video"}, {"name": "views"}, {"name": "estimatedMinutesWatched"}, {"name": "averageViewDuration"}, {"name": "averageViewPercentage"}, {"name": "subscribersGained"}, {"name": "subscribersLost"}, {"name": "likes"}, {"name": "comments"}],
                    "rows": [["legacy_75s", 500, 10.0, 24.0, 62.0, 2, 0, 15, 1]],
                }
            )

    class FakeYtMeta:
        def list(self, **kwargs):
            return SimpleNamespace(
                execute=lambda: {
                    "items": [
                        {
                            "id": "legacy_75s",
                            "snippet": {"title": "Top 3 Winter Spots #Shorts #Camp", "publishedAt": "2026-10-12T10:00:00Z"},
                            "contentDetails": {"duration": "PT1M15S"},
                        }
                    ]
                }
            )

    ana_out = run_analytics_optimization(
        SimpleNamespace(videos=lambda: FakeYtMeta()),
        SimpleNamespace(reports=lambda: FakeAnaReports()),
        a_store,
        {"channel_id": "UCtest", "title": "CampUncharted"},
    )
    assert ana_out["format_metrics"]["shorts"]["count"] == 1
    assert ana_out["format_metrics"]["documentary"]["count"] == 0

    # 6. 7-day zero-quota Gemini image cooldown + Wikimedia landmark photo fallback + Gemini 2.5 emergency tail
    cool_zero, sec_zero = _is_image_model_rate_limited_or_unavailable(
        "429 RESOURCE_EXHAUSTED: Quota exceeded, please check your plan and billing details (limit: 0)"
    )
    cool_transient, sec_transient = _is_image_model_rate_limited_or_unavailable("429 RESOURCE_EXHAUSTED: rate limit")
    assert cool_zero and sec_zero == GEMINI_ZERO_QUOTA_COOLDOWN_SECONDS == 604800.0
    assert cool_transient and sec_transient == GEMINI_IMAGE_MODEL_COOLDOWN_SECONDS == 3600.0

    buf = io.BytesIO()
    img = Image.new("RGB", (1920, 1080), (24, 48, 72))
    img.paste((240, 185, 70), (960, 0, 1920, 1080))
    img.save(buf, format="JPEG", quality=90)
    wm_bytes = buf.getvalue()

    monkeypatch.setattr(
        gfx_mod,
        "search_wikimedia_photos",
        lambda *a, **kw: [
            ArchivalPhoto(
                photo_id="wmp_zion1",
                title="File:Zion Angels Landing Sunrise.jpg",
                download_url="https://upload.wikimedia.org/mock/zion.jpg",
                page_url="https://commons.wikimedia.org/wiki/File:Zion.jpg",
                author="NPS",
                license_name="Public Domain",
                attribution_label="NPS · Public Domain",
                width=2400,
                height=1350,
            )
        ],
    )

    class FakeWmSession:
        def get(self, url, **kwargs):
            return SimpleNamespace(status_code=200, content=wm_bytes)

    wm_best = fetch_best_stock_photo_background(
        tmp_path / "wm_thumb",
        title="Inside Zion's Deadliest Slot Canyon",
        place_label="Zion National Park",
        commons_category="Category:Videos of Zion National Park",
        format_type="documentary",
        session=FakeWmSession(),
    )
    assert wm_best is not None and wm_best.is_file() and "wikimedia_wmp_zion1" in wm_best.name

    fake_text_client = SimpleNamespace(
        models=SimpleNamespace(
            list=lambda: [
                SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"]),
                SimpleNamespace(name="models/gemini-3.5-flash", supported_actions=["generateContent"]),
            ]
        )
    )
    cand_models = list_candidate_gemini_models(fake_text_client)
    assert cand_models[0] == "gemini-3.5-flash"
    assert cand_models[-1] == "gemini-2.5-flash"

    # 7. Idempotent 2x/day Shorts catch-up guard (--respect-daily-limit + shorts-factory.yml catch-up schedule)
    c_paths = StudioPaths.from_root(tmp_path / "catchup_repo")
    c_paths.ensure_dirs()
    c_store = StateStore(c_paths.state_dir)
    c_store.record_topic(topic_id="t1", series="CAMP_MISTAKES", title="Short 1", video_id="v1", format_type="short")
    c_store.record_topic(topic_id="t2", series="GEAR_AND_HACKS", title="Short 2", video_id="v2", format_type="short")
    assert c_store.count_shorts_created_today() == 2

    parsed = build_parser().parse_args(["produce-short", "--respect-daily-limit"])
    assert parsed.respect_daily_limit is True
    rc = cmd_produce_short(
        argparse.Namespace(
            dry_run=False,
            series="",
            topic="",
            publish_now=False,
            skip_i18n=True,
            respect_daily_limit=True,
        ),
        c_paths,
        ApiCredentials(gemini_api_key=""),  # Would raise if not short-circuited by daily limit!
    )
    assert rc == 0

    wf_text = (repo_root / ".github" / "workflows" / "shorts-factory.yml").read_text(encoding="utf-8")
    assert "19 9,15 * * *" in wf_text
    assert "23 21 * * *" in wf_text
    assert "--respect-daily-limit" in wf_text



