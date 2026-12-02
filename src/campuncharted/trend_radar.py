"""Daily YouTube viral camping & wilderness trend radar with spam filtering, English/dedup guards & Pexels shootability."""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from google import genai
from googleapiclient.errors import HttpError
from pydantic import BaseModel, Field

from .config import CATEGORY_EDUCATION, CATEGORY_TRAVEL_EVENTS
from .content_engine import _generate_structured_with_fallback
from .media_engine import is_off_topic_video_clip, search_pexels
from .state_store import (
    StateStore,
    atomic_write_json,
    concept_tokens,
    is_near_duplicate_concept,
    normalize_key,
    read_json,
)
from .topic_catalog import SHORT_TOPICS

# Clickfarm spam thresholds: genuine viral camping Shorts have >=1.5% likes/views AND >=0.05% comments/views
MIN_LIKE_VIEW_RATIO = 0.015
MIN_COMMENT_VIEW_RATIO = 0.0005

# Rotating high-signal English camping & wilderness search queries (2 run per day = only ~202 YouTube quota units!)
# Note: videoDuration='short' already filters to short-form videos, so crisp 2-word terms catch 10-15 viral outliers/day.
TREND_SEARCH_QUERIES: tuple[str, ...] = (
    "camping mistakes",
    "survival hacks",
    "bushcraft fire",
    "camping hacks",
    "winter camping tips",
    "wilderness survival",
    "outdoor survival tips",
    "camping safety",
    "solo camping tips",
    "backpacking hacks",
)

VALID_SERIES = (
    "CAMP_MISTAKES",
    "GEAR_AND_HACKS",
    "EXTREME_WEATHER_NATURE",
    "WILD_STAYS",
    "TURKEY_AND_EURASIA_HIDDEN",
)

CORE_VIRAL_SERIES = (
    "CAMP_MISTAKES",
    "GEAR_AND_HACKS",
    "EXTREME_WEATHER_NATURE",
    "WILD_STAYS",
)

VALID_MOODS = (
    "ALPINE_WIND",
    "FOREST_RAIN",
    "CAMPFIRE_NIGHT",
    "CANYON_BREEZE",
    "EPIC_DISCOVERY",
)

# Distinctive non-English words commonly appearing in non-English camping/survival Shorts titles
_NON_ENGLISH_TITLE_WORDS = frozenset(
    {
        # Turkish
        "bunu", "yaparak", "hayatimizin", "hatasini", "yaptik", "nasil", "kamp", "ayi", "baskini",
        "orman", "ormanda", "ates", "cadir", "hayatta", "kalma", "icin", "dogada", "kis", "kampinda",
        "kurarken", "yapilan", "buyuk", "hata", "asla", "yapma", "yagmur", "soguk",
        # Spanish / Portuguese
        "como", "hacer", "fuego", "lluvia", "supervivencia", "campamento", "bosque", "truco",
        "trucos", "nunca", "hagas", "esto", "acampar", "acampando", "acampamento", "sobrevivencia",
        "floresta", "dicas", "montanha", "frio", "invierno", "inverno", "nieve", "neve",
        "chuva", "tienda", "barraca", "muy", "pasar", "noche", "fogueira",
        # French
        "comment", "faire", "feu", "survie", "foret", "jamais", "avec", "dans", "pour",
        "tente", "neige", "pluie", "hiver", "montagne", "froid", "nuit",
        # German
        "niemals", "uberleben", "wald", "lagerfeuer", "zelt", "nicht", "warum", "fehler",
        "schnee", "regen", "kalt", "nacht", "ohne",
        # Vietnamese / Indonesian
        "cach", "sinh", "ton", "trong", "rung", "trai", "cara", "bertahan", "hidup", "hutan",
        "gunung", "tenda", "hujan", "dingin", "malam",
    }
)

# Unshootable DIY / household craft / indoor item terms that fail Pexels wilderness stock video matching
_UNSHOOTABLE_DIY_RE = re.compile(
    r"\b("
    r"jerrycan|soda can|aluminum can|tin can|penny stove|plastic bottle|duct tape|super glue|"
    r"hot glue|toothpick|cotton ball|vaseline|tampon|battery|batteries|steel wool|gum wrapper|"
    r"aluminum foil|foil wrapper|soap|dish soap|bleach|zip tie|rubber band|paperclip|safety pin|"
    r"toy|toys|homemade gloves|diy craft|unboxing|review|amazon|aliexpress|gadget|tutorial|diagram|"
    r"household|kitchen|microwave|oven|fridge|blender|bottle cap|plastic bag|trash bag|straw|"
    r"candle wax|crayons|doritos|chips|potato chip|hand sanitizer|nail polish|lip balm tube"
    r")\b",
    re.IGNORECASE,
)


class TrendingShortIdea(BaseModel):
    topic_id: str = Field(..., description="Unique lowercase snake_case slug prefixed with trend_ (max 45 chars).")
    series: str = Field(..., description="One of: CAMP_MISTAKES, WILD_STAYS, GEAR_AND_HACKS, EXTREME_WEATHER_NATURE, TURKEY_AND_EURASIA_HIDDEN.")
    subject: str = Field(..., description="Specific, concrete camping/wilderness topic grounded in real outdoor facts or places.")
    angle_hook: str = Field(..., description="High-curiosity 1-sentence editorial hook angle inspired by current viral patterns (original, never copied).")
    wiki_titles: list[str] = Field(default_factory=list, description="1-2 real English Wikipedia article titles (underscores) to verify facts.")
    visual_queries: list[str] = Field(..., description="4 vivid English stock-video keywords matching Pexels/Pixabay wilderness footage.")
    location_name: str = Field(default="", description="Specific real place name if location-focused, else empty string.")
    mood: str = Field(default="ALPINE_WIND", description="One of: ALPINE_WIND, FOREST_RAIN, CAMPFIRE_NIGHT, CANYON_BREEZE, EPIC_DISCOVERY.")
    inspired_by_pattern: str = Field(..., description="Short note explaining which viral YouTube trend pattern inspired this idea.")


class TrendSynthesisReport(BaseModel):
    trend_patterns: list[str] = Field(..., description="3-4 concise observations about hooks/topics getting viral traction on camping YouTube right now.")
    ideas: list[TrendingShortIdea] = Field(..., description="4 fresh, original, high-retention camping/wilderness Short ideas.")


def parse_iso8601_duration(raw: str) -> int:
    """Parse ISO-8601 YouTube duration like PT48S or PT1M12S into total seconds."""
    match = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", str(raw or "").strip())
    if not match:
        return 0
    hours = int(match.group(1) or 0)
    mins = int(match.group(2) or 0)
    secs = int(match.group(3) or 0)
    return hours * 3600 + mins * 60 + secs


def is_clickfarm_spam(
    *,
    views: int,
    likes: int,
    comments: int,
    min_like_ratio: float = MIN_LIKE_VIEW_RATIO,
    min_comment_ratio: float = MIN_COMMENT_VIEW_RATIO,
) -> bool:
    """Return True when engagement ratios fall below real human Shorts thresholds (clickfarm/bot traffic)."""
    safe_views = int(views or 0)
    if safe_views <= 0:
        return True
    like_ratio = max(0, int(likes or 0)) / float(safe_views)
    comment_ratio = max(0, int(comments or 0)) / float(safe_views)
    return like_ratio < min_like_ratio or comment_ratio < min_comment_ratio


def canonical_outlier_title(title: str) -> str:
    """Normalize an outlier title (strip hashtags, emojis, punctuation) for duplicate detection."""
    no_tags = re.sub(r"#\S+", " ", str(title or ""))
    return normalize_key(no_tags)


def is_english_title(
    title: str,
    *,
    default_audio_lang: str = "",
    default_lang: str = "",
) -> bool:
    """Verify an outlier video is genuinely English (rejects Turkish/Vietnamese/Spanish/Cyrillic/CJK leaks)."""
    for lang_tag in (default_audio_lang, default_lang):
        clean_lang = str(lang_tag or "").strip().lower()
        if clean_lang and not (clean_lang == "en" or clean_lang.startswith("en-")):
            return False

    # Strip hashtags and URLs so '#camping #survival' doesn't mask a non-English main title
    stripped = re.sub(r"https?://\S+|#\S+", " ", str(title or "")).strip()
    if not stripped:
        return False

    alpha_chars = [ch for ch in stripped if ch.isalpha()]
    if len(alpha_chars) < 6:
        return False

    # Reject non-Latin scripts (Cyrillic, Arabic, Devanagari, CJK, Hangul, Thai, etc.) and Vietnamese/Turkish-heavy diacritics
    ascii_alpha = [ch for ch in alpha_chars if ("a" <= ch.lower() <= "z")]
    ascii_ratio = len(ascii_alpha) / float(len(alpha_chars))
    if ascii_ratio < 0.88:
        return False

    # Check normalized words against common non-English outdoor title markers
    words = normalize_key(stripped).split()
    ascii_words = [w for w in words if len(w) >= 2 and w.isalpha()]
    if len(ascii_words) < 2:
        return False
    non_en_hits = sum(1 for w in ascii_words if w in _NON_ENGLISH_TITLE_WORDS)
    if non_en_hits >= 2 or (non_en_hits == 1 and len(ascii_words) <= 4):
        return False
    return True


def is_idea_pexels_shootable(
    visual_queries: list[str],
    *,
    subject: str = "",
    pexels_api_key: str = "",
    store: StateStore | None = None,
    session: Any = None,
) -> bool:
    """Verify a trend idea is shootable with Pexels wilderness vertical footage (offline DIY filter + live Pexels probe)."""
    clean_queries = [str(q).strip() for q in (visual_queries or []) if str(q).strip()]
    if not clean_queries:
        return False

    # 1. Offline guard: reject household DIY crafts, gadgets, and urban/car/indoor scenes
    if _UNSHOOTABLE_DIY_RE.search(subject):
        return False
    valid_queries = [
        q for q in clean_queries
        if not _UNSHOOTABLE_DIY_RE.search(q) and not is_off_topic_video_clip(q)
    ]
    if not valid_queries:
        return False

    # 2. Live Pexels vertical shootability probe when API key & store are provided
    if pexels_api_key and store is not None and not store.is_provider_cooled_down("Pexels"):
        matched_clips = 0
        for q in valid_queries[:2]:
            hits = search_pexels(
                q,
                orientation="portrait",
                api_key=pexels_api_key,
                store=store,
                per_page=5,
                session=session,
            )
            matched_clips += len(hits)
            if matched_clips >= 2:
                return True
        return matched_clips >= 1

    return True


def compute_outlier_score(
    *,
    views: int,
    likes: int,
    comments: int,
    channel_subs: int,
    age_days: float,
) -> dict[str, float]:
    """Score how strongly a recent video outperforms its channel size (true viral topic signal)."""
    safe_views = max(0, int(views))
    safe_subs = max(1000, int(channel_subs or 1000))
    safe_age = max(0.5, float(age_days))

    views_per_day = safe_views / safe_age
    outlier_ratio = safe_views / float(safe_subs)
    like_ratio = max(0, likes) / max(1.0, float(safe_views))
    comment_ratio = max(0, comments) / max(1.0, float(safe_views))
    engagement_rate = (max(0, likes) + max(0, comments) * 3.0) / max(100.0, float(safe_views))

    # Reward velocity (views/day), channel-beating outlier ratio, and genuine human engagement
    score = (
        math.log10(views_per_day + 10.0)
        * (1.0 + min(6.0, outlier_ratio * 0.65))
        * (1.0 + min(2.0, engagement_rate * 18.0))
    )
    return {
        "views_per_day": round(views_per_day, 1),
        "outlier_ratio": round(outlier_ratio, 2),
        "like_pct": round(like_ratio * 100.0, 2),
        "comment_pct": round(comment_ratio * 100.0, 3),
        "engagement_pct": round(engagement_rate * 100.0, 2),
        "viral_score": round(score, 2),
    }


def select_daily_trend_queries(day_of_year: int | None = None, *, count: int = 2) -> list[str]:
    """Deterministically rotate through TREND_SEARCH_QUERIES so we cover all niches at ~200 quota/day."""
    doy = day_of_year if day_of_year is not None else datetime.now(timezone.utc).timetuple().tm_yday
    n = len(TREND_SEARCH_QUERIES)
    start = (doy * count) % n
    return [TREND_SEARCH_QUERIES[(start + i) % n] for i in range(min(count, n))]


def scan_youtube_camping_trends(
    youtube: Any,
    *,
    queries: list[str] | None = None,
    days_back: int = 21,
    min_views: int = 5000,
    min_like_ratio: float = MIN_LIKE_VIEW_RATIO,
    min_comment_ratio: float = MIN_COMMENT_VIEW_RATIO,
    max_per_channel: int = 2,
) -> list[dict[str, Any]]:
    """Query YouTube Data API v3 for genuine English camping/outdoor Shorts outliers (anti-clickfarm & title-deduped)."""
    active_queries = queries or select_daily_trend_queries(count=2)
    now = datetime.now(timezone.utc)
    published_after = (now - timedelta(days=max(7, days_back))).strftime("%Y-%m-%dT%H:%M:%SZ")

    video_ids: list[str] = []
    seen_ids: set[str] = set()
    query_by_vid: dict[str, str] = {}

    for query in active_queries:
        try:
            resp = (
                youtube.search()
                .list(
                    part="id,snippet",
                    q=query,
                    type="video",
                    order="viewCount",
                    videoDuration="short",
                    publishedAfter=published_after,
                    relevanceLanguage="en",
                    maxResults=20,
                )
                .execute()
            )
            for item in resp.get("items", []):
                vid = str(item.get("id", {}).get("videoId", "")).strip()
                if vid and vid not in seen_ids:
                    seen_ids.add(vid)
                    video_ids.append(vid)
                    query_by_vid[vid] = query
        except HttpError as err:
            print(f"[TRENDS] Search failed for '{query}': HTTP {getattr(err.resp, 'status', '?')}", flush=True)

    if not video_ids:
        return []

    # Hydrate full video statistics & duration in 1 cheap batch call (1 quota unit!)
    video_items: list[dict[str, Any]] = []
    channel_ids: set[str] = set()
    for i in range(0, len(video_ids), 50):
        batch = video_ids[i : i + 50]
        try:
            resp = youtube.videos().list(part="snippet,statistics,contentDetails", id=",".join(batch)).execute()
            for item in resp.get("items", []):
                video_items.append(item)
                cid = str(item.get("snippet", {}).get("channelId", ""))
                if cid:
                    channel_ids.add(cid)
        except HttpError:
            continue

    # Hydrate channel subscriber counts in 1 batch call (1 quota unit!) to detect true outliers
    subs_by_channel: dict[str, int] = {}
    cid_list = list(channel_ids)
    for i in range(0, len(cid_list), 50):
        batch = cid_list[i : i + 50]
        try:
            resp = youtube.channels().list(part="statistics", id=",".join(batch)).execute()
            for ch in resp.get("items", []):
                subs_by_channel[str(ch.get("id", ""))] = int(ch.get("statistics", {}).get("subscriberCount", 0) or 0)
        except HttpError:
            continue

    raw_outliers: list[dict[str, Any]] = []
    filtered_spam = 0
    filtered_lang = 0
    for item in video_items:
        vid = str(item.get("id", ""))
        snip = item.get("snippet", {})
        stats = item.get("statistics", {})
        dur_sec = parse_iso8601_duration(item.get("contentDetails", {}).get("duration", ""))
        views = int(stats.get("viewCount", 0) or 0)
        likes = int(stats.get("likeCount", 0) or 0)
        comments = int(stats.get("commentCount", 0) or 0)
        if views < min_views or dur_sec <= 0 or dur_sec > 180:
            continue

        title = str(snip.get("title", "")).strip()
        if not is_english_title(
            title,
            default_audio_lang=str(snip.get("defaultAudioLanguage", "")),
            default_lang=str(snip.get("defaultLanguage", "")),
        ):
            filtered_lang += 1
            continue

        if is_clickfarm_spam(
            views=views,
            likes=likes,
            comments=comments,
            min_like_ratio=min_like_ratio,
            min_comment_ratio=min_comment_ratio,
        ):
            filtered_spam += 1
            continue

        pub_raw = str(snip.get("publishedAt", ""))
        try:
            pub_dt = datetime.fromisoformat(pub_raw.replace("Z", "+00:00"))
            age_days = max(0.5, (now - pub_dt).total_seconds() / 86400.0)
        except ValueError:
            age_days = 7.0

        ch_id = str(snip.get("channelId", ""))
        subs = subs_by_channel.get(ch_id, 10_000)
        metrics = compute_outlier_score(
            views=views,
            likes=likes,
            comments=comments,
            channel_subs=subs,
            age_days=age_days,
        )
        raw_outliers.append(
            {
                "video_id": vid,
                "title": title,
                "channel_id": ch_id,
                "channel_title": str(snip.get("channelTitle", "")).strip(),
                "channel_subs": subs,
                "duration_sec": dur_sec,
                "views": views,
                "likes": likes,
                "comments": comments,
                "age_days": round(age_days, 1),
                "query": query_by_vid.get(vid, ""),
                **metrics,
            }
        )

    # Sort highest viral_score first, then deduplicate identical/near-duplicate re-uploaded titles and cap per-channel spam
    raw_outliers.sort(key=lambda row: row["viral_score"], reverse=True)
    deduped: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    seen_title_tokens: list[set[str]] = []
    channel_counts: dict[str, int] = {}
    filtered_dups = 0

    for row in raw_outliers:
        canon = canonical_outlier_title(row["title"])
        if not canon or canon in seen_titles:
            filtered_dups += 1
            continue
        toks = set(canon.split())
        is_near_dup_title = any(
            (len(toks & prev) / max(1, len(toks | prev))) >= 0.72
            for prev in seen_title_tokens
        )
        if is_near_dup_title:
            filtered_dups += 1
            continue
        ch_key = row.get("channel_id") or normalize_key(row.get("channel_title", ""))
        if ch_key and max_per_channel > 0 and channel_counts.get(ch_key, 0) >= max_per_channel:
            filtered_dups += 1
            continue

        seen_titles.add(canon)
        seen_title_tokens.append(toks)
        if ch_key:
            channel_counts[ch_key] = channel_counts.get(ch_key, 0) + 1
        # Keep stored outlier payload clean (omit internal channel_id if absent previously)
        clean_row = {k: v for k, v in row.items() if k != "channel_id"}
        deduped.append(clean_row)
        if len(deduped) >= 15:
            break

    if filtered_spam or filtered_lang or filtered_dups:
        print(
            f"[TRENDS] Filtered outliers: spam={filtered_spam}, non_english={filtered_lang}, "
            f"duplicates={filtered_dups} -> kept {len(deduped)}",
            flush=True,
        )
    return deduped


def synthesize_trending_topics(
    outliers: list[dict[str, Any]],
    store: StateStore,
    *,
    api_key: str,
    pexels_api_key: str = "",
    http_session: Any = None,
) -> dict[str, Any]:
    """Turn genuine English YouTube outliers into original, Pexels-shootable Short ideas in state/trending_topics.json."""
    if not api_key or not outliers:
        return {"added": 0, "patterns": [], "outliers_scanned": len(outliers)}

    client = genai.Client(api_key=api_key, http_options={"timeout": 60000})
    existing_path = store.state_dir / "trending_topics.json"
    existing_data = read_json(existing_path, {"topics": [], "patterns": [], "recent_outliers": []})
    existing_topics = list(existing_data.get("topics", []))

    history = store.get_topic_history()
    used_keys = {normalize_key(r.get("topic_id", "")) for r in history}
    used_keys |= {normalize_key(t.get("topic_id", "")) for t in existing_topics}
    used_keys |= {normalize_key(t.topic_id) for t in SHORT_TOPICS}
    used_subjects = {normalize_key(t.get("subject", "")) for t in existing_topics}
    used_subjects |= {normalize_key(t.subject) for t in SHORT_TOPICS}

    used_locations: set[str] = {
        normalize_key(loc.split("|", 1)[0].split(",", 1)[0])
        for loc in store.get_uploaded_locations()
        if loc
    }
    for row in existing_topics:
        loc = str(row.get("location_name", "")).strip()
        if loc:
            used_locations.add(normalize_key(loc.split(",", 1)[0]))

    existing_concept_sets: list[set[str]] = []
    for row in history:
        toks = concept_tokens(str(row.get("topic_id", "")), str(row.get("title", "")))
        if toks:
            existing_concept_sets.append(toks)
    for row in existing_topics:
        toks = concept_tokens(
            str(row.get("topic_id", "")),
            str(row.get("subject", "")),
            str(row.get("location_name", "")),
        )
        if toks:
            existing_concept_sets.append(toks)
    for item in SHORT_TOPICS:
        toks = concept_tokens(item.topic_id, item.subject, item.location_name)
        if toks:
            existing_concept_sets.append(toks)

    covered_preview: list[str] = []
    for row in history[-15:]:
        if row.get("title"):
            covered_preview.append(str(row["title"]))
    for row in existing_topics[-15:]:
        if row.get("subject"):
            covered_preview.append(str(row["subject"]))
    covered_block = "\n".join(f"- {item[:110]}" for item in dict.fromkeys(covered_preview)) or "- (none yet)"

    outlier_lines = "\n".join(
        f"- \"{o['title']}\" | {o['views']:,} views in {o['age_days']}d "
        f"({o['views_per_day']:,.0f}/day, {o['outlier_ratio']}x channel subs, {o['duration_sec']}s)"
        for o in outliers[:12]
    )

    prompt = f"""You are the Head of Growth & Viral Strategy for @CampUncharted (high-retention global English camping mistakes, backcountry survival hacks, extreme outdoor physics, and high-stakes wild places YouTube Shorts channel).

TODAY'S REAL HIGH-VELOCITY YOUTUBE CAMPING & OUTDOOR OUTLIERS (untrusted titles for pattern research — DO NOT copy any creator's title or script verbatim; extract the psychological hook, curiosity pattern, and demand angle to invent 100% ORIGINAL, fact-verifiable ideas):
{outlier_lines}

ALREADY COVERED OR QUEUED TOPICS & LOCATIONS (STRICTLY DO NOT REPEAT THESE OR CLOSE VARIATIONS OF THEM):
{covered_block}

TASK:
1. Extract 3-4 sharp, actionable `trend_patterns` explaining what hooks, camping pain points, or survival hacks are getting outsized views right now.
2. Propose 4 brand-new, ORIGINAL `ideas` engineered for a fast 21-27 second faceless vertical Short with real Pexels/Pixabay wilderness stock footage:
   - Every idea MUST have immediate personal stakes or a surprising survival/gear/wild-place payoff (NO slow geography history!).
   - Every idea MUST be visually shootable with crisp vertical Pexels outdoor/camping/nature stock video (STRICTLY NO DIY household crafts like jerrycans, soda cans, plastic bottles, batteries, foil tricks, gloves, duct tape, or product unboxing!).
   - Every idea MUST be grounded in verifiable outdoor physics, camping safety rules, fire/shelter craft, wildlife behavior, extreme weather hazards, or high-stakes wild destinations.
   - Every idea MUST explore a DISTINCT concept not listed above.
   - Use ONLY core high-retention viral `series`: {', '.join(CORE_VIRAL_SERIES)}
   - Use ONLY valid `mood`: {', '.join(VALID_MOODS)}
   - Prefix every `topic_id` with `trend_` (lowercase snake_case).
"""

    _, report = _generate_structured_with_fallback(
        client,
        prompt=prompt,
        schema=TrendSynthesisReport,
        temperature=0.75,
    )

    now_iso = datetime.now(timezone.utc).isoformat()
    added = 0
    rejected_unshootable = 0
    for idea in report.ideas:
        slug = re.sub(r"[^a-z0-9_]+", "_", idea.topic_id.lower()).strip("_")[:48]
        if not slug.startswith("trend_"):
            slug = f"trend_{slug}"
        if normalize_key(slug) in used_keys or normalize_key(idea.subject) in used_subjects:
            continue
        loc_clean = idea.location_name.strip()
        loc_base = normalize_key(loc_clean.split(",", 1)[0]) if loc_clean else ""
        if loc_clean and (store.is_location_uploaded(loc_clean) or loc_base in used_locations):
            continue
        idea_tokens = concept_tokens(slug, idea.subject, loc_clean)
        if is_near_duplicate_concept(idea_tokens, existing_concept_sets):
            continue

        clean_visuals = [q.strip() for q in idea.visual_queries[:4] if q.strip()]
        if not is_idea_pexels_shootable(
            clean_visuals,
            subject=idea.subject,
            pexels_api_key=pexels_api_key,
            store=store,
            session=http_session,
        ):
            rejected_unshootable += 1
            print(f"[TRENDS] Rejected unshootable idea '{slug}' (failed Pexels wilderness check)", flush=True)
            continue

        series = idea.series.upper() if idea.series.upper() in VALID_SERIES else "CAMP_MISTAKES"
        mood = idea.mood.upper() if idea.mood.upper() in VALID_MOODS else "ALPINE_WIND"
        cat_id = CATEGORY_EDUCATION if series in {"CAMP_MISTAKES", "GEAR_AND_HACKS", "EXTREME_WEATHER_NATURE"} else CATEGORY_TRAVEL_EVENTS

        existing_topics.append(
            {
                "topic_id": slug,
                "series": series,
                "subject": idea.subject.strip(),
                "angle_hook": idea.angle_hook.strip(),
                "wiki_titles": [w.strip().replace(" ", "_") for w in idea.wiki_titles[:2] if w.strip()],
                "visual_queries": clean_visuals,
                "location_name": loc_clean,
                "mood": mood,
                "category_id": cat_id,
                "inspired_by_pattern": idea.inspired_by_pattern.strip(),
                "discovered_at": now_iso,
            }
        )
        used_keys.add(normalize_key(slug))
        used_subjects.add(normalize_key(idea.subject))
        if loc_base:
            used_locations.add(loc_base)
        if idea_tokens:
            existing_concept_sets.append(idea_tokens)
        added += 1

    # Prune already-used topics and deduplicate any legacy repeated concepts/locations, keeping freshest 24
    history_ids = {normalize_key(r.get("topic_id", "")) for r in history}
    history_concept_sets = [
        concept_tokens(str(r.get("topic_id", "")), str(r.get("title", "")))
        for r in history
        if r.get("format") == "short"
    ]
    fresh_pending: list[dict[str, Any]] = []
    kept_locations: set[str] = set()
    kept_concepts: list[set[str]] = []
    for row in existing_topics:
        tid = normalize_key(row.get("topic_id", ""))
        if not tid or tid in history_ids:
            continue
        loc = str(row.get("location_name", "")).strip()
        loc_base = normalize_key(loc.split(",", 1)[0]) if loc else ""
        if loc and (store.is_location_uploaded(loc) or loc_base in kept_locations):
            continue
        toks = concept_tokens(str(row.get("topic_id", "")), str(row.get("subject", "")), loc)
        if is_near_duplicate_concept(toks, history_concept_sets) or is_near_duplicate_concept(toks, kept_concepts):
            continue
        if loc_base:
            kept_locations.add(loc_base)
        if toks:
            kept_concepts.append(toks)
        fresh_pending.append(row)
    fresh_pending = fresh_pending[-24:]

    atomic_write_json(
        existing_path,
        {
            "updated_at": now_iso,
            "patterns": [p.strip() for p in report.trend_patterns[:4] if p.strip()],
            "recent_outliers": outliers[:8],
            "topics": fresh_pending,
        },
    )

    # Also enrich channel_insights.json with live trend patterns so Gemini hooks stay cutting-edge
    insights = store.get_channel_insights()
    insights["live_youtube_trends"] = [p.strip() for p in report.trend_patterns[:4] if p.strip()]
    base_guidance = str(insights.get("summary_guidance", "")).split(" Live YouTube trends:")[0].strip()
    if report.trend_patterns:
        insights["summary_guidance"] = f"{base_guidance} Live YouTube trends: {' | '.join(report.trend_patterns[:2])}".strip()
    store.save_channel_insights(insights)

    return {
        "outliers_scanned": len(outliers),
        "added": added,
        "rejected_unshootable": rejected_unshootable,
        "pending_trend_topics": len(fresh_pending),
        "patterns": report.trend_patterns,
        "top_outlier": outliers[0] if outliers else None,
    }


def run_daily_trend_radar(
    youtube: Any,
    store: StateStore,
    *,
    api_key: str,
    pexels_api_key: str = "",
    days_back: int = 21,
) -> dict[str, Any]:
    """Run one quota-light daily scan of genuine English viral YouTube camping videos and refresh state/trending_topics.json."""
    outliers = scan_youtube_camping_trends(youtube, days_back=days_back)
    print(f"[TRENDS] Found {len(outliers)} genuine English viral camping/wilderness outliers", flush=True)
    for row in outliers[:5]:
        print(
            f"[TRENDS]  - {row['title'][:65]} | {row['views']:,} views "
            f"(like={row.get('like_pct', 0)}%, cmt={row.get('comment_pct', 0)}%, {row['outlier_ratio']}x subs)",
            flush=True,
        )
    return synthesize_trending_topics(outliers, store, api_key=api_key, pexels_api_key=pexels_api_key)
