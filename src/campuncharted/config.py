"""Central configuration for CampUncharted Studio v2."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

EXPECTED_CHANNEL_ID = "UCwzbmfB6P-s7RrZqHA1JCqw"
CHANNEL_HANDLE = "@CampUncharted"
CHANNEL_NAME = "CampUncharted"

# Shorts & Documentary production targets
SHORTS_WIDTH = 1080
SHORTS_HEIGHT = 1920
DOC_WIDTH = 1920
DOC_HEIGHT = 1080
VIDEO_FPS = 30

SHORTS_DAILY_LIMIT = 2
DOC_WEEKLY_LIMIT = 2

# Peak global UTC publishing slots (earlier EU midday + US morning/lunch/evening peak windows)
SHORTS_UTC_SLOTS = ((11, 30), (17, 15), (21, 30))
DOC_UTC_SLOTS = ((16, 0),)

# Monthly ambient marathon compilation targets (35-50 min watch-hours engine)
COMPILATION_DEFAULT_MINUTES = 42
COMPILATION_MIN_MINUTES = 35
COMPILATION_MAX_MINUTES = 50

# Weekly low-performing thumbnail refresh guardrails
THUMBNAIL_REFRESH_COOLDOWN_DAYS = 14
THUMBNAIL_MIN_AGE_HOURS = 48

# Persistent cross-run cooldown for transiently overloaded Gemini models (429/503/504)
GEMINI_MODEL_COOLDOWN_SECONDS = 900.0
GEMINI_IMAGE_MODEL_COOLDOWN_SECONDS = 3600.0
GEMINI_ZERO_QUOTA_COOLDOWN_SECONDS = 604800.0

# Multi-language subtitles & localized titles (priority order)
SUBTITLE_LANGUAGES = {
    "en": "English",
    "es": "Español",
    "tr": "Türkçe",
    "de": "Deutsch",
    "fr": "Français",
}

# Daily quota cap for caption/localization operations (out of 10,000 YouTube units/day)
# Keeps 8,200+ units always reserved for Shorts + Documentary + thumbnails.
DAILY_LANGUAGE_QUOTA_BUDGET = 1800
# Reserve quota during non-English backfill so 2 daily Shorts + Wed/Sat Documentary always get English CC + localizations
DAILY_EN_CAPTION_RESERVE = 1250

# Rolling FIFO limit for used stock media IDs so top wilderness search results recycle cleanly after ~650 clips
MAX_USED_MEDIA_IDS = 650

# High-quality Gemini model preference (active 3.x models first; 2.5 is last-resort emergency fallback)
GEMINI_PREFERRED_MODELS = (
    "gemini-3.5-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.0-flash",
    "gemini-3.1-pro-preview",
    "gemini-3.5-flash-lite",
)

# High-retention natural Edge-TTS narration voices
SHORTS_VOICES_EN = (
    "en-US-AndrewMultilingualNeural",
    "en-US-BrianMultilingualNeural",
    "en-US-ChristopherNeural",
    "en-GB-RyanNeural",
)
DOCUMENTARY_VOICES_EN = (
    "en-US-BrianMultilingualNeural",
    "en-US-AndrewMultilingualNeural",
    "en-US-GuyNeural",
)

# Shorts narration pacing: crisp, urgent, zero dead air for >100% seamless loop retention
SHORTS_TTS_RATE = "+13%"
SHORTS_TTS_PITCH = "+0Hz"
SHORTS_BEAT_GAP_SECONDS = 0.02

# Documentary narration pacing: warm, cinematic, engaging cold-open momentum
DOC_TTS_RATE = "+3%"
DOC_TTS_PITCH = "-1Hz"
DOC_CHAPTER_GAP_SECONDS = 0.55

# Core high-retention Shorts series (includes high-stakes WILD_STAYS; regional sightseeing stays in Documentaries or manual overrides)
SHORTS_ACTIVE_VIRAL_SERIES = (
    "CAMP_MISTAKES",
    "GEAR_AND_HACKS",
    "EXTREME_WEATHER_NATURE",
    "WILD_STAYS",
)

# Numbered series identity prefixes rendered on Short thumbnails & post-hook series badges (e.g. RULE #06, TRAP #03)
SERIES_IDENTITY_PREFIX = {
    "CAMP_MISTAKES": "RULE",
    "EXTREME_WEATHER_NATURE": "TRAP",
    "GEAR_AND_HACKS": "HACK",
    "WILD_STAYS": "WILD",
    "TURKEY_AND_EURASIA_HIDDEN": "HIDDEN",
}

# Cooldown window (in recent Shorts) to avoid consecutive hypothermia/freezing topics or back-to-back Documentary bridges
HYPOTHERMIA_COOLDOWN_SHORTS = 4
BRIDGE_COOLDOWN_SHORTS = 3

# Initial series rotation weights (dynamically updated by analytics_engine)
DEFAULT_SERIES_WEIGHTS = {
    "CAMP_MISTAKES": 0.30,
    "WILD_STAYS": 0.25,
    "GEAR_AND_HACKS": 0.20,
    "EXTREME_WEATHER_NATURE": 0.15,
    "TURKEY_AND_EURASIA_HIDDEN": 0.10,
}

# YouTube category IDs
CATEGORY_TRAVEL_EVENTS = "19"
CATEGORY_EDUCATION = "27"

USER_AGENT = "CampUnchartedStudio/2.0 (https://youtube.com/@CampUncharted)"


@dataclass(frozen=True)
class StudioPaths:
    repo_root: Path
    state_dir: Path
    work_dir: Path
    output_dir: Path
    cache_dir: Path

    @classmethod
    def from_root(cls, root: str | Path | None = None) -> "StudioPaths":
        base = Path(root or os.environ.get("CAMP_REPO_ROOT") or Path.cwd()).resolve()
        return cls(
            repo_root=base,
            state_dir=base / "state",
            work_dir=base / "work_tmp",
            output_dir=base / "build_output",
            cache_dir=base / "cache",
        )

    @property
    def fonts_dir(self) -> Path:
        return self.repo_root / "assets" / "fonts"

    @property
    def music_dir(self) -> Path:
        return self.repo_root / "assets" / "music"

    def ensure_dirs(self) -> None:
        for directory in (self.state_dir, self.work_dir, self.output_dir, self.cache_dir):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class ApiCredentials:
    gemini_api_key: str = field(default_factory=lambda: os.environ.get("GEMINI_API_KEY", "").strip())
    pexels_api_key: str = field(default_factory=lambda: os.environ.get("PEXELS_API_KEY", "").strip())
    pixabay_api_key: str = field(default_factory=lambda: os.environ.get("PIXABAY_API_KEY", "").strip())
    youtube_token_json: str = field(default_factory=lambda: os.environ.get("YOUTUBE_TOKEN_JSON", "").strip())
    youtube_client_secret_json: str = field(
        default_factory=lambda: os.environ.get("YOUTUBE_CLIENT_SECRET_JSON", "").strip()
    )
    expected_channel_id: str = field(
        default_factory=lambda: os.environ.get("YOUTUBE_CHANNEL_ID", EXPECTED_CHANNEL_ID).strip()
    )
