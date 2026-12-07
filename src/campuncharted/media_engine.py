"""Multi-provider stock video engine (Pexels, Pixabay, Wikimedia Commons) with FFprobe QC."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from .config import ApiCredentials, USER_AGENT
from .state_store import StateStore


@dataclass
class MediaAsset:
    asset_key: str
    provider: str
    asset_id: str
    download_url: str
    page_url: str
    title: str
    author: str
    license_name: str
    width: int
    height: int
    duration: float
    local_path: Path | None = None
    beat_index: int | None = None
    tags: str = ""

    @property
    def is_portrait(self) -> bool:
        return self.height > self.width


# Hard-reject cars, vehicles, traffic, cities, buildings, indoor/office scenes, and off-topic abstract clips
VIDEO_URBAN_VEHICLE_REJECT_RE = re.compile(
    r"\b("
    r"car|cars|automobile|automobiles|vehicle|vehicles|sedan|suv|jeep|truck|trucks|pickup|"
    r"van|vans|campervan|motorhome|rv|bus|buses|taxi|cab|motorcycle|motorbike|scooter|"
    r"traffic|highway|freeway|motorway|expressway|autobahn|asphalt|intersection|crosswalk|"
    r"parking|garage|gas station|petrol|dashboard|windshield|headlight|headlights|taillight|"
    r"driving|driver|commute|commuter|train|subway|metro|tram|railway|airplane|aircraft|"
    r"airport|runway|helicopter|jet|yacht|cruise|"
    r"city|cities|cityscape|downtown|urban|metropolis|skyline|skyscraper|skyscrapers|"
    r"street|streets|avenue|boulevard|sidewalk|alley|alleyway|building|buildings|tower|"
    r"apartment|apartments|condo|hotel|resort|mall|shop|store|supermarket|restaurant|"
    r"cafe|coffee shop|nightclub|stadium|factory|warehouse|industrial|construction|crane|"
    r"suburb|suburban|neighborhood|billboard|neon|"
    r"indoor|interior|office|desk|cubicle|classroom|hospital|gym|kitchen|bedroom|bathroom|"
    r"living room|studio|greenscreen|abstract|animation|animated|cartoon|3d render|cgi|"
    r"soap bubble|bubble art|confetti|glitter|fireworks|party|wedding|fashion|runway|"
    r"makeup|cosmetics|smartphone|laptop|computer|keyboard|tablet|coding|business|meeting|"
    r"corporate|finance|crypto|money|bank|shopping|selfie|tiktok|podcast|microphone"
    r")\b",
    re.IGNORECASE,
)

# Soft-demote semi-developed/crowded outdoor shots behind pure untouched wilderness
VIDEO_SOFT_DEMOTE_RE = re.compile(
    r"\b(road|roads|village|town|house|houses|crowd|crowded|tourist|tourists|boat|boats|ship|ferry)\b",
    re.IGNORECASE,
)

SEMANTIC_QUERY_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "in", "on", "at", "of", "to", "for", "with", "from", "by",
        "near", "over", "under", "into", "view", "shot", "video", "footage", "clip", "scene",
        "scenery", "scenic", "background", "cinematic", "dramatic", "beautiful", "aerial", "vertical",
        "portrait", "landscape", "nature", "natural", "outdoor", "outdoors", "wilderness", "wild",
    }
)

CONCRETE_NATURE_GEAR_STEMS = frozenset(
    {
        "tent", "campfire", "fire", "ember", "flame", "smoke", "ash", "coal", "wood", "log",
        "rock", "stone", "boulder", "river", "stream", "creek", "brook", "riverbed", "waterfall",
        "cascade", "glacier", "glacial", "ice", "iceberg", "snow", "snowfall", "snowstorm", "blizzard",
        "frost", "storm", "thunderstorm", "lightning", "rain", "rainforest", "downpour", "fog", "mist",
        "cloud", "wind", "pine", "spruce", "redwood", "sequoia", "forest", "tree", "canopy", "moss",
        "fern", "meadow", "tundra", "mountain", "alpine", "peak", "ridge", "summit", "valley", "gorge",
        "canyon", "cliff", "mesa", "arch", "desert", "dune", "sand", "sandstone", "salt", "lake",
        "pond", "lagoon", "fjord", "ocean", "sea", "coast", "beach", "wave", "tide", "driftwood",
        "volcano", "volcanic", "lava", "crater", "geyser", "thermal", "geothermal", "spring", "aurora",
        "star", "milky", "cave", "bear", "grizzly", "elk", "moose", "wolf", "fox", "bison", "goat",
        "eagle", "owl", "wildlife", "stove", "pot", "kettle", "boot", "backpack", "bag", "pad",
        "headlamp", "lantern", "flashlight", "rope", "knot", "carabiner", "tarp", "sleeping", "wool",
        "compass", "map", "trail", "hiker", "camper", "camping", "climber", "climbing", "sunrise",
        "sunset", "dawn", "dusk", "twilight", "night", "winter", "autumn", "turquoise", "granite",
    }
)

_GENERIC_AUTHOR_KEYS = frozenset(
    {
        "",
        "pexels contributor",
        "pixabay contributor",
        "wikimedia contributor",
        "unknown",
        "anonymous",
    }
)


def _normalize_clip_metadata(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def _stem_token(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith(("es", "ed")) and tok[:-2].isalpha():
        base = tok[:-1] if tok.endswith("es") and tok[-3] in "aeiou" else tok[:-2]
        if len(base) >= 3:
            return base
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _normalize_author_key(author: str) -> str:
    norm = _normalize_clip_metadata(author)
    if norm in _GENERIC_AUTHOR_KEYS:
        return ""
    return norm


def clip_semantic_relevance_score(metadata_text: str, query: str) -> int:
    """Score overlap between concrete nature/gear query terms and clip slug/tags metadata."""
    norm_meta = _normalize_clip_metadata(metadata_text)
    norm_query = _normalize_clip_metadata(query)
    if not norm_meta or not norm_query:
        return 0

    meta_raw = set(norm_meta.split())
    meta_stems = {_stem_token(tok) for tok in meta_raw if len(tok) >= 3}

    seen_stems: set[str] = set()
    score = 0
    for q_tok in norm_query.split():
        if len(q_tok) < 3 or q_tok in SEMANTIC_QUERY_STOPWORDS or q_tok.isdigit():
            continue
        q_stem = _stem_token(q_tok)
        if q_stem in seen_stems:
            continue
        seen_stems.add(q_stem)
        if q_tok in meta_raw or q_stem in meta_stems:
            score += 2 if (q_tok in CONCRETE_NATURE_GEAR_STEMS or q_stem in CONCRETE_NATURE_GEAR_STEMS) else 1
    return score


def find_rejected_video_terms(metadata_text: str, *, query: str = "") -> list[str]:
    """Return any car/city/urban/indoor/off-topic terms found in clip metadata unless explicitly requested in query."""
    norm_meta = _normalize_clip_metadata(metadata_text)
    if not norm_meta:
        return []
    norm_query = _normalize_clip_metadata(query)
    query_words = set(norm_query.split())
    rejected: list[str] = []
    for match in VIDEO_URBAN_VEHICLE_REJECT_RE.finditer(norm_meta):
        term = match.group(0).strip()
        if norm_query and (term in norm_query or all(w in query_words for w in term.split())):
            continue
        if term not in rejected:
            rejected.append(term)
    return rejected


def is_off_topic_video_clip(metadata_text: str, *, query: str = "") -> bool:
    """Return True if a stock video clip depicts cars, cities, traffic, indoor/office, or off-topic scenes."""
    return bool(find_rejected_video_terms(metadata_text, query=query))


def video_wilderness_penalty(metadata_text: str, *, query: str = "") -> int:
    """Return 0 for pure wilderness metadata, 1 when soft-demoted terms (road/village/crowd/boat) appear."""
    norm_meta = _normalize_clip_metadata(metadata_text)
    if not norm_meta:
        return 0
    norm_query = _normalize_clip_metadata(query)
    query_words = set(norm_query.split())
    for match in VIDEO_SOFT_DEMOTE_RE.finditer(norm_meta):
        term = match.group(0).strip()
        if norm_query and term in query_words:
            continue
        return 1
    return 0


def sanitize_query(query: str, max_len: int = 85) -> str:
    """Clean query strings so Pixabay (100-char limit) never returns HTTP 400."""
    cleaned = re.sub(r"[^A-Za-z0-9\s-]", " ", str(query or ""))
    words = cleaned.split()
    out: list[str] = []
    for w in words:
        candidate = " ".join(out + [w])
        if len(candidate) > max_len:
            break
        out.append(w)
    return " ".join(out).strip() or "wilderness nature camping"


def probe_video(path: Path) -> dict[str, Any] | None:
    """Inspect a downloaded video file with ffprobe; return dimensions & duration or None."""
    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,duration,avg_frame_rate:format=duration",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if proc.returncode != 0:
            return None
        info = json.loads(proc.stdout)
        streams = info.get("streams") or []
        if not streams:
            return None
        s0 = streams[0]
        width = int(s0.get("width") or 0)
        height = int(s0.get("height") or 0)
        dur_raw = s0.get("duration") or info.get("format", {}).get("duration") or 0
        duration = float(dur_raw)
        if width < 640 or height < 480 or duration < 2.5:
            return None
        return {"width": width, "height": height, "duration": duration}
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _handle_rate_limit(store: StateStore, provider: str, resp: requests.Response) -> None:
    status = resp.status_code
    retry_after = str(resp.headers.get("Retry-After", "")).strip()
    reset_hdr = str(resp.headers.get("X-Ratelimit-Reset", "")).strip()
    delay = 1800.0 if status in {401, 403, 429} else 300.0
    if retry_after.isdigit():
        delay = float(retry_after)
    elif reset_hdr.replace(".", "", 1).isdigit():
        candidate = float(reset_hdr) - time.time()
        if 30 <= candidate <= 86400:
            delay = candidate
    store.set_provider_cooldown(provider, status, delay, reason=f"HTTP {status}")
    print(f"[MEDIA] {provider} returned HTTP {status}; cooled down for {int(delay)}s", flush=True)


def search_pexels(
    query: str,
    *,
    orientation: str,
    api_key: str,
    store: StateStore,
    per_page: int = 20,
    session: requests.Session | None = None,
) -> list[MediaAsset]:
    """Search Pexels with explicit portrait/landscape orientation (huge Shorts upgrade!)."""
    if not api_key or store.is_provider_cooled_down("Pexels"):
        return []
    client = session or requests.Session()
    clean_q = sanitize_query(query, max_len=80)
    try:
        resp = client.get(
            "https://api.pexels.com/videos/search",
            params={"query": clean_q, "orientation": orientation, "per_page": per_page, "size": "medium"},
            headers={"Authorization": api_key, "User-Agent": USER_AGENT},
            timeout=(5, 15),
        )
        if resp.status_code != 200:
            _handle_rate_limit(store, "Pexels", resp)
            return []
        remaining = resp.headers.get("X-Ratelimit-Remaining")
        if remaining and remaining.isdigit() and int(remaining) <= 3:
            _handle_rate_limit(store, "Pexels", resp)
        data = resp.json()
    except (requests.RequestException, ValueError):
        return []

    assets: list[MediaAsset] = []
    for video in data.get("videos", []):
        dur = float(video.get("duration") or 0)
        if dur < 3.5:
            continue
        files = [
            f
            for f in video.get("video_files", [])
            if f.get("link") and f.get("file_type", "video/mp4") == "video/mp4" and int(f.get("width") or 0) >= 720
        ]
        if not files:
            continue

        # Pick sharpest 1080p-class file without wasting bandwidth on massive 4K raw files unless needed
        def file_rank(f: dict[str, Any]) -> tuple[int, int]:
            w, h = int(f.get("width") or 0), int(f.get("height") or 0)
            matches_orient = 0 if ((orientation == "portrait" and h >= w) or (orientation == "landscape" and w >= h)) else 1
            target_px = 1080 * 1920
            return (matches_orient, abs(w * h - target_px))

        best = min(files, key=file_rank)
        vid_id = str(video["id"])
        page = str(video.get("url", ""))
        slug_title = page.rstrip("/").split("/")[-1]
        tags_raw = video.get("tags")
        tags_text = " ".join(str(t) for t in tags_raw) if isinstance(tags_raw, list) else str(tags_raw or "")
        if is_off_topic_video_clip(f"{slug_title} {tags_text}", query=clean_q):
            continue
        assets.append(
            MediaAsset(
                asset_key=f"pex_{vid_id}",
                provider="Pexels",
                asset_id=vid_id,
                download_url=best["link"],
                page_url=page,
                title=slug_title,
                author=str(video.get("user", {}).get("name", "Pexels contributor")),
                license_name="Pexels License",
                width=int(best.get("width") or 0),
                height=int(best.get("height") or 0),
                duration=dur,
                tags=tags_text,
            )
        )
    return assets


def search_pixabay(
    query: str,
    *,
    orientation: str,
    api_key: str,
    store: StateStore,
    per_page: int = 20,
    session: requests.Session | None = None,
) -> list[MediaAsset]:
    """Search Pixabay Videos with sanitized queries (fixes v1 HTTP 400 bug!)."""
    if not api_key or store.is_provider_cooled_down("Pixabay"):
        return []
    client = session or requests.Session()
    # Pixabay strictly enforces <= 100 chars and URL-safe keywords
    clean_q = sanitize_query(query, max_len=70)
    try:
        resp = client.get(
            "https://pixabay.com/api/videos/",
            params={
                "key": api_key,
                "q": clean_q,
                "video_type": "film",
                "per_page": max(3, min(200, per_page)),
                "safesearch": "true",
            },
            headers={"User-Agent": USER_AGENT},
            timeout=(5, 15),
        )
        if resp.status_code != 200:
            _handle_rate_limit(store, "Pixabay", resp)
            return []
        data = resp.json()
    except (requests.RequestException, ValueError):
        return []

    assets: list[MediaAsset] = []
    for hit in data.get("hits", []):
        dur = float(hit.get("duration") or 0)
        if dur < 3.5:
            continue
        variants = [
            v
            for v in hit.get("videos", {}).values()
            if isinstance(v, dict) and v.get("url") and int(v.get("width") or 0) >= 720
        ]
        if not variants:
            continue
        best = max(variants, key=lambda v: (int(v.get("width") or 0) <= 1920, int(v.get("width") or 0) * int(v.get("height") or 0)))
        vid_id = str(hit["id"])
        tags_str = str(hit.get("tags", ""))
        page_url = str(hit.get("pageURL", ""))
        url_slug = page_url.rstrip("/").split("/")[-1]
        if is_off_topic_video_clip(f"{tags_str} {url_slug}", query=clean_q):
            continue
        assets.append(
            MediaAsset(
                asset_key=f"pix_{vid_id}",
                provider="Pixabay",
                asset_id=vid_id,
                download_url=best["url"],
                page_url=page_url,
                title=tags_str,
                author=str(hit.get("user", "Pixabay contributor")),
                license_name="Pixabay Content License",
                width=int(best.get("width") or 0),
                height=int(best.get("height") or 0),
                duration=dur,
                tags=tags_str,
            )
        )
    return assets


def search_wikimedia_commons(
    query: str,
    *,
    category: str = "",
    limit: int = 20,
    session: requests.Session | None = None,
) -> list[MediaAsset]:
    """Search Wikimedia Commons for CC0 / Public Domain / CC-BY HD videos (great for Documentaries!)."""
    client = session or requests.Session()
    api = "https://commons.wikimedia.org/w/api.php"
    allowed_licenses = {"CC0", "Public domain", "CC BY 4.0", "CC BY 3.0", "CC BY 2.0", "PD-USGov-NPS", "PD-USGov"}
    queries: list[dict[str, Any]] = []
    if category:
        queries.append(
            {
                "action": "query",
                "generator": "categorymembers",
                "gcmtitle": category,
                "gcmnamespace": 6,
                "gcmlimit": min(50, limit * 2),
                "prop": "imageinfo",
                "iiprop": "url|mime|extmetadata|size",
                "format": "json",
            }
        )
    clean_q = sanitize_query(query, max_len=60)
    queries.append(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": f'filetype:video "{clean_q}"',
            "gsrnamespace": 6,
            "gsrlimit": limit,
            "prop": "imageinfo",
            "iiprop": "url|mime|extmetadata|size",
            "format": "json",
        }
    )

    assets: list[MediaAsset] = []
    seen: set[str] = set()
    for params in queries:
        try:
            resp = client.get(api, params=params, headers={"User-Agent": USER_AGENT}, timeout=(6, 15))
            if resp.status_code != 200:
                continue
            pages = resp.json().get("query", {}).get("pages", {}).values()
        except (requests.RequestException, ValueError):
            continue
        for page in pages:
            title = str(page.get("title", ""))
            if not title or title in seen or re.search(r"interview|speech|ceremony|president|press", title, re.I):
                continue
            info = (page.get("imageinfo") or [{}])[0]
            if not str(info.get("mime", "")).startswith("video/"):
                continue
            width = int(info.get("width") or 0)
            height = int(info.get("height") or 0)
            size = int(info.get("size") or 0)
            if width < 1280 or height < 720 or size <= 0 or size > 120_000_000:
                continue
            meta = info.get("extmetadata", {})
            desc_text = re.sub(r"<[^>]+>", " ", str(meta.get("ImageDescription", {}).get("value", "")))
            if is_off_topic_video_clip(f"{title} {desc_text}", query=clean_q):
                continue
            lic = re.sub(r"<[^>]+>", "", str(meta.get("LicenseShortName", {}).get("value", ""))).strip()
            if lic not in allowed_licenses:
                continue
            url = str(info.get("url", ""))
            if not url:
                continue
            seen.add(title)
            author = re.sub(r"<[^>]+>", "", str(meta.get("Artist", {}).get("value", "Wikimedia contributor"))).strip()[:120]
            title_digest = hashlib.sha256(title.encode("utf-8")).hexdigest()[:12]
            assets.append(
                MediaAsset(
                    asset_key=f"wmc_{title_digest}",
                    provider="Wikimedia Commons",
                    asset_id=title,
                    download_url=url,
                    page_url=str(info.get("descriptionurl", "")),
                    title=title,
                    author=author,
                    license_name=lic,
                    width=width,
                    height=height,
                    duration=float(info.get("duration") or 15.0),
                )
            )
    return assets


def download_asset(asset: MediaAsset, dest_path: Path, *, session: requests.Session | None = None) -> bool:
    """Stream-download a video asset and validate it with ffprobe."""
    client = session or requests.Session()
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    try:
        with client.get(asset.download_url, headers={"User-Agent": USER_AGENT}, timeout=(10, 90), stream=True) as resp:
            if resp.status_code != 200:
                return False
            ctype = resp.headers.get("content-type", "").lower()
            if "text/html" in ctype or "application/json" in ctype:
                return False
            total = 0
            with tmp_path.open("wb") as handle:
                for chunk in resp.iter_content(chunk_size=256 * 1024):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > 130_000_000:
                        return False
                    handle.write(chunk)
        if total < 50_000:
            return False
        probed = probe_video(tmp_path)
        if not probed:
            return False
        tmp_path.replace(dest_path)
        asset.local_path = dest_path
        asset.width = probed["width"]
        asset.height = probed["height"]
        asset.duration = probed["duration"]
        return True
    except (requests.RequestException, OSError):
        return False
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _probe_clip_brightness(mp4_path: Path, duration: float, probe_dir: Path, tag: str) -> tuple[float, float] | None:
    """Sample a mid-clip frame to reject pitch-black/murky stock clips immediately per beat."""
    from PIL import Image, ImageStat

    probe_dir.mkdir(parents=True, exist_ok=True)
    ts = max(0.3, min(max(0.3, duration - 0.3), duration * 0.35))
    out_png = probe_dir / f"bright_{tag}.png"
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{ts:.3f}",
                "-i",
                str(mp4_path),
                "-frames:v",
                "1",
                str(out_png),
            ],
            check=True,
            timeout=20,
        )
        if not out_png.is_file():
            return None
        with Image.open(out_png) as raw:
            rgb = raw.convert("RGB").resize((180, 180), Image.Resampling.BILINEAR)
            stat = ImageStat.Stat(rgb)
            return sum(stat.mean) / 3.0, sum(stat.stddev) / 3.0
    except (OSError, subprocess.SubprocessError):
        return None


def fetch_beat_synced_clips(
    beat_queries: list[str],
    *,
    orientation: str = "portrait",
    work_dir: Path,
    creds: ApiCredentials,
    store: StateStore,
    fallback_queries: tuple[str, ...] = (),
    clips_per_beat: int = 1,
    hook_clips: int = 2,
    beat_durations: list[float] | None = None,
    split_beat_threshold: float = 3.0,
    min_brightness: float = 20.0,
    hook_min_brightness: float = 42.0,
    session: requests.Session | None = None,
    brightness_probe: Any = None,
) -> list[list[MediaAsset]]:
    """Fetch bright, wilderness-filtered, native-orientation stock clips matched 1-to-1 to EVERY spoken beat query.

    Beat 0 (the 0-2s hook) enforces higher brightness and fetches 2 shots for an immediate rapid scroll-stopping cut.
    When `beat_durations` is supplied, any spoken beat longer than `split_beat_threshold` also fetches 2 distinct
    clips so the Shorts editor cuts between genuinely different shots instead of jump-cutting the same clip.
    """
    used_ids = set(store.get_used_media_ids())
    seen_in_video: set[str] = set()
    used_authors_in_video: set[str] = set()
    client = session or requests.Session()
    probe_fn = brightness_probe or _probe_clip_brightness

    clips_dir = work_dir / "clips_beats"
    probe_dir = work_dir / "clips_probe"
    clips_dir.mkdir(parents=True, exist_ok=True)
    probe_dir.mkdir(parents=True, exist_ok=True)

    generic_fallbacks = (
        ("camping tent mountains sunrise", "wilderness forest hiking", "mountain river landscape")
        if orientation == "portrait"
        else ("mountain wilderness aerial landscape", "forest river nature sunrise", "national park scenic vista")
    )
    clean_fallbacks = [sanitize_query(q) for q in (*fallback_queries, *generic_fallbacks) if q]

    def _priority(a: MediaAsset, q: str) -> tuple[int, int, int, int, float]:
        orient_ok = 0 if ((orientation == "portrait" and a.is_portrait) or (orientation == "landscape" and not a.is_portrait)) else 1
        meta_blob = f"{a.title} {a.tags} {a.page_url}"
        wilderness_pen = video_wilderness_penalty(meta_blob, query=q)
        hd_ok = 0 if max(a.width, a.height) >= 1080 else 1
        sem_score = clip_semantic_relevance_score(meta_blob, q)
        # Prefer punchy 6-22s shots over 90s slow drone clips
        dur_penalty = abs(min(40.0, a.duration) - 14.0)
        return (orient_ok, wilderness_pen, hd_ok, -sem_score, dur_penalty)

    query_cache: dict[str, list[MediaAsset]] = {}

    def _search_for(q: str) -> list[MediaAsset]:
        cq = sanitize_query(q)
        if cq in query_cache:
            return query_cache[cq]
        batch: list[MediaAsset] = []
        batch.extend(
            search_pexels(cq, orientation=orientation, api_key=creds.pexels_api_key, store=store, per_page=10, session=client)
        )
        if len(batch) < 4:
            batch.extend(
                search_pixabay(cq, orientation=orientation, api_key=creds.pixabay_api_key, store=store, per_page=10, session=client)
            )
        batch = [a for a in batch if not is_off_topic_video_clip(f"{a.title} {a.tags} {a.page_url}", query=cq)]
        batch.sort(key=lambda a: _priority(a, cq))
        query_cache[cq] = batch
        return batch

    beat_results: list[list[MediaAsset]] = []
    all_selected: list[MediaAsset] = []

    for b_idx, raw_q in enumerate(beat_queries):
        if b_idx == 0:
            wanted = max(1, hook_clips)
        elif beat_durations and b_idx < len(beat_durations) and float(beat_durations[b_idx]) > split_beat_threshold:
            wanted = max(2, clips_per_beat)
        else:
            wanted = max(1, clips_per_beat)
        min_lum = hook_min_brightness if b_idx == 0 else min_brightness
        selected_for_beat: list[MediaAsset] = []
        fallback_dark: list[tuple[float, MediaAsset]] = []
        deferred_same_author: list[tuple[str, int, MediaAsset]] = []

        # Search this beat's EXACT visual_query first, then topic fallback queries only if needed
        candidate_queries = [raw_q]
        if clean_fallbacks:
            candidate_queries.append(clean_fallbacks[b_idx % len(clean_fallbacks)])
            candidate_queries.append(clean_fallbacks[(b_idx + 1) % len(clean_fallbacks)])

        def _try_accept_candidate(
            candidate: MediaAsset,
            q_try: str,
            cand_tag: str,
            *,
            enforce_author: bool,
        ) -> bool:
            if candidate.asset_key in used_ids or candidate.asset_key in seen_in_video:
                return False
            author_key = _normalize_author_key(candidate.author)
            if enforce_author and author_key and author_key in used_authors_in_video:
                deferred_same_author.append((q_try, len(deferred_same_author), candidate))
                return False
            seen_in_video.add(candidate.asset_key)
            ext = ".webm" if candidate.download_url.lower().endswith(".webm") else ".mp4"
            dest = clips_dir / f"beat{b_idx:02d}_{cand_tag}_{candidate.asset_key}{ext}"
            if not download_asset(candidate, dest, session=client):
                return False
            candidate.beat_index = b_idx
            metrics = probe_fn(dest, candidate.duration, probe_dir, f"b{b_idx:02d}_{cand_tag}")
            if metrics is not None:
                lum, contrast = metrics
                if lum < min_lum or contrast < 7.0:
                    print(
                        f"[MEDIA] Beat {b_idx} skipped dark/flat clip {candidate.asset_key} "
                        f"(lum={lum:.1f}<{min_lum:.0f}, std={contrast:.1f}); trying next match for '{q_try}'",
                        flush=True,
                    )
                    fallback_dark.append((lum + contrast, candidate))
                    return False
            selected_for_beat.append(candidate)
            all_selected.append(candidate)
            if author_key:
                used_authors_in_video.add(author_key)
            print(
                f"[MEDIA] Beat {b_idx} matched '{q_try}' -> {candidate.provider} {candidate.asset_id} "
                f"({candidate.width}x{candidate.height}, {candidate.duration:.1f}s)",
                flush=True,
            )
            return True

        for q_try in dict.fromkeys(sanitize_query(x) for x in candidate_queries if x):
            if len(selected_for_beat) >= wanted:
                break
            deferred_same_author.clear()
            candidates = _search_for(q_try)
            for cand_idx, candidate in enumerate(candidates):
                if len(selected_for_beat) >= wanted:
                    break
                _try_accept_candidate(candidate, q_try, f"{cand_idx:02d}", enforce_author=True)

            # Graceful fallback ONLY if distinct authors in this query were exhausted before reaching `wanted`
            if len(selected_for_beat) < wanted and deferred_same_author:
                for q_def, def_idx, candidate in deferred_same_author:
                    if len(selected_for_beat) >= wanted:
                        break
                    _try_accept_candidate(candidate, q_def, f"da{def_idx:02d}", enforce_author=False)

        if not selected_for_beat and fallback_dark:
            # Never leave a beat empty: pick the brightest available downloaded clip for this beat
            fallback_dark.sort(key=lambda pair: pair[0], reverse=True)
            best_fb = fallback_dark[0][1]
            selected_for_beat.append(best_fb)
            all_selected.append(best_fb)
            fb_author = _normalize_author_key(best_fb.author)
            if fb_author:
                used_authors_in_video.add(fb_author)

        beat_results.append(selected_for_beat)

    # Final safety net: if any beat still has 0 clips, borrow a non-adjacent already-selected clip
    if all_selected:
        for b_idx, bucket in enumerate(beat_results):
            if not bucket:
                donor = all_selected[(b_idx + 2) % len(all_selected)]
                beat_results[b_idx] = [donor]

    return beat_results


def fetch_chapter_synced_clips(
    chapter_queries: list[list[str]],
    *,
    orientation: str = "landscape",
    clips_per_chapter: int = 4,
    work_dir: Path,
    creds: ApiCredentials,
    store: StateStore,
    fallback_queries: tuple[str, ...] = (),
    commons_category: str = "",
    min_brightness: float = 18.0,
    session: requests.Session | None = None,
    brightness_probe: Any = None,
) -> list[list[MediaAsset]]:
    """Fetch wilderness-filtered, brightness-verified landscape clips strictly aligned per Documentary chapter."""
    used_ids = set(store.get_used_media_ids())
    seen_in_video: set[str] = set()
    client = session or requests.Session()
    probe_fn = brightness_probe or _probe_clip_brightness

    clips_dir = work_dir / "clips_chapters"
    probe_dir = work_dir / "clips_chapter_probe"
    clips_dir.mkdir(parents=True, exist_ok=True)
    probe_dir.mkdir(parents=True, exist_ok=True)

    generic_fallbacks = (
        ("camping tent mountains sunrise", "wilderness forest hiking", "mountain river landscape")
        if orientation == "portrait"
        else ("mountain wilderness aerial landscape", "forest river nature sunrise", "national park scenic vista")
    )
    clean_fallbacks = [sanitize_query(q) for q in (*fallback_queries, *generic_fallbacks) if q]

    def _priority(a: MediaAsset, q: str) -> tuple[int, int, int, int, float]:
        orient_ok = 0 if ((orientation == "portrait" and a.is_portrait) or (orientation == "landscape" and not a.is_portrait)) else 1
        meta_blob = f"{a.title} {a.tags} {a.page_url}"
        wilderness_pen = video_wilderness_penalty(meta_blob, query=q)
        hd_ok = 0 if max(a.width, a.height) >= 1280 else 1
        sem_score = clip_semantic_relevance_score(meta_blob, q)
        return (orient_ok, wilderness_pen, hd_ok, -sem_score, -min(35.0, a.duration))

    query_cache: dict[str, list[MediaAsset]] = {}

    def _search_for(q: str, *, include_commons: bool = False) -> list[MediaAsset]:
        cq = sanitize_query(q)
        cache_key = f"{cq}|wmc={int(include_commons)}"
        if cache_key in query_cache:
            return query_cache[cache_key]
        batch: list[MediaAsset] = []
        batch.extend(
            search_pexels(cq, orientation=orientation, api_key=creds.pexels_api_key, store=store, per_page=10, session=client)
        )
        if len(batch) < 4:
            batch.extend(
                search_pixabay(cq, orientation=orientation, api_key=creds.pixabay_api_key, store=store, per_page=10, session=client)
            )
        if orientation == "landscape" and (include_commons or len(batch) < 3):
            batch.extend(
                search_wikimedia_commons(
                    cq,
                    category=commons_category if include_commons else "",
                    limit=10,
                    session=client,
                )
            )
        batch = [a for a in batch if not is_off_topic_video_clip(f"{a.title} {a.tags} {a.page_url}", query=cq)]
        batch.sort(key=lambda a: _priority(a, cq))
        query_cache[cache_key] = batch
        return batch

    chapter_results: list[list[MediaAsset]] = []
    all_selected: list[MediaAsset] = []
    wanted = max(1, int(clips_per_chapter))

    for ch_idx, raw_queries in enumerate(chapter_queries):
        selected_for_ch: list[MediaAsset] = []
        used_authors_in_chapter: set[str] = set()
        fallback_dark: list[tuple[float, MediaAsset]] = []
        deferred_same_author: list[tuple[str, int, MediaAsset]] = []

        # Try THIS chapter's own visual queries first (1 clip per distinct chapter query for visual variety, then second pass)
        own_queries = [sanitize_query(q) for q in raw_queries if str(q or "").strip()]
        ch_fallbacks = []
        if clean_fallbacks:
            ch_fallbacks = [
                clean_fallbacks[(ch_idx + offset) % len(clean_fallbacks)]
                for offset in range(min(3, len(clean_fallbacks)))
            ]
        ordered_queries = list(dict.fromkeys([*own_queries, *ch_fallbacks]))

        def _try_accept_ch_candidate(
            candidate: MediaAsset,
            q_try: str,
            cand_tag: str,
            *,
            enforce_author: bool,
        ) -> bool:
            if candidate.asset_key in used_ids or candidate.asset_key in seen_in_video:
                return False
            author_key = _normalize_author_key(candidate.author)
            if enforce_author and author_key and author_key in used_authors_in_chapter:
                deferred_same_author.append((q_try, len(deferred_same_author), candidate))
                return False
            seen_in_video.add(candidate.asset_key)
            ext = ".webm" if candidate.download_url.lower().endswith(".webm") else ".mp4"
            dest = clips_dir / f"ch{ch_idx:02d}_{cand_tag}_{candidate.asset_key}{ext}"
            if not download_asset(candidate, dest, session=client):
                return False
            candidate.beat_index = ch_idx
            metrics = probe_fn(dest, candidate.duration, probe_dir, f"ch{ch_idx:02d}_{cand_tag}")
            if metrics is not None:
                lum, contrast = metrics
                if lum < min_brightness or contrast < 6.5:
                    print(
                        f"[MEDIA] Chapter {ch_idx + 1} skipped dark/flat clip {candidate.asset_key} "
                        f"(lum={lum:.1f}<{min_brightness:.0f}, std={contrast:.1f})",
                        flush=True,
                    )
                    fallback_dark.append((lum + contrast, candidate))
                    return False
            selected_for_ch.append(candidate)
            all_selected.append(candidate)
            if author_key:
                used_authors_in_chapter.add(author_key)
            print(
                f"[MEDIA] Chapter {ch_idx + 1} ({len(selected_for_ch)}/{wanted}) matched '{q_try}' -> "
                f"{candidate.provider} {candidate.asset_id} ({candidate.width}x{candidate.height}, {candidate.duration:.1f}s)",
                flush=True,
            )
            return True

        # Pass A: take up to 1 distinct bright clip per query & distinct author so a chapter spans all its visual motifs
        # Pass B: if still short of `wanted`, pull additional distinct-author clips from those same chapter queries
        for pass_cap in (1, wanted):
            if len(selected_for_ch) >= wanted:
                break
            for q_idx, q_try in enumerate(ordered_queries):
                if len(selected_for_ch) >= wanted:
                    break
                candidates = _search_for(q_try, include_commons=(ch_idx == 0 and q_idx == 0))
                taken_from_query = 0
                for cand_idx, candidate in enumerate(candidates):
                    if len(selected_for_ch) >= wanted or taken_from_query >= pass_cap:
                        break
                    if _try_accept_ch_candidate(candidate, q_try, f"q{q_idx:02d}_{cand_idx:02d}", enforce_author=True):
                        taken_from_query += 1

        # Graceful fallback ONLY if distinct authors in this chapter were exhausted before reaching `wanted`
        if len(selected_for_ch) < wanted and deferred_same_author:
            for q_try, def_idx, candidate in deferred_same_author:
                if len(selected_for_ch) >= wanted:
                    break
                _try_accept_ch_candidate(candidate, q_try, f"da{def_idx:02d}", enforce_author=False)

        if not selected_for_ch and fallback_dark:
            fallback_dark.sort(key=lambda pair: pair[0], reverse=True)
            best_fb = fallback_dark[0][1]
            selected_for_ch.append(best_fb)
            all_selected.append(best_fb)

        chapter_results.append(selected_for_ch)

    if all_selected:
        for ch_idx, bucket in enumerate(chapter_results):
            if not bucket:
                donor = all_selected[(ch_idx + 2) % len(all_selected)]
                chapter_results[ch_idx] = [donor]

    return chapter_results


def fetch_clips_for_queries(
    queries: list[str],
    *,
    orientation: str,
    target_clips: int,
    work_dir: Path,
    creds: ApiCredentials,
    store: StateStore,
    fallback_queries: tuple[str, ...] = (),
    commons_category: str = "",
) -> list[MediaAsset]:
    """Fetch a diverse, wilderness-filtered, deduplicated set of playable clips across ALL queries (round-robin)."""
    used_ids = store.get_used_media_ids()
    selected: list[MediaAsset] = []
    seen_keys: set[str] = set()
    session = requests.Session()

    all_queries = list(dict.fromkeys([sanitize_query(q) for q in queries if q] + [sanitize_query(q) for q in fallback_queries if q]))
    if orientation == "portrait":
        all_queries.extend(["camping tent mountains nature", "wilderness forest hiking sunset", "mountain river landscape"])
    else:
        all_queries.extend(["mountain wilderness aerial landscape", "forest river nature sunrise", "national park scenic vista"])

    # Gather diverse candidates across EVERY query (cap per query so later chapters/beats aren't starved!)
    per_query_cap = max(3, (target_clips * 2) // max(1, min(len(all_queries), target_clips)))
    buckets: list[tuple[str, list[MediaAsset]]] = []
    total_found = 0
    for idx, query in enumerate(all_queries):
        if total_found >= target_clips * 3 and idx >= min(len(queries), target_clips):
            break
        batch: list[MediaAsset] = []
        batch.extend(search_pexels(query, orientation=orientation, api_key=creds.pexels_api_key, store=store, per_page=10, session=session))
        if len(batch) < 4:
            batch.extend(search_pixabay(query, orientation=orientation, api_key=creds.pixabay_api_key, store=store, per_page=10, session=session))
        if orientation == "landscape" and (idx == 0 or len(batch) < 3):
            batch.extend(
                search_wikimedia_commons(
                    query,
                    category=commons_category if idx == 0 else "",
                    limit=12,
                    session=session,
                )
            )
        deduped: list[MediaAsset] = []
        for item in batch:
            if item.asset_key in seen_keys or item.asset_key in used_ids:
                continue
            if is_off_topic_video_clip(f"{item.title} {item.tags} {item.page_url}", query=query):
                continue
            seen_keys.add(item.asset_key)
            deduped.append(item)
            if len(deduped) >= per_query_cap:
                break
        if deduped:
            buckets.append((query, deduped))
            total_found += len(deduped)

    # Prefer native orientation, pure wilderness, HD, and strong semantic overlap first, then interleave round-robin
    def asset_priority(a: MediaAsset, q: str) -> tuple[int, int, int, int, float]:
        orient_ok = 0 if ((orientation == "portrait" and a.is_portrait) or (orientation == "landscape" and not a.is_portrait)) else 1
        meta_blob = f"{a.title} {a.tags} {a.page_url}"
        wilderness_pen = video_wilderness_penalty(meta_blob, query=q)
        hd_ok = 0 if max(a.width, a.height) >= 1280 else 1
        sem_score = clip_semantic_relevance_score(meta_blob, q)
        return (orient_ok, wilderness_pen, hd_ok, -sem_score, -min(30.0, a.duration))

    sorted_buckets: list[list[MediaAsset]] = []
    for q, bucket in buckets:
        bucket.sort(key=lambda a, qq=q: asset_priority(a, qq))
        sorted_buckets.append(bucket)

    pool: list[MediaAsset] = []
    max_depth = max((len(b) for b in sorted_buckets), default=0)
    for depth in range(max_depth):
        for bucket in sorted_buckets:
            if depth < len(bucket):
                pool.append(bucket[depth])

    clips_dir = work_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    for idx, candidate in enumerate(pool):
        if len(selected) >= target_clips:
            break
        ext = ".webm" if candidate.download_url.lower().endswith(".webm") else ".mp4"
        dest = clips_dir / f"clip_{idx:03d}_{candidate.asset_key}{ext}"
        if download_asset(candidate, dest, session=session):
            selected.append(candidate)
            print(
                f"[MEDIA] Ready ({len(selected)}/{target_clips}): {candidate.provider} {candidate.asset_id} "
                f"({candidate.width}x{candidate.height}, {candidate.duration:.1f}s)",
                flush=True,
            )

    return selected
