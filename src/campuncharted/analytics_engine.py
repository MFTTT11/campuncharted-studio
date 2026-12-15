"""YouTube Analytics feedback loop that measures retention/subs and rebalances series weights."""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Any

from googleapiclient.errors import HttpError

from .config import DEFAULT_SERIES_WEIGHTS, THUMBNAIL_MIN_AGE_HOURS
from .state_store import StateStore


def _parse_iso_duration_seconds(raw: str) -> int:
    """Parse ISO-8601 duration (e.g. PT42S, PT11M18S, PT1H2M5S) into total seconds."""
    match = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", str(raw or "").strip())
    if not match:
        return 0
    return int(match.group(1) or 0) * 3600 + int(match.group(2) or 0) * 60 + int(match.group(3) or 0)


def rebalance_series_weights(
    series_metrics: dict[str, dict[str, float]],
    current_weights: dict[str, float] | None = None,
    *,
    min_weight: float = 0.08,
    max_weight: float = 0.45,
) -> dict[str, float]:
    """Softly rebalance series weights based on measured AVP, views, and subscriber gain.

    Pure function so it can be unit-tested thoroughly without API calls.
    """
    base = dict(DEFAULT_SERIES_WEIGHTS)
    if current_weights:
        for k, v in current_weights.items():
            if k in base and isinstance(v, (int, float)) and v > 0:
                base[k] = float(v)

    measured_scores: dict[str, float] = {}
    for series_name, stats in series_metrics.items():
        if series_name not in base:
            continue
        count = int(stats.get("count", 0) or 0)
        if count < 2:
            continue
        avg_views = max(1.0, float(stats.get("avg_views", 0.0)))
        avg_avp = max(10.0, min(150.0, float(stats.get("avg_avp", 50.0))))
        net_subs = float(stats.get("net_subs", 0.0))
        # Reward retention (AVP) strongly, log-scaled views, and positive sub conversion
        score = (avg_avp / 60.0) * math.log10(avg_views + 10.0) * (1.0 + max(-0.25, min(1.0, net_subs * 0.15)))
        measured_scores[series_name] = max(0.1, score)

    if len(measured_scores) < 2:
        total = sum(base.values()) or 1.0
        return {k: round(v / total, 4) for k, v in base.items()}

    # Blend measured distribution gently (30% learning rate) so the channel adapts without oscillating
    score_sum = sum(measured_scores.values())
    measured_share_budget = sum(base[s] for s in measured_scores)
    updated = dict(base)
    for s_name, sc in measured_scores.items():
        target = (sc / score_sum) * measured_share_budget
        updated[s_name] = (0.70 * base[s_name]) + (0.30 * target)

    # Clamp & renormalize iteratively
    for _ in range(4):
        for k in updated:
            updated[k] = max(min_weight, min(max_weight, updated[k]))
        tot = sum(updated.values()) or 1.0
        updated = {k: v / tot for k, v in updated.items()}

    return {k: round(v, 4) for k, v in updated.items()}


def _rows_to_dicts(report: dict[str, Any]) -> list[dict[str, Any]]:
    headers = [h.get("name", "") for h in report.get("columnHeaders", [])]
    rows = report.get("rows") or []
    return [dict(zip(headers, row)) for row in rows]


def _fetch_video_metadata(youtube: Any, video_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Fetch snippet + duration metadata for videos in 50-ID batches (1 quota unit per batch)."""
    meta: dict[str, dict[str, Any]] = {}
    for i in range(0, len(video_ids), 50):
        batch = video_ids[i : i + 50]
        if not batch:
            continue
        try:
            resp = youtube.videos().list(part="snippet,contentDetails", id=",".join(batch)).execute()
            for item in resp.get("items", []):
                vid = str(item.get("id", ""))
                if not vid:
                    continue
                snippet = item.get("snippet", {}) or {}
                dur_sec = _parse_iso_duration_seconds(str((item.get("contentDetails") or {}).get("duration", "")))
                meta[vid] = {
                    "title": str(snippet.get("title", "")),
                    "published_at": str(snippet.get("publishedAt", "")),
                    "duration_sec": dur_sec,
                }
        except HttpError:
            continue
    return meta


def _fetch_video_titles(youtube: Any, video_ids: list[str]) -> dict[str, str]:
    meta = _fetch_video_metadata(youtube, video_ids)
    return {vid: str(row.get("title", "")) for vid, row in meta.items()}


def find_underperforming_videos(
    video_records: list[dict[str, Any]],
    *,
    now_utc: datetime | None = None,
    min_age_hours: float = THUMBNAIL_MIN_AGE_HOURS,
    max_candidates: int = 12,
) -> list[dict[str, Any]]:
    """Identify published videos (>48h old) trailing their format median views for weekly thumbnail refresh."""
    ref_now = now_utc or datetime.now(timezone.utc)
    cutoff = ref_now - timedelta(hours=max(0.0, float(min_age_hours)))

    short_views = [int(v.get("views", 0)) for v in video_records if v.get("format") == "short"]
    doc_views = [int(v.get("views", 0)) for v in video_records if v.get("format") != "short"]
    short_threshold = max(250.0, (median(short_views) * 0.65) if short_views else 300.0)
    doc_threshold = max(120.0, (median(doc_views) * 0.70) if doc_views else 150.0)

    candidates: list[dict[str, Any]] = []
    for row in video_records:
        vid = str(row.get("video_id", "")).strip()
        if not vid:
            continue
        pub_raw = str(row.get("published_at", "")).strip()
        if pub_raw:
            try:
                pub_dt = datetime.fromisoformat(pub_raw.replace("Z", "+00:00"))
                if pub_dt.tzinfo is None:
                    pub_dt = pub_dt.replace(tzinfo=timezone.utc)
                if pub_dt > cutoff:
                    continue
            except ValueError:
                pass

        fmt = str(row.get("format", "short"))
        views = int(row.get("views", 0) or 0)
        threshold = short_threshold if fmt == "short" else doc_threshold
        if views < threshold:
            candidates.append(
                {
                    "video_id": vid,
                    "title": str(row.get("title", vid)),
                    "format": fmt,
                    "series": str(row.get("series", "CAMPUNCHARTED")),
                    "views": views,
                    "avp": float(row.get("avp", 0.0)),
                    "published_at": pub_raw,
                }
            )

    # Prioritize active v2 videos ahead of old LEGACY uploads, then long-form documentaries, then lowest views
    candidates.sort(
        key=lambda r: (
            1 if str(r.get("series", "")).upper() == "LEGACY" else 0,
            0 if r["format"] != "short" else 1,
            r["views"],
        )
    )
    return candidates[: max(1, int(max_candidates))]


def run_analytics_optimization(
    youtube: Any,
    analytics: Any,
    store: StateStore,
    channel_info: dict[str, Any],
    *,
    lookback_days: int = 30,
) -> dict[str, Any]:
    """Query YouTube Analytics (last 30 days), split Shorts vs Documentary AVP, rebalance weights, and flag low-CTR covers."""
    end_date = (datetime.now(timezone.utc) - timedelta(days=2)).date()
    start_date = end_date - timedelta(days=max(7, lookback_days))
    start_s = start_date.isoformat()
    end_s = end_date.isoformat()

    totals_report = (
        analytics.reports()
        .query(
            ids="channel==MINE",
            startDate=start_s,
            endDate=end_s,
            metrics="views,estimatedMinutesWatched,averageViewDuration,averageViewPercentage,subscribersGained,subscribersLost,likes,comments",
        )
        .execute()
    )
    totals_rows = _rows_to_dicts(totals_report)
    totals = totals_rows[0] if totals_rows else {}

    per_video_report = (
        analytics.reports()
        .query(
            ids="channel==MINE",
            startDate=start_s,
            endDate=end_s,
            dimensions="video",
            metrics="views,estimatedMinutesWatched,averageViewDuration,averageViewPercentage,subscribersGained,subscribersLost,likes,comments",
            sort="-views",
            maxResults=50,
        )
        .execute()
    )
    video_rows = _rows_to_dicts(per_video_report)
    video_ids = [str(r.get("video", "")) for r in video_rows if r.get("video")]
    video_meta = _fetch_video_metadata(youtube, video_ids)

    # Map known v2 videos to their series, format, and published timestamp
    topic_history = store.get_topic_history()
    vid_to_history: dict[str, dict[str, Any]] = {
        str(row.get("video_id", "")): row
        for row in topic_history
        if row.get("video_id")
    }
    doc_archive_vids = {
        str(row.get("video_id", ""))
        for row in store.get_documentary_archive().values()
        if isinstance(row, dict) and row.get("video_id")
    }
    comp_archive_vids = {
        str(row.get("video_id", ""))
        for row in store.get_compilation_archive().values()
        if isinstance(row, dict) and row.get("video_id")
    }

    series_agg: dict[str, dict[str, float]] = {}
    fmt_agg: dict[str, dict[str, float]] = {
        "shorts": {"count": 0.0, "views": 0.0, "watch_minutes": 0.0, "avp_sum": 0.0, "avd_sum": 0.0, "net_subs": 0.0},
        "documentary": {"count": 0.0, "views": 0.0, "watch_minutes": 0.0, "avp_sum": 0.0, "avd_sum": 0.0, "net_subs": 0.0},
    }
    all_video_records: list[dict[str, Any]] = []
    top_videos: list[dict[str, Any]] = []

    for row in video_rows:
        vid = str(row.get("video", ""))
        views = float(row.get("views", 0) or 0)
        watch_min = float(row.get("estimatedMinutesWatched", 0) or 0)
        avp = float(row.get("averageViewPercentage", 0) or 0)
        avd = float(row.get("averageViewDuration", 0) or 0)
        net_subs = float(row.get("subscribersGained", 0) or 0) - float(row.get("subscribersLost", 0) or 0)

        hist_row = vid_to_history.get(vid, {})
        meta_row = video_meta.get(vid, {})
        series = str(hist_row.get("series", "") or "")
        title = str(meta_row.get("title", "") or hist_row.get("title", "") or vid)
        published_at = str(meta_row.get("published_at", "") or hist_row.get("created_at", "") or "")

        # Determine format cleanly (topic_history -> archive -> #Shorts tag -> YouTube duration -> AVD heuristic)
        raw_fmt = str(hist_row.get("format", "") or "").strip().lower()
        if raw_fmt in {"short", "documentary", "compilation"}:
            video_fmt = raw_fmt
        elif vid in comp_archive_vids:
            video_fmt = "compilation"
        elif vid in doc_archive_vids:
            video_fmt = "documentary"
        elif "#shorts" in title.lower():
            video_fmt = "short"
        else:
            dur_sec = int(meta_row.get("duration_sec", 0) or 0)
            if dur_sec > 0:
                video_fmt = "short" if dur_sec <= 65 else "documentary"
            else:
                video_fmt = "documentary" if avd >= 65.0 else "short"

        if watch_min <= 0 and views > 0 and avd > 0:
            watch_min = (views * avd) / 60.0

        record = {
            "video_id": vid,
            "title": title,
            "format": video_fmt,
            "series": series or ("DOCUMENTARY" if video_fmt != "short" else "LEGACY"),
            "views": int(views),
            "avp": round(avp, 1),
            "avd": round(avd, 1),
            "watch_hours": round(watch_min / 60.0, 2),
            "net_subs": int(net_subs),
            "published_at": published_at,
        }
        all_video_records.append(record)

        if len(top_videos) < 8:
            top_videos.append(
                {
                    "video_id": vid,
                    "title": title,
                    "format": video_fmt,
                    "series": record["series"],
                    "views": int(views),
                    "avp": round(avp, 1),
                    "avd": round(avd, 1),
                    "net_subs": int(net_subs),
                }
            )

        fmt_key = "shorts" if video_fmt == "short" else "documentary"
        fb = fmt_agg[fmt_key]
        fb["count"] += 1.0
        fb["views"] += views
        fb["watch_minutes"] += watch_min
        fb["avp_sum"] += avp
        fb["avd_sum"] += avd
        fb["net_subs"] += net_subs

        # Rebalance Shorts series weights using ONLY Shorts rows (never mix Documentary AVP into Shorts weights)
        if series and video_fmt == "short":
            bucket = series_agg.setdefault(series, {"count": 0.0, "views": 0.0, "avp_sum": 0.0, "net_subs": 0.0})
            bucket["count"] += 1.0
            bucket["views"] += views
            bucket["avp_sum"] += avp
            bucket["net_subs"] += net_subs

    format_metrics: dict[str, dict[str, Any]] = {}
    for fmt_key, agg in fmt_agg.items():
        cnt = int(agg["count"])
        denom = max(1.0, agg["count"])
        format_metrics[fmt_key] = {
            "count": cnt,
            "views": int(agg["views"]),
            "watch_hours": round(agg["watch_minutes"] / 60.0, 2),
            "avg_views": round(agg["views"] / denom, 1) if cnt else 0.0,
            "avg_avp": round(agg["avp_sum"] / denom, 1) if cnt else 0.0,
            "avg_avd_sec": round(agg["avd_sum"] / denom, 1) if cnt else 0.0,
            "net_subs": int(agg["net_subs"]),
        }

    series_metrics: dict[str, dict[str, float]] = {}
    for s_name, agg in series_agg.items():
        cnt = max(1.0, agg["count"])
        series_metrics[s_name] = {
            "count": int(agg["count"]),
            "avg_views": round(agg["views"] / cnt, 1),
            "avg_avp": round(agg["avp_sum"] / cnt, 1),
            "net_subs": int(agg["net_subs"]),
        }

    existing_insights = store.get_channel_insights()
    new_weights = rebalance_series_weights(series_metrics, existing_insights.get("series_weights"))
    underperforming = find_underperforming_videos(all_video_records)

    avg_avp_all = float(totals.get("averageViewPercentage", 0) or 0)
    total_views_30d = int(totals.get("views", 0) or 0)
    watch_minutes_30d = round(float(totals.get("estimatedMinutesWatched", 0) or 0), 1)
    watch_hours_30d = round(watch_minutes_30d / 60.0, 2)
    net_subs_30d = int(totals.get("subscribersGained", 0) or 0) - int(totals.get("subscribersLost", 0) or 0)

    best_series_note = ""
    if series_metrics:
        best_s = max(series_metrics.items(), key=lambda kv: (kv[1]["avg_avp"], kv[1]["avg_views"]))
        best_series_note = f" Top Shorts series: {best_s[0]} ({best_s[1]['avg_avp']:.0f}% avg AVP, {best_s[1]['avg_views']:.0f} avg views)."

    fmt_split_note = ""
    if format_metrics["shorts"]["count"] or format_metrics["documentary"]["count"]:
        fmt_split_note = (
            f" Split AVP — Shorts: {format_metrics['shorts']['avg_avp']:.1f}% ({format_metrics['shorts']['count']} vids) | "
            f"Documentaries: {format_metrics['documentary']['avg_avp']:.1f}% ({format_metrics['documentary']['count']} vids, "
            f"{format_metrics['documentary']['watch_hours']:.1f}h watch time)."
        )

    guidance = (
        f"Last {lookback_days}d channel performance: {total_views_30d} views, {watch_hours_30d:.1f}h watch time, "
        f"{avg_avp_all:.1f}% blended AVP, {net_subs_30d:+d} net subscribers.{fmt_split_note}{best_series_note} "
        "Keep Shorts ultra-tight (21-27s, 58-78 words), hit with a <=10-word danger/curiosity hook in Beat 1, "
        "deliver a save-worthy survival or gear fix, and end on a seamless loop lead-in with ZERO closing questions."
    )

    existing_trends = [
        str(p).strip()
        for p in (existing_insights.get("live_youtube_trends") or [])
        if str(p).strip()
    ][:4]
    if existing_trends:
        guidance = f"{guidance} Live YouTube trends: {' | '.join(existing_trends[:2])}".strip()

    insights: dict[str, Any] = {
        "period": {"start": start_s, "end": end_s},
        "channel_stats": {
            "subscribers": channel_info.get("subscribers", 0),
            "total_views": channel_info.get("views", 0),
            "video_count": channel_info.get("video_count", 0),
        },
        "rolling_30d": {
            "views": total_views_30d,
            "watch_minutes": watch_minutes_30d,
            "watch_hours": watch_hours_30d,
            "avg_view_duration_sec": round(float(totals.get("averageViewDuration", 0) or 0), 1),
            "avg_view_percentage": round(avg_avp_all, 1),
            "shorts_avg_avp": format_metrics["shorts"]["avg_avp"],
            "documentary_avg_avp": format_metrics["documentary"]["avg_avp"],
            "subscribers_gained": int(totals.get("subscribersGained", 0) or 0),
            "subscribers_lost": int(totals.get("subscribersLost", 0) or 0),
            "net_subscribers": net_subs_30d,
            "likes": int(totals.get("likes", 0) or 0),
            "comments": int(totals.get("comments", 0) or 0),
        },
        "format_metrics": format_metrics,
        "series_metrics": series_metrics,
        "series_weights": new_weights,
        "top_videos": top_videos,
        "underperforming_videos": underperforming,
        "summary_guidance": guidance,
    }
    if existing_trends:
        insights["live_youtube_trends"] = existing_trends
    store.save_channel_insights(insights)
    store.append_analytics_snapshot(
        {
            "date": datetime.now(timezone.utc).date().isoformat(),
            "subscribers": channel_info.get("subscribers", 0),
            "total_views": channel_info.get("views", 0),
            "views_30d": total_views_30d,
            "watch_hours_30d": watch_hours_30d,
            "avp_30d": round(avg_avp_all, 1),
            "shorts_avp_30d": format_metrics["shorts"]["avg_avp"],
            "doc_avp_30d": format_metrics["documentary"]["avg_avp"],
            "net_subs_30d": net_subs_30d,
        }
    )
    return insights
