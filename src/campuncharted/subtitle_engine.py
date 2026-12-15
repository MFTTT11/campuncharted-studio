"""Karaoke ASS caption engine for viral Shorts, chapter lower-thirds for Documentaries, and SRT writer."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Iterable

from .audio_engine import BeatAudio, WordTiming
from .config import DOC_HEIGHT, DOC_WIDTH, SHORTS_HEIGHT, SHORTS_WIDTH

# Bundled SIL OFL brand display fonts in assets/fonts/ (checked FIRST before system fallbacks)
CUSTOM_FONT_FILENAMES = (
    "Montserrat-ExtraBold.ttf",
    "Montserrat-Bold.ttf",
    "Inter-ExtraBold.ttf",
    "Inter-Bold.ttf",
)

CUSTOM_FONT_FAMILY_MAP = {
    "montserrat-extrabold": "Montserrat ExtraBold",
    "montserrat-bold": "Montserrat",
    "inter-extrabold": "Inter ExtraBold",
    "inter-bold": "Inter",
}

# Candidate bold font files across Linux (Debian/Ubuntu/GitHub Actions), macOS, and Windows
BOLD_FONT_PATHS = (
    "/usr/share/fonts/truetype/montserrat/Montserrat-ExtraBold.ttf",
    "/usr/share/fonts/truetype/montserrat/Montserrat-Bold.ttf",
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Black.ttf",
    "/usr/share/fonts/truetype/roboto/unhinted/RobotoTTF/Roboto-Bold.ttf",
    "/usr/share/fonts/truetype/roboto/Roboto-Black.ttf",
    "/usr/share/fonts/truetype/roboto/Roboto-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)

PREFERRED_ASS_FAMILIES = ("Montserrat ExtraBold", "Montserrat", "Roboto", "DejaVu Sans", "Liberation Sans", "Noto Sans", "Arial")


def _has_font_files(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    return any(p.is_file() and p.suffix.lower() in {".ttf", ".otf"} for p in directory.iterdir())


def detect_custom_fonts_dir(repo_root: Path | None = None) -> Path | None:
    """Locate the bundled assets/fonts directory if it contains at least one TTF/OTF font."""
    candidates: list[Path] = []
    if repo_root is not None:
        candidates.append(Path(repo_root) / "assets" / "fonts")
    candidates.append(Path(__file__).resolve().parents[2] / "assets" / "fonts")
    candidates.append(Path.cwd() / "assets" / "fonts")
    seen: set[Path] = set()
    for folder in candidates:
        resolved = folder.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if _has_font_files(resolved):
            return resolved
    return None


def detect_bold_font_path(*, fonts_dir: Path | None = None) -> Path | None:
    """Return the bundled SIL OFL brand display font first, falling back to sharp OS bold fonts."""
    custom_dir = Path(fonts_dir) if fonts_dir is not None else detect_custom_fonts_dir()
    if custom_dir is not None and custom_dir.is_dir():
        for fname in CUSTOM_FONT_FILENAMES:
            candidate = custom_dir / fname
            if candidate.is_file():
                return candidate
        for candidate in sorted(custom_dir.iterdir()):
            if candidate.is_file() and candidate.suffix.lower() in {".ttf", ".otf"}:
                return candidate
    for candidate in BOLD_FONT_PATHS:
        path = Path(candidate)
        if path.is_file():
            return path
    return None


def detect_ass_font_family(*, fonts_dir: Path | None = None) -> str:
    """Detect the bundled brand font family for libass (via fontsdir), falling back cleanly to OS fonts."""
    custom_dir = Path(fonts_dir) if fonts_dir is not None else detect_custom_fonts_dir()
    if custom_dir is not None and custom_dir.is_dir():
        for fname in CUSTOM_FONT_FILENAMES:
            fpath = custom_dir / fname
            if fpath.is_file():
                mapped = CUSTOM_FONT_FAMILY_MAP.get(fpath.stem.lower())
                if mapped:
                    return mapped
        # Fallback for any custom TTF/OTF placed in assets/fonts/
        for fpath in sorted(custom_dir.iterdir()):
            if fpath.is_file() and fpath.suffix.lower() in {".ttf", ".otf"}:
                mapped = CUSTOM_FONT_FAMILY_MAP.get(fpath.stem.lower())
                if mapped:
                    return mapped
                return fpath.stem.replace("-", " ").replace("_", " ").strip()

    try:
        proc = subprocess.run(
            ["fc-list", ":", "family"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            installed = {
                line.strip().split(",")[0].casefold(): line.strip().split(",")[0]
                for line in proc.stdout.splitlines()
                if line.strip()
            }
            for pref in PREFERRED_ASS_FAMILIES:
                if pref.casefold() in installed:
                    return installed[pref.casefold()]
    except (OSError, subprocess.SubprocessError):
        pass
    path = detect_bold_font_path(fonts_dir=fonts_dir)
    if path:
        low = path.name.lower()
        if "montserrat-extrabold" in low:
            return "Montserrat ExtraBold"
        if "montserrat" in low:
            return "Montserrat"
        if "roboto" in low:
            return "Roboto"
        if "dejavu" in low:
            return "DejaVu Sans"
        if "liberation" in low:
            return "Liberation Sans"
    return "DejaVu Sans"


def escape_ass_text(text: str) -> str:
    """Escape special ASS override tokens while preserving clean readable punctuation."""
    cleaned = " ".join(str(text or "").split())
    return cleaned.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def format_ass_time(seconds: float) -> str:
    """Format seconds as ASS timestamp H:MM:SS.cc (centiseconds)."""
    total_cs = max(0, int(round(float(seconds) * 100.0)))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def format_srt_time(seconds: float) -> str:
    """Format seconds as SRT timestamp HH:MM:SS,mmm."""
    total_ms = max(0, int(round(float(seconds) * 1000.0)))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def group_words_into_bursts(words: list[WordTiming], *, max_words: int = 3, max_chars: int = 19) -> list[list[WordTiming]]:
    """Chunk word timings into crisp 2-3 word bursts optimized for fast vertical-video reading."""
    bursts: list[list[WordTiming]] = []
    current: list[WordTiming] = []
    current_len = 0

    for item in words:
        token = item.word.strip()
        if not token:
            continue
        projected = current_len + len(token) + (1 if current else 0)
        if current and (len(current) >= max_words or projected > max_chars):
            bursts.append(current)
            current = []
            current_len = 0

        current.append(item)
        current_len += len(token) + (1 if len(current) > 1 else 0)

        # Break cleanly right after major sentence/clause punctuation
        if token[-1] in ".!?;:" or (token[-1] == "," and len(current) >= 2):
            bursts.append(current)
            current = []
            current_len = 0

    if current:
        # Avoid orphan single short word at the end if previous burst has room
        if len(current) == 1 and bursts and len(bursts[-1]) < max_words + 1 and len(current[0].word) <= 6:
            bursts[-1].extend(current)
        else:
            bursts.append(current)
    return bursts


ALERT_KEYWORDS = frozenset(
    {
        "NEVER",
        "STOP",
        "DEADLY",
        "FATAL",
        "KILL",
        "KILLS",
        "KILLED",
        "FREEZE",
        "FREEZES",
        "FROZEN",
        "EXPLODE",
        "EXPLODES",
        "SHRAPNEL",
        "TRAP",
        "DANGER",
        "DANGEROUS",
        "TOXIC",
        "MISTAKE",
        "WRONG",
        "WORST",
        "FLOOD",
        "FLOODS",
        "LIGHTNING",
        "HYPOTHERMIA",
        "CARBON",
        "MONOXIDE",
        "WARNING",
        "INSTANTLY",
        "USELESS",
        "BURNS",
        "FIRE",
        "SURVIVE",
        "DESTROY",
        "DESTROYS",
        "FAIL",
        "FAILS",
        "FAILING",
        "CRACK",
        "CRACKS",
        "SHATTER",
        "FORBIDDEN",
        "BANNED",
    }
)


def _is_alert_token(word: str) -> bool:
    cleaned = re.sub(r"[^A-Za-z0-9%$]", "", str(word or "")).upper()
    if not cleaned:
        return False
    if cleaned in ALERT_KEYWORDS:
        return True
    return any(ch.isdigit() for ch in cleaned)


def is_danger_hook(text: str) -> bool:
    """Return True if a Short hook/banner carries alert/danger urgency (matches coral-red thumbnail accent)."""
    tokens = re.findall(r"[A-Za-z]+", str(text or "").upper())
    return any(tok in ALERT_KEYWORDS for tok in tokens)


def generate_shorts_karaoke_ass(
    beats: list[BeatAudio],
    out_ass: Path,
    *,
    pill_label: str = "",
    hook_banner: str = "",
    width: int = SHORTS_WIDTH,
    height: int = SHORTS_HEIGHT,
) -> Path:
    """Generate high-retention 1-2 word karaoke ASS captions + clean non-overlapping opening hook banner."""
    out_ass.parent.mkdir(parents=True, exist_ok=True)
    font_family = detect_ass_font_family()
    hook_primary = "&H003B4DFF" if is_danger_hook(hook_banner) else "&H003BD4FF"

    # ASS colors use &HAABBGGRR format:
    # Pure white: &H00FFFFFF, Viral gold (#FFD43B): &H003BD4FF, Alert coral-red (#FF4D3B): &H003B4DFF, Outline: &H000A0A0A
    # 2026 YouTube Shorts mobile safe zone: MarginV=625 keeps captions cleanly above channel bar, description & action icons
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Karaoke,{font_family},92,&H00FFFFFF,&H003BD4FF,&H000A0A0A,&H96000000,-1,0,0,0,100,100,1,0,1,7,3,2,64,64,625,1
Style: TopPill,{font_family},34,&H003BD4FF,&H00FFFFFF,&H55101418,&H00000000,-1,0,0,0,100,100,2,0,3,14,0,8,60,60,185,1
Style: HookBanner,{font_family},96,{hook_primary},&H00FFFFFF,&H00080A0F,&HA0000000,-1,0,0,0,100,100,2,0,1,9,4,8,56,56,300,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []

    if hook_banner.strip():
        # Clean, single-focus 0.0-1.35s scroll-stopper (zero competing TopPill clutter at t=0!)
        hook_words = hook_banner.strip().upper().split()[:3]
        clean_hook = escape_ass_text(" ".join(hook_words)[:18])
        events.append(
            f"Dialogue: 2,{format_ass_time(0.0)},{format_ass_time(1.35)},HookBanner,,0,0,0,,"
            f"{{\\fscx86\\fscy86\\t(0,95,\\fscx106\\fscy106)\\t(95,165,\\fscx100\\fscy100)\\fad(0,160)}}{clean_hook}"
        )
        # If pill_label carries a numbered series identity (e.g. RULE #06, TRAP #03, HACK #04, WILD #02) or FULL DOC,
        # display it softly AFTER HookBanner clears so the screen stays clean while building series recognition!
        pill_upper = pill_label.strip().upper()
        if pill_upper and ("#" in pill_upper or pill_upper.startswith("FULL DOC")):
            clean_pill = escape_ass_text(pill_upper[:24])
            events.append(
                f"Dialogue: 1,{format_ass_time(1.40)},{format_ass_time(3.60)},TopPill,,0,0,0,,"
                f"{{\\fad(140,260)}}{clean_pill}"
            )
    elif pill_label.strip():
        clean_pill = escape_ass_text(pill_label.strip().upper()[:26])
        events.append(
            f"Dialogue: 1,{format_ass_time(0.0)},{format_ass_time(2.20)},TopPill,,0,0,0,,"
            f"{{\\fad(120,240)}}{clean_pill}"
        )

    all_bursts: list[list[WordTiming]] = []
    for beat in beats:
        if beat.words:
            all_bursts.extend(group_words_into_bursts(beat.words, max_words=2, max_chars=14))

    pop_anim = r"\t(0,65,\fscx110\fscy110)\t(65,130,\fscx100\fscy100)"
    for b_idx, burst in enumerate(all_bursts):
        next_burst_start = all_bursts[b_idx + 1][0].start if b_idx + 1 < len(all_bursts) else None
        for w_idx, word_obj in enumerate(burst):
            ev_start = max(0.0, word_obj.start)
            if w_idx + 1 < len(burst):
                ev_end = max(ev_start + 0.05, burst[w_idx + 1].start)
            else:
                ev_end = max(ev_start + 0.08, word_obj.end + 0.04)
                if next_burst_start is not None:
                    ev_end = min(ev_end, max(ev_start + 0.05, next_burst_start - 0.01))

            styled_tokens: list[str] = []
            for j, token_obj in enumerate(burst):
                txt = escape_ass_text(token_obj.word.upper())
                if j == w_idx:
                    if _is_alert_token(token_obj.word):
                        # Highlight danger/number power words in high-contrast coral-red with kinetic pop-in
                        styled_tokens.append(
                            f"{{\\c&H003B4DFF&{pop_anim}}}{txt}{{\\c&H00FFFFFF&\\fscx100\\fscy100}}"
                        )
                    else:
                        # Highlight actively spoken word in vibrant viral gold with smooth kinetic pop-in
                        styled_tokens.append(
                            f"{{\\c&H003BD4FF&{pop_anim}}}{txt}{{\\c&H00FFFFFF&\\fscx100\\fscy100}}"
                        )
                else:
                    styled_tokens.append(txt)

            line_text = " ".join(styled_tokens)
            events.append(
                f"Dialogue: 0,{format_ass_time(ev_start)},{format_ass_time(ev_end)},Karaoke,,0,0,0,,{line_text}"
            )

    out_ass.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return out_ass


def _ass_rounded_rect_path(width: int, height: int, radius: int) -> str:
    """Return an ASS vector drawing path for a clean rounded rectangle."""
    w = max(8, int(width))
    h = max(8, int(height))
    r = max(0, min(int(radius), w // 3, h // 3))
    if r <= 0:
        return f"m 0 0 l {w} 0 l {w} {h} l 0 {h}"
    return (
        f"m {r} 0 l {w - r} 0 "
        f"b {w} 0 {w} 0 {w} {r} l {w} {h - r} "
        f"b {w} {h} {w} {h} {w - r} {h} l {r} {h} "
        f"b 0 {h} 0 {h} 0 {h - r} l 0 {r} "
        f"b 0 0 0 0 {r} 0"
    )


def generate_documentary_chapters_ass(
    chapters: list[tuple[float, float, int, str]],
    out_ass: Path,
    *,
    width: int = DOC_WIDTH,
    height: int = DOC_HEIGHT,
) -> Path:
    """Generate modern editorial lower-third chapter cards (left gold stripe + translucent dark glass + left slide-in).

    Each tuple in `chapters` is (start_sec, duration_sec, chapter_number, chapter_title).
    """
    out_ass.parent.mkdir(parents=True, exist_ok=True)
    font_family = detect_ass_font_family()
    scale = max(0.35, float(width) / 1920.0)
    kicker_size = max(14, int(round(24 * scale)))
    title_size = max(24, int(round(48 * scale)))
    bar_w = max(6, int(round(10 * scale)))
    pad_x = max(14, int(round(28 * scale)))
    pad_y = max(12, int(round(22 * scale)))
    card_h = max(68, int(round(126 * scale)))
    corner_r = max(4, int(round(10 * scale)))
    target_x = max(28, int(round(84 * scale)))
    slide_px = max(48, int(round(120 * scale)))
    start_x = max(0, target_x - slide_px)
    card_y = max(24, int(height) - max(42, int(round(88 * scale))) - card_h)
    kicker_y = card_y + pad_y
    title_y = card_y + pad_y + int(round(kicker_size * 1.42))

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: ChapterCardBg,{font_family},20,&H3814100B,&H00000000,&HC4FFFFFF,&H00000000,0,0,0,0,100,100,0,0,1,1,0,7,0,0,0,1
Style: ChapterAccentBar,{font_family},20,&H003BD4FF,&H00000000,&H003BD4FF,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
Style: ChapterKicker,{font_family},{kicker_size},&H003BD4FF,&H00FFFFFF,&H00080A0C,&H80000000,-1,0,0,0,100,100,4,0,1,2,1,7,0,0,0,1
Style: ChapterTitle,{font_family},{title_size},&H00FFFFFF,&H003BD4FF,&H00080A0C,&H90000000,-1,0,0,0,100,100,1,0,1,3,2,7,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    for start_sec, dur_sec, num, title in chapters:
        lead_delay = 3.6 if (num == 1 and dur_sec >= 15.0) else 0.35
        show_start = max(0.0, start_sec + lead_delay)
        show_end = min(start_sec + max(2.5, dur_sec - 0.5), show_start + 4.4)
        if show_end <= show_start + 0.5:
            continue
        kicker = f"CHAPTER {num:02d}"
        clean_title = escape_ass_text(title.strip())
        # Dynamic width tailored to mixed-case Montserrat title length so glass card hugs the headline cleanly
        est_title_w = int(round(max(len(clean_title), len(kicker) + 2) * title_size * 0.56))
        card_w = min(
            int(round(width * 0.72)),
            max(int(round(width * 0.28)), bar_w + (pad_x * 2) + est_title_w),
        )
        t_start = format_ass_time(show_start)
        t_end = format_ass_time(show_end)

        bg_shape = _ass_rounded_rect_path(card_w, card_h, corner_r)
        bar_shape = f"m 0 0 l {bar_w} 0 l {bar_w} {card_h} l 0 {card_h}"
        text_x0 = start_x + bar_w + pad_x
        text_x1 = target_x + bar_w + pad_x

        # Layer 0: translucent obsidian dark-glass backing panel sliding smoothly from left
        events.append(
            f"Dialogue: 0,{t_start},{t_end},ChapterCardBg,,0,0,0,,"
            f"{{\\an7\\p1\\1c&H0014100B&\\1a&H34&\\3c&H00FFFFFF&\\3a&HC8&\\bord1\\shad0"
            f"\\move({start_x},{card_y},{target_x},{card_y},0,360)\\fad(280,420)}}{bg_shape}{{\\p0}}"
        )
        # Layer 1: crisp NatGeo gold vertical left accent stripe
        events.append(
            f"Dialogue: 1,{t_start},{t_end},ChapterAccentBar,,0,0,0,,"
            f"{{\\an7\\p1\\1c&H003BD4FF&\\1a&H00&\\bord0\\shad0"
            f"\\move({start_x},{card_y},{target_x},{card_y},0,360)\\fad(280,420)}}{bar_shape}{{\\p0}}"
        )
        # Layer 2: editorial kicker & bold chapter headline sliding together inside the panel
        events.append(
            f"Dialogue: 2,{t_start},{t_end},ChapterKicker,,0,0,0,,"
            f"{{\\an7\\move({text_x0},{kicker_y},{text_x1},{kicker_y},0,360)\\fad(280,420)}}{kicker}"
        )
        events.append(
            f"Dialogue: 2,{t_start},{t_end},ChapterTitle,,0,0,0,,"
            f"{{\\an7\\move({text_x0},{title_y},{text_x1},{title_y},0,360)\\fad(280,420)}}{clean_title}"
        )

    out_ass.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return out_ass


def beats_to_srt_cues(beats: list[BeatAudio], *, max_words_per_cue: int = 12) -> list[tuple[float, float, str]]:
    """Build clean sentence/clause-level SRT cues from BeatAudio timelines for YouTube CC."""
    cues: list[tuple[float, float, str]] = []
    for beat in beats:
        if beat.words and len(beat.words) > max_words_per_cue:
            # Split long documentary chapter narrations cleanly into natural subtitle cues
            chunks = group_words_into_bursts(beat.words, max_words=max_words_per_cue, max_chars=74)
            for chunk in chunks:
                text = " ".join(w.word for w in chunk).strip()
                if text:
                    cues.append((chunk[0].start, max(chunk[0].start + 0.4, chunk[-1].end), text))
        else:
            text = " ".join(re.split(r"\s+", beat.text)).strip()
            if text:
                cues.append((beat.start, max(beat.start + 0.4, beat.start + beat.duration), text))
    return cues


def write_srt(cues: Iterable[tuple[float, float, str]], out_srt: Path) -> Path:
    """Write standard UTF-8 SubRip (.srt) caption file."""
    out_srt.parent.mkdir(parents=True, exist_ok=True)
    blocks: list[str] = []
    for idx, (start, end, text) in enumerate(cues, start=1):
        clean = " ".join(str(text or "").split()).strip()
        if not clean:
            continue
        blocks.append(f"{idx}\n{format_srt_time(start)} --> {format_srt_time(max(start + 0.25, end))}\n{clean}")
    out_srt.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")
    return out_srt
