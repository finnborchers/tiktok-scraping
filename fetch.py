# fetch.py
# pip install playwright yt-dlp requests
# playwright install chromium   # (or: playwright install chrome)

import asyncio
import json
import logging
import math
import random
import re
import time as _time
from pathlib import Path
from typing import Any, Dict, List

from playwright.async_api import async_playwright, Page
from download import download_post, DEFAULT_UA          # downloader -> video.mp4 / info.json / thumbnail.jpg
from comments import fetch_comments as fetch_comments   # importable comments.py

#lgbt, #lgbtq, #inclusion, #diversity, #genderidentity, #lgbtqawareness, #sexualidentity, #lgbtmentalhealth, #transmentalhealth, #representationmatters, #loveislove

# ---------------- CONFIG ----------------
HASHTAGS = ["inclusion"]                  # hashtags to crawl (without #)
HASHTAG_LIMITS = {"inclusion": 180}       # per-hashtag discovery+processing target {"lgbt": 180} ; falls back to DEFAULT_POST_LIMIT
DEFAULT_POST_LIMIT = 180

PROFILE_DIR = "user-data"             # persistent browser profile
DATA_DIR = Path("data")

# start 09:28, end: 10:09 -> xx min -> 15 seconds / post
# pacing (intentionally slow, adjust as you like)
PAUSE_AFTER_HASHTAG_LOAD = (20, 30)
PAUSE_AFTER_OPEN_POST   = (1, 2)
PAUSE_BETWEEN_POSTS     = (2, 3)
PAUSE_BETWEEN_SCROLLS   = (15, 30)

PROGRESS_TICK = 0.5

# ---------------- helpers ----------------

def setup_logger():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")

def attach_hashtag_file_logger(tag_dir: Path) -> logging.Handler:
    """
    Attach a file logger that writes to data/<tag>/crawl.log.
    Returns the handler so we can remove/close it afterwards.
    """
    tag_dir.mkdir(parents=True, exist_ok=True)
    log_path = tag_dir / "crawl.log"
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s  %(levelname)s  %(message)s"))
    logging.getLogger().addHandler(handler)
    logging.info("File logging attached: %s", log_path)
    return handler

async def _progress_sleep(total_sec: float, label: str, tick: float = 0.5):
    """Compact progress indicator in a single console line (no log spam)."""
    start = _time.time()
    bar_len = 24
    while True:
        elapsed = _time.time() - start
        if elapsed >= total_sec:
            break
        pct = min(1.0, elapsed / total_sec)
        filled = math.floor(bar_len * pct)
        bar = "█" * filled + "…" * (bar_len - filled)
        print(f"\r⏳ {label}: [{bar}] {elapsed:4.1f}/{total_sec:.1f}s", end="", flush=True)
        await asyncio.sleep(tick)
    print("\r" + " " * (bar_len + 40) + "\r", end="", flush=True)
    logging.info("Pause %.2fs: %s", total_sec, label)

async def human_pause(reason: str, lo: float, hi: float):
    delay = round(random.uniform(lo, hi), 2)
    await _progress_sleep(delay, reason, tick=PROGRESS_TICK)

def load_posts_store(posts_file: Path) -> Dict[str, Dict[str, Any]]:
    if posts_file.exists():
        try:
            arr = json.loads(posts_file.read_text(encoding="utf-8"))
            if isinstance(arr, list):
                # keep insertion order by reconstructing in the same order
                return {p["id"]: p for p in arr}
        except Exception:
            logging.warning("Could not read %s – starting with an empty store.", posts_file)
    return {}

def write_posts_store(posts_file: Path, store: Dict[str, Dict[str, Any]]):
    posts_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = posts_file.with_suffix(".tmp")
    data = json.dumps(list(store.values()), ensure_ascii=False, indent=2)
    for _ in range(3):  # tiny retry for rare IO hiccups
        try:
            tmp.write_text(data, encoding="utf-8")
            tmp.replace(posts_file)
            break
        except Exception:
            _time.sleep(0.2)
    logging.info("posts.json updated (%d entries).", len(store))

def post_folder_for(tag_dir: Path, post_id: str) -> Path:
    return tag_dir / "posts" / post_id

def has_video(post_dir: Path) -> bool:
    return (post_dir / "video.mp4").exists()

def has_comments_file(post_dir: Path) -> bool:
    p = post_dir / "comments.json"
    return p.exists() and p.stat().st_size > 0

# Example DE layout in description meta:
#   "<likes> Likes,<comments> Kommentare.TikTok-Video von ...: „<caption>“."
LIKES_COMMENTS_RE = re.compile(
    r'^\s*(?P<likes>[\d\.\,]+(?:[KMBkmb])?)\s+Likes,\s*'
    r'(?P<comments>[\d\.\,]+(?:[KMBkmb])?)\s+Kommentare\.\s*(?P<rest>.*)$',
    re.DOTALL
)

def parse_stats_and_caption(raw: str) -> Dict[str, str]:
    """
    Extract likes/comments (as strings) and a clean caption from the description text.
    Returns: {"likes": "...", "comments": "...", "caption": "..."}.
    Falls back gracefully if the expected pattern isn't present.
    """
    likes = comments = ""
    caption_text = (raw or "").strip()

    m = LIKES_COMMENTS_RE.match(caption_text)
    if m:
        likes = m.group("likes").strip()
        comments = m.group("comments").strip()
        rest = m.group("rest").strip()

        # Prefer quoted caption („...“) or fallback to text after a colon
        m_quote = re.search(r'„(.*?)“', rest, flags=re.DOTALL)
        if not m_quote:
            m_quote = re.search(r':\s*"(.*?)"', rest, flags=re.DOTALL)
        if m_quote:
            caption_text = re.sub(r'\s+', ' ', m_quote.group(1).strip())
        else:
            caption_text = re.sub(r'\s+', ' ', rest)

    return {"likes": likes, "comments": comments, "caption": caption_text}

def entry_complete(entry: Dict[str, Any], tag_dir: Path) -> bool:
    """
    A post is considered complete when:
      - caption present
      - likes (string) field exists
      - comments (string) field exists
      - video.mp4 exists
      - comments.json exists and non-empty
    """
    pid = entry.get("id")
    if not pid:
        return False
    pdir = post_folder_for(tag_dir, pid)
    have_caption = bool(entry.get("caption"))
    have_likes = entry.get("likes") is not None
    have_comments_count = entry.get("comments") is not None
    have_video = has_video(pdir)
    have_comments = has_comments_file(pdir)
    return have_caption and have_likes and have_comments_count and have_video and have_comments

# ---------------- caption extraction ----------------

async def extract_caption_from_page(page: Page) -> str:
    # Try meta first
    try:
        meta = await page.locator('meta[name="description"]').get_attribute("content")
        if meta:
            return meta.strip()
    except Exception:
        pass
    try:
        og = await page.locator('meta[property="og:description"]').get_attribute("content")
        if og:
            return og.strip()
    except Exception:
        pass
    # Visible fallbacks
    for sel in ['[data-e2e="video-desc"]', '[data-e2e="browse-video-desc"]', "figcaption", "h1", "div[title]"]:
        try:
            el = page.locator(sel).first
            await el.wait_for(timeout=2000)
            text = await el.inner_text()
            if text.strip():
                return re.sub(r"\s+", " ", text.strip())
        except Exception:
            continue
    return ""

# ---------------- per-hashtag routine ----------------

async def scrape_hashtag(p, hashtag: str):
    """
    Two-phase crawl:
      Phase 1 (Discovery on tag page): collect up to `limit` unique post URLs/IDs and
        write entries into posts.json incrementally (caption/likes/comments empty for now).
      Phase 2 (Processing): iterate the discovered IDs in order and, for each, extract
        caption+stats, download video, fetch comments. No further discovery in this phase.
    """
    tag = hashtag.lower()
    tag_dir = DATA_DIR / tag
    posts_file = tag_dir / "posts.json"
    store = load_posts_store(posts_file)

    # attach per-hashtag file logger
    file_handler = attach_hashtag_file_logger(tag_dir)

    ctx = None
    try:
        limit = int(HASHTAG_LIMITS.get(tag, DEFAULT_POST_LIMIT))
        logging.info("=== Start #%s (limit: %d) ===", tag, limit)

        # Browser (persistent profile)
        try:
            ctx = await p.chromium.launch_persistent_context(
                PROFILE_DIR, channel="chrome", headless=False,
                viewport={"width": 1366, "height": 900}, locale="de-DE"
            )
            logging.info("Chrome started (persistent profile).")
        except Exception:
            ctx = await p.chromium.launch_persistent_context(
                PROFILE_DIR, headless=False,
                viewport={"width": 1366, "height": 900}, locale="de-DE"
            )
            logging.info("Chromium started (persistent profile).")

        page = ctx.pages[0] if ctx.pages else await ctx.new_page()

        # ---------------- Phase 1: Discovery (stay on the hashtag page) ----------------
        seed_url = f"https://www.tiktok.com/tag/{tag}"
        await page.goto(seed_url, wait_until="domcontentloaded", timeout=60000)
        await human_pause("after DOMContentLoaded", *PAUSE_AFTER_HASHTAG_LOAD)

        discovered_ids: List[str] = [pid for pid in store.keys()]
        discovered_set = set(discovered_ids)

        no_new_after_n_scrolls = 0
        MAX_EMPTY_SCROLLS = 8

        async def collect_from_feed():
            nonlocal discovered_ids, discovered_set
            anchors = await page.locator('a[href*="/video/"]').all()
            new_count = 0
            for a in anchors:
                href = await a.get_attribute("href")
                if not href:
                    continue
                if href.startswith("/"):
                    href = "https://www.tiktok.com" + href
                m = re.search(r"/@([^/]+)/video/(\d+)", href)
                if not m:
                    continue
                user = m.group(1)
                pid  = m.group(2)
                if pid in discovered_set:
                    continue

                if pid not in store:
                    store[pid] = {"id": pid, "user": user, "url": href, "hashtag": tag, "caption": ""}
                else:
                    e = store[pid]
                    e.setdefault("user", user)
                    e.setdefault("url", href)
                    e.setdefault("hashtag", tag)
                    e.setdefault("caption", "")

                discovered_ids.append(pid)
                discovered_set.add(pid)
                new_count += 1

                if new_count % 10 == 0:
                    write_posts_store(posts_file, store)

                if len(discovered_ids) >= limit:
                    break

            if new_count:
                write_posts_store(posts_file, store)
            logging.info("Discovery: queue has %d IDs (new this pass: %d).", len(discovered_ids), new_count)
            return new_count

        if len(discovered_ids) < limit:
            await collect_from_feed()

        while len(discovered_ids) < limit:
            await page.mouse.wheel(0, 1600)
            await human_pause("after scroll (discovery)", *PAUSE_BETWEEN_SCROLLS)
            new_items = await collect_from_feed()
            if new_items == 0:
                no_new_after_n_scrolls += 1
            else:
                no_new_after_n_scrolls = 0
            if no_new_after_n_scrolls >= MAX_EMPTY_SCROLLS:
                logging.info("Discovery: no new items after %d scrolls — stopping discovery.", MAX_EMPTY_SCROLLS)
                break

        if len(discovered_ids) > limit:
            discovered_ids = discovered_ids[:limit]
        logging.info("Discovery finished for #%s: %d IDs collected.", tag, len(discovered_ids))

        # ---------------- Phase 2: Processing ----------------
        processed = 0
        for idx, pid in enumerate(discovered_ids, 1):
            entry = store.get(pid)
            if not entry:
                logging.info("[%s] Missing entry in store, skipping.", pid)
                continue

            pdir = post_folder_for(tag_dir, pid)
            url = entry.get("url") or f"https://www.tiktok.com/@{entry.get('user','')}/video/{pid}"

            if entry_complete(entry, tag_dir):
                logging.info("[%s] Skip — already complete (caption+likes+comments count+video+comments.json).", pid)
                continue

            logging.info("[%s] Processing post %d/%d", pid, idx, len(discovered_ids))

            if not entry.get("caption") or entry.get("likes") is None or entry.get("comments") is None:
                try:
                    await page.goto(url, wait_until="domcontentloaded", timeout=60000)
                    await human_pause("after opening post for caption", *PAUSE_AFTER_OPEN_POST)
                    raw_cap = await extract_caption_from_page(page)
                    parsed = parse_stats_and_caption(raw_cap or "")
                    entry["caption"]  = parsed["caption"]
                    entry["likes"]    = parsed["likes"]
                    entry["comments"] = parsed["comments"]
                    write_posts_store(posts_file, store)
                except Exception as e:
                    logging.warning("[%s] Caption error: %s", pid, e)

            if not has_video(pdir):
                logging.info("[%s] 🎬 Video…", pid)
                res = download_post(url, tag_dir / "posts", user_agent=DEFAULT_UA, force=False)
                entry["post_folder"] = res.get("folder")
                entry["video_status"] = res.get("status")
                write_posts_store(posts_file, store)
                logging.info("[%s] 🎬 Video: %s", pid, entry.get("video_status", "unknown"))

            if not has_comments_file(pdir):
                logging.info("[%s] 💬 Comments…", pid)
                out_json = pdir / "comments.json"
                try:
                    result = fetch_comments(url, out_json, user_agent=DEFAULT_UA, force=False)
                    entry["comments_status"] = result.get("status")
                    write_posts_store(posts_file, store)
                except Exception as e:
                    logging.warning("[%s] Comments error: %s", pid, e)
                logging.info("[%s] 💬 Comments: %s (%s)", pid, entry.get("comments_status", "unknown"), out_json)

            processed += 1
            await human_pause("after full post", *PAUSE_BETWEEN_POSTS)
            if processed >= limit:
                logging.info("Processing limit reached (%d) for #%s.", limit, tag)
                break

        await human_pause("closing browser", 3, 6)
        logging.info("Hashtag finished: #%s", hashtag)

    finally:
        # close browser (if opened)
        try:
            if ctx:
                await ctx.close()
        except Exception:
            pass
        # detach per-hashtag file logger at the very end
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()

# ---------------- main ----------------

async def main():
    setup_logger()
    DATA_DIR.mkdir(exist_ok=True)
    async with async_playwright() as p:
        for tag in HASHTAGS:
            await scrape_hashtag(p, tag)
    logging.info("All done.")

if __name__ == "__main__":
    asyncio.run(main())