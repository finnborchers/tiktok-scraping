# download_posts.py
# pip install yt-dlp

import json, logging, random, time
from pathlib import Path
from yt_dlp import YoutubeDL

DEFAULT_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"
)

def setup_logger():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler("download.log", encoding="utf-8")]
    )

def human_pause(reason, lo=2.0, hi=5.0):
    delay = round(random.uniform(lo, hi), 2)
    logging.info("Pause %.2fs: %s", delay, reason)
    time.sleep(delay)

def download_post(url: str, base_dir: Path, user_agent: str = DEFAULT_UA, force=False) -> dict:
    """
    Download a single TikTok video and metadata into its own folder.
    Folder name = TikTok video ID (from URL).
    Files inside: video.mp4, thumbnail.jpg, info.json
    """
    m = Path(url).stem  # crude fallback if regex fails
    m_id = None
    import re
    match = re.search(r"/video/(\d+)", url)
    if match:
        m_id = match.group(1)
    vid = m_id or m
    post_dir = base_dir / vid
    post_dir.mkdir(parents=True, exist_ok=True)

    video_path = post_dir / "video.mp4"
    info_path = post_dir / "info.json"
    thumb_path = post_dir / "thumbnail.jpg"

    # Skip if video already exists
    if video_path.exists() and not force:
        logging.info("[%s] Überspringe Download (bereits vorhanden)", vid)
        return {"status": "skipped", "folder": str(post_dir)}

    ydl_opts = {
        "outtmpl": str(post_dir / "video.%(ext)s"),
        "merge_output_format": "mp4",
        "retries": 3,
        "fragment_retries": 3,
        "writethumbnail": True,
        "convert_thumbnails": "jpg",   # <<< Thumbnail IMMER in JPG umwandeln
        "writeinfojson": True,
        "concurrent_fragment_downloads": 1,
        "http_headers": {"User-Agent": user_agent},
        "quiet": True,
    }

    try:
        with YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])

        # Normalize names (info.json, thumbnail.jpg, video.mp4)
        # 1) info.json
        for f in post_dir.glob("*.info.json"):
            if f.name != "info.json":
                f.rename(info_path)

        # 2) thumbnail (fange auch exotische Endungen wie .image ab)
        thumb_candidates = list(post_dir.glob("*.jpg")) + \
                           list(post_dir.glob("*.jpeg")) + \
                           list(post_dir.glob("*.png")) + \
                           list(post_dir.glob("*.webp")) + \
                           list(post_dir.glob("*.image"))
        if thumb_candidates:
            # nimm die jüngste Datei
            cand = max(thumb_candidates, key=lambda p: p.stat().st_mtime)
            if cand.suffix.lower() != ".jpg":
                # nach JPG umbenennen – dank convert_thumbnails sollten es echte JPGs sein
                cand.rename(thumb_path)
            else:
                if cand.name != "thumbnail.jpg":
                    cand.rename(thumb_path)

        # 3) video.mp4 (falls ffmpeg/yt-dlp anderes Ziel gewählt hat)
        for f in post_dir.iterdir():
            if f.is_file() and f.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"} and f.name != "thumbnail.jpg":
                if f.name != "video.mp4":
                    f.rename(video_path)

        logging.info("[%s] ✅ Download abgeschlossen", vid)
        return {"status": "ok", "folder": str(post_dir)}

    except Exception as e:
        logging.exception("[%s] Fehler beim Download: %s", vid, e)
        return {"status": f"error: {e}", "folder": str(post_dir)}

# Allow manual execution too
if __name__ == "__main__":
    import sys
    setup_logger()
    if len(sys.argv) < 2:
        print("Usage: python download_posts.py <tiktok_url>")
        sys.exit(1)

    url = sys.argv[1]
    base_dir = Path("data/manual")
    res = download_post(url, base_dir)
    print(json.dumps(res, indent=2, ensure_ascii=False))