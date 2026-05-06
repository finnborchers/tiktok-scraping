# comments.py
# Schlankes, importierbares Modul: speichert immer [{"author": "...", "text": "..."}]
import argparse, json, time, re
from pathlib import Path
import requests

DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/129.0.0.0 Safari/537.36"
)

BASE = "https://www.tiktok.com/api/comment/list/"

def _req(post_url: str, post_id: str, cursor: int, user_agent: str):
    headers = {
        "accept": "application/json, text/plain, */*",
        "user-agent": user_agent,
        "referer": post_url,
    }
    params = {
        "aid": "1988",
        "aweme_id": post_id,
        "count": "20",
        "cursor": str(cursor),
    }
    r = requests.get(BASE, headers=headers, params=params, timeout=15)
    ct = r.headers.get("content-type","")
    if r.status_code != 200:
        raise RuntimeError(
            f"HTTP {r.status_code} from TikTok. Content-Type={ct}\n"
            f"First 200 chars:\n{r.text[:200]}"
        )
    try:
        return r.json()
    except json.JSONDecodeError:
        raise RuntimeError(
            f"Non-JSON response (Content-Type={ct}). First 200 chars:\n{r.text[:200]}"
        )

def _render(cm) -> dict:
    user = (cm.get("user", {}) or {})
    author = user.get("nickname") or user.get("unique_id") or "Unknown"
    text = (cm.get("share_info", {}) or {}).get("desc") or cm.get("text") or ""
    # Whitespace normalisieren
    text = re.sub(r"\s+", " ", text).strip()
    # Falls ein altes Präfix drin steckt, weg damit (smart quote ’ ODER normales ')
    # Beispiele: "Alice’s comment: hello", "Alice's comment: hello"
    text = re.sub(r"^[^:]{1,100}(?:’|' )s comment:\s*", "", text, flags=re.IGNORECASE)
    return {"author": author, "text": text}

def fetch_comments(
    post_url: str,
    out_path: Path,
    user_agent: str = DEFAULT_UA,
    *,
    force: bool = False,
    max_pages: int | None = None,     # None = alle Seiten holen
    max_total: int | None = None,     # None = alle Kommentare holen
) -> dict:
    """
    Holt alle Kommentare (bis TikTok 'has_more' = False liefert).
    Optional: max_pages oder max_total setzen, um anzuhalten.

    Speichert als: [ {"author": "...", "text": "..."}, ... ]
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists() and out_path.stat().st_size > 0 and not force:
        try:
            arr = json.loads(out_path.read_text(encoding="utf-8"))
            return {"status": "skipped", "count": len(arr), "path": str(out_path)}
        except Exception:
            pass

    post_id = post_url.rstrip("/").split("/")[-1]

    comments = []
    cursor = 0
    pages = 0
    empty_pages_in_a_row = 0

    while True:
        data = _req(post_url, post_id, cursor, user_agent)
        raw = data.get("comments") or []

        # sammeln
        for cm in raw:
            item = _render(cm)
            if item["text"]:
                comments.append(item)

        # Abbruchbedingungen prüfen
        pages += 1
        if max_pages is not None and pages >= max_pages:
            break
        if max_total is not None and len(comments) >= max_total:
            comments = comments[:max_total]
            break

        # Fortschritt prüfen (Schutz gegen Endlosschleifen, falls API „spinnt“)
        if len(raw) == 0:
            empty_pages_in_a_row += 1
        else:
            empty_pages_in_a_row = 0
        if empty_pages_in_a_row >= 3:
            # dreimal hintereinander nichts Neues -> abbrechen
            break

        # weitere Seiten?
        if not data.get("has_more"):
            break

        # nächsten Cursor bestimmen (Fallback falls leer)
        try:
            next_cursor = int(data.get("cursor", cursor)) + max(len(raw), 20)
        except Exception:
            next_cursor = cursor + max(len(raw), 20)
        cursor = next_cursor

        # höfliche Pause
        # time.sleep(1.5)

    out_path.write_text(json.dumps(comments, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"status": "ok", "count": len(comments), "path": str(out_path)}

# ---------------- CLI ----------------
def _cli():
    ap = argparse.ArgumentParser(description="Fetch TikTok comments to a JSON file.")
    ap.add_argument("--url", required=True, help="TikTok post URL")
    ap.add_argument("--out", required=True, help="Destination JSON path (e.g., data/lgbtq/posts/<id>/comments.json)")
    ap.add_argument("--ua", default=DEFAULT_UA, help="User-Agent override")
    ap.add_argument("--force", action="store_true", help="Overwrite even if file exists")
    args = ap.parse_args()

    res = fetch_comments(args.url, Path(args.out), user_agent=args.ua, force=args.force)
    print(json.dumps(res, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    _cli()