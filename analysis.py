#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Analyze one hashtag: clean texts, topic-model comments (and captions), and export visuals.

Usage:
  python analysis/analyze_hashtag.py --tag lgbt \
    --include-captions \
    --max-comments-per-post 200 \
    --min-topic-size 25 \
    --model paraphrase-multilingual-MiniLM-L12-v2

Outputs to analysis/<tag>/ (PNGs, HTMLs, CSVs, JSON summary).
"""

import argparse
import json
import logging
import re
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import pandas as pd
from ftfy import fix_text
import emoji

# Topic modeling
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer

# ---------------- Paths ----------------

ROOT = Path(__file__).resolve().parent   # project root (parent of analysis/)
DATA_DIR = ROOT / "data"
ANALYSIS_DIR = ROOT / "analysis"

# ---------------- Logging ----------------

def setup_logger(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "analyze.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")]
    )
    logging.info("File logging -> %s", log_path)

# ---------------- Utilities ----------------

COUNT_RE = re.compile(r"^\s*(\d+(?:[.,]\d+)?)([KMB]?)\s*$", re.IGNORECASE)

def parse_count(x: Any) -> float:
    """Parse '59.3K' -> 59300. Returns np.nan if empty/invalid."""
    if x is None:
        return np.nan
    s = str(x).strip()
    if not s:
        return np.nan
    m = COUNT_RE.match(s.replace(",", "."))
    if not m:
        # occasionally counts are embedded in the caption blob; ignore those
        try:
            return float(s)
        except Exception:
            return np.nan
    val = float(m.group(1))
    suf = m.group(2).upper()
    mult = 1.0
    if suf == "K":
        mult = 1e3
    elif suf == "M":
        mult = 1e6
    elif suf == "B":
        mult = 1e9
    return val * mult

URL_RE = re.compile(r"https?://\S+")
AT_RE  = re.compile(r"@\w+")
HASH_RE = re.compile(r"#(\w+)")  # keep tag word, drop '#'

def clean_text(s: str) -> str:
    """Lightweight cleaning that preserves semantic content."""
    if not s:
        return ""
    s = fix_text(s)
    s = emoji.demojize(s, language="en")  # 🙂 -> :slightly_smiling_face:
    s = URL_RE.sub(" ", s)
    s = AT_RE.sub(" ", s)
    s = HASH_RE.sub(r"\1", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()

def read_posts_json(tag_dir: Path) -> List[Dict[str, Any]]:
    posts_path = tag_dir / "posts.json"
    if not posts_path.exists():
        raise FileNotFoundError(f"Missing {posts_path}")
    return json.loads(posts_path.read_text(encoding="utf-8"))

def load_documents(tag: str,
                   include_captions: bool,
                   max_comments_per_post: int | None) -> Tuple[List[str], pd.DataFrame]:
    """
    Returns:
      docs: list of cleaned strings (comments [+ captions])
      meta: DataFrame of document metadata (post_id, source='comment'|'caption', idx)
    """
    tag_dir = DATA_DIR / tag
    posts = read_posts_json(tag_dir)

    rows = []
    docs = []
    doc_i = 0

    for p in posts:
        pid = p["id"]
        # comments
        cfile = tag_dir / "posts" / pid / "comments.json"
        if cfile.exists() and cfile.stat().st_size > 0:
            try:
                arr = json.loads(cfile.read_text(encoding="utf-8"))
            except Exception:
                arr = []
            if isinstance(arr, list):
                if max_comments_per_post is not None:
                    arr = arr[:max_comments_per_post]
                for cm in arr:
                    txt = clean_text(cm.get("text", ""))
                    if txt:
                        docs.append(txt)
                        rows.append({"doc_index": doc_i, "post_id": pid, "source": "comment"})
                        doc_i += 1

        # caption
        if include_captions:
            cap = clean_text(p.get("caption", ""))
            if cap:
                docs.append(cap)
                rows.append({"doc_index": doc_i, "post_id": pid, "source": "caption"})
                doc_i += 1

    meta = pd.DataFrame(rows)
    return docs, meta

def compute_descriptives(posts: List[Dict[str, Any]]) -> pd.DataFrame:
    df = pd.json_normalize(posts)
    for col in ("likes", "comments"):
        df[f"{col}_num"] = df[col].apply(parse_count)
    return df

# ---------------- Topic modeling ----------------

def build_topic_model(embedding_model_name: str,
                      min_topic_size: int,
                      ngram_max: int,
                      stop_words: str | None) -> BERTopic:
    emb = SentenceTransformer(embedding_model_name)
    vectorizer = CountVectorizer(ngram_range=(1, ngram_max), stop_words=stop_words, min_df=5)
    topic_model = BERTopic(
        embedding_model=emb,
        vectorizer_model=vectorizer,
        min_topic_size=min_topic_size,
        verbose=True
    )
    return topic_model

def save_fig(fig, path_html: Path, path_png: Path) -> None:
    # HTML (interactive)
    fig.write_html(str(path_html), include_plotlyjs="cdn")
    # PNG (static) — requires kaleido
    try:
        fig.write_image(str(path_png), scale=2)
    except Exception as e:
        logging.warning("PNG export failed (install kaleido?): %s", e)

# ---------------- Main ----------------

def run(tag: str,
        include_captions: bool,
        max_comments_per_post: int | None,
        embedding_model_name: str,
        min_topic_size: int,
        ngram_max: int,
        stop_words: str | None) -> None:

    out_dir = ANALYSIS_DIR / tag
    setup_logger(out_dir)

    t0 = time.perf_counter()
    logging.info("=== Analyze #%s ===", tag)

    # load inputs
    tag_dir = DATA_DIR / tag
    posts = read_posts_json(tag_dir)
    logging.info("Loaded posts.json with %d entries.", len(posts))

    # descriptives on posts
    df_posts = compute_descriptives(posts)
    summary = {
        "n_posts": int(len(df_posts)),
        "likes_avg": float(np.nanmean(df_posts["likes_num"])) if len(df_posts) else 0.0,
        "comments_avg": float(np.nanmean(df_posts["comments_num"])) if len(df_posts) else 0.0,
        "likes_median": float(np.nanmedian(df_posts["likes_num"])) if len(df_posts) else 0.0,
        "comments_median": float(np.nanmedian(df_posts["comments_num"])) if len(df_posts) else 0.0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    df_posts.to_csv(out_dir / "posts_descriptives.csv", index=False)
    logging.info("Saved descriptives: %s", out_dir / "summary.json")

    # documents: comments (+ captions)
    docs, meta = load_documents(tag, include_captions, max_comments_per_post)
    logging.info("Collected %d documents (rows in meta: %d).", len(docs), len(meta))
    meta.to_csv(out_dir / "doc_meta.csv", index=False)

    if len(docs) == 0:
        logging.warning("No documents, nothing to model.")
        return

    # Topic model
    t1 = time.perf_counter()
    topic_model = build_topic_model(
        embedding_model_name=embedding_model_name,
        min_topic_size=min_topic_size,
        ngram_max=ngram_max,
        stop_words=stop_words
    )
    topics, probs = topic_model.fit_transform(docs)
    topic_model.save(str(out_dir / "topic_model"))  # saves a folder with the model
    t2 = time.perf_counter()
    logging.info("Topic modeling finished in %.1fs", (t2 - t1))

    # Save topic tables
    info = topic_model.get_topic_info()
    info.to_csv(out_dir / "topic_info.csv", index=False)

    doc_topics = pd.DataFrame({
        "doc_index": np.arange(len(docs), dtype=int),
        "topic": topics,
        "prob": probs
    })
    doc_topics = doc_topics.merge(meta, on="doc_index", how="left")
    doc_topics.to_csv(out_dir / "doc_topics.csv", index=False)
    logging.info("Saved topic_info.csv and doc_topics.csv")

    # Visualizations (Plotly)
    # 1) Bar chart of topic sizes
    fig1 = topic_model.visualize_barchart(top_n_topics=30)
    save_fig(fig1, out_dir / "topics_barchart.html", out_dir / "topics_barchart.png")

    # 2) Intertopic distance map (UMAP)
    fig2 = topic_model.visualize_topics()
    save_fig(fig2, out_dir / "topics_map.html", out_dir / "topics_map.png")

    # 3) Hierarchy clustering
    fig3 = topic_model.visualize_hierarchy()
    save_fig(fig3, out_dir / "topics_hierarchy.html", out_dir / "topics_hierarchy.png")

    # Wrap up
    total_s = time.perf_counter() - t0
    summary["runtime_seconds"] = round(total_s, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    logging.info("Done. Outputs -> %s", out_dir)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="Hashtag folder name under data/, e.g. lgbt or lgbtq")
    ap.add_argument("--include-captions", action="store_true", help="Also topic-model captions")
    ap.add_argument("--max-comments-per-post", type=int, default=None,
                    help="Cap comments per post (e.g. 200) to control runtime; None=use all")
    ap.add_argument("--model", default="paraphrase-multilingual-MiniLM-L12-v2",
                    help="Sentence-Transformers model name")
    ap.add_argument("--min-topic-size", type=int, default=25, help="HDBSCAN/BERTopic min cluster size")
    ap.add_argument("--ngram-max", type=int, default=2, help="Use up to this n-gram length in c-TF-IDF")
    ap.add_argument("--stop-words", default=None,
                    help="Sklearn stopwords language (e.g. 'english') or leave None for multilingual mix")
    args = ap.parse_args()

    run(
        tag=args.tag.lower(),
        include_captions=args.include_captions,
        max_comments_per_post=args.max_comments_per_post,
        embedding_model_name=args.model,
        min_topic_size=args.min_topic_size,
        ngram_max=args.ngram_max,
        stop_words=args.stop_words
    )