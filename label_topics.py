#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate human-readable, KeyBERT-inspired topic titles for a hashtag.

Usage:
  python analysis/label_topics.py --tag lgbt \
      --nr-words 4 --diversity 0.5 --top-n 30

Outputs (in analysis/<tag>/):
  - topic_info_labeled.csv      # with KeyBERT-style "Name" column
  - top_topics.md               # quick human summary
  - (fallback-only) topic_info_labeled_fallback.csv  # if model missing
"""

from pathlib import Path
import argparse
import logging
import pandas as pd

from bertopic import BERTopic

ROOT = Path(__file__).resolve().parent
ANALYSIS_DIR = ROOT / "analysis"

def setup_logger(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "label_topics.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)s  %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")]
    )
    logging.info("Log -> %s", log_path)

def humanize(rep: str, top_k: int = 3) -> str:
    """Heuristic label from Representation string when model is unavailable."""
    parts = [p.strip().replace("_", " ") for p in str(rep).split(",") if p.strip()]
    return " · ".join(parts[:top_k]) if parts else "Misc"

def write_markdown(df: pd.DataFrame, out_md: Path, top_n: int):
    lines = ["# Top Topics", ""]
    take = df[df["Topic"]!=-1].sort_values("Count", ascending=False).head(top_n)
    for _, r in take.iterrows():
        name = r.get("Name") or r.get("Label") or "Untitled"
        lines.append(f"## Topic {int(r['Topic'])} — {name}")
        lines.append(f"- **Documents**: {int(r['Count'])}")
        rep = r.get("Representation", "")
        if isinstance(rep, str) and rep.strip():
            # show a short “top words” line
            short = ", ".join([w.strip().replace("_", " ") for w in rep.split(",")][:8])
            lines.append(f"- **Top terms**: {short}")
        lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")

def main(tag: str, nr_words: int, diversity: float, top_n: int):
    out_dir = ANALYSIS_DIR / tag
    setup_logger(out_dir)

    topic_info_csv = out_dir / "topic_info.csv"
    if not topic_info_csv.exists():
        raise FileNotFoundError(f"Missing {topic_info_csv}. Run analysis.py first.")

    df = pd.read_csv(topic_info_csv)

    model_dir = out_dir / "topic_model"
    if model_dir.exists():
        logging.info("Loading BERTopic model from %s", model_dir)
        topic_model: BERTopic = BERTopic.load(str(model_dir))

        # KeyBERT-inspired labels:
        # This uses the model’s internal c-TF-IDF/repr and does not re-fit.
        labels = topic_model.generate_topic_labels(
            nr_words=nr_words,
            topic_prefix=False,
            separator=", ",
        )
        # labels is dict or list depending on version; normalize to dict
        label_map = {}
        if isinstance(labels, dict):
            label_map = labels
        else:
            # list indexed by topic id order returned by get_topics(); safer to map via get_topic_info
            info_now = topic_model.get_topic_info()[["Topic"]].reset_index(drop=True)
            for i, topic_id in enumerate(info_now["Topic"].tolist()):
                label_map[topic_id] = labels[i] if i < len(labels) else None

        # Patch df with "Name"
        df["Name"] = df["Topic"].map(label_map)
        df["Name"] = df["Name"].fillna("")  # keep column present

        out_csv = out_dir / "topic_info_labeled.csv"
        df.to_csv(out_csv, index=False)
        logging.info("Wrote %s", out_csv)

        # Human summary
        out_md = out_dir / "top_topics.md"
        write_markdown(df, out_md, top_n=top_n)
        logging.info("Wrote %s", out_md)

    else:
        # Fallback: no model saved — derive readable labels from Representation column
        logging.warning("Model not found at %s — using fallback labels from Representation.", model_dir)
        if "Representation" not in df.columns:
            raise RuntimeError("topic_info.csv lacks a Representation column; cannot fallback-label.")
        df["Label"] = df["Representation"].apply(lambda s: humanize(s, top_k=nr_words))
        out_csv = out_dir / "topic_info_labeled_fallback.csv"
        df.to_csv(out_csv, index=False)
        logging.info("Wrote %s (fallback)", out_csv)

        out_md = out_dir / "top_topics.md"
        write_markdown(df.rename(columns={"Label":"Name"}), out_md, top_n=top_n)
        logging.info("Wrote %s", out_md)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="Hashtag folder under analysis/, e.g. lgbt")
    ap.add_argument("--nr-words", type=int, default=3, help="Words per label")
    ap.add_argument("--diversity", type=float, default=0.5, help="Label diversity (0..1)")
    ap.add_argument("--top-n", type=int, default=20, help="How many topics to summarize in Markdown")
    args = ap.parse_args()
    main(args.tag.lower(), args.nr_words, args.diversity, args.top_n)