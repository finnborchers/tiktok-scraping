#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Summarize labeled topics for one hashtag and create visual summaries.
"""

import pandas as pd
import plotly.express as px
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
ANALYSIS_DIR = ROOT / "analysis"

def summarize(tag: str):
    tag_dir = ANALYSIS_DIR / tag
    info_file = tag_dir / "topic_info_labeled.csv"
    summary_json = tag_dir / "summary.json"

    df = pd.read_csv(info_file)
    with open(summary_json, "r") as f:
        summary = json.load(f)

    # Remove outliers
    df = df[df["Topic"] != -1]

    # --- Top 15 Topics ---
    top_df = df.sort_values("Count", ascending=False).head(15)

    # --- Plot bar chart ---
    fig = px.bar(
        top_df,
        x="Name",
        y="Count",
        title=f"Top 15 Topics for #{tag.upper()}",
        labels={"Name": "Topic Label", "Count": "Number of Documents"},
        text_auto=True
    )
    fig.update_layout(xaxis_tickangle=45)
    fig.write_html(tag_dir / "summary_topics_bar.html")
    fig.write_image(tag_dir / "summary_topics_bar.png", scale=2)

    print(f"=== #{tag.upper()} SUMMARY ===")
    print(json.dumps(summary, indent=2))
    print("\nTop Topics:")
    print(top_df[["Topic", "Name", "Count"]].head(10).to_string(index=False))

if __name__ == "__main__":
    summarize("lgbt")