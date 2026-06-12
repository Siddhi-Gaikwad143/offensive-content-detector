"""
app.py - AI-Powered Offensive Content Detection System
Streamlit frontend with:
  • YouTube URL analysis
  • Manual text / bulk comment input
  • CSV file upload
  • Live detection as you type
  • Dashboard with charts
  • BERT vs BiLSTM comparison
"""

import sys
import os
import time
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ── Path setup (so backend imports work) ─────────────────────────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from model       import predict, batch_predict
from youtube_api import fetch_comments
from utils       import (
    clean_text,
    extract_comments_from_csv,
    compute_stats,
    results_to_dataframe,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Content Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ---- font & base ---- */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

/* ---- sidebar ---- */
[data-testid="stSidebar"] { background: #0f0f1a; }
[data-testid="stSidebar"] * { color: #cdd6f4 !important; }

/* ---- metric cards ---- */
[data-testid="metric-container"] {
    background: #1e1e2e;
    border: 1px solid #313244;
    border-radius: 12px;
    padding: 16px 20px;
}
[data-testid="stMetricValue"] { font-size: 2.2rem !important; font-weight: 700; }

/* ---- result badges ---- */
.badge-offensive {
    display:inline-block; background:#3b0f0f; color:#fc8181;
    border:1px solid #fc8181; border-radius:8px;
    padding:3px 10px; font-size:0.82rem; font-weight:600;
}
.badge-safe {
    display:inline-block; background:#0f2e1f; color:#68d391;
    border:1px solid #68d391; border-radius:8px;
    padding:3px 10px; font-size:0.82rem; font-weight:600;
}
.badge-category {
    display:inline-block; background:#1e1e3a; color:#89b4fa;
    border:1px solid #89b4fa; border-radius:8px;
    padding:3px 10px; font-size:0.82rem; margin-left:6px;
}

/* ---- live detection box ---- */
.live-offensive {
    background: linear-gradient(135deg,#3b0f0f,#1a0a0a);
    border-left: 4px solid #fc8181;
    border-radius: 10px; padding:14px 18px; margin-top:10px;
    color:#fed7d7; font-size:1.1rem; font-weight:600;
}
.live-safe {
    background: linear-gradient(135deg,#0f2e1f,#0a1a12);
    border-left: 4px solid #68d391;
    border-radius: 10px; padding:14px 18px; margin-top:10px;
    color:#c6f6d5; font-size:1.1rem; font-weight:600;
}
.conf-text { font-size:0.85rem; opacity:0.75; margin-left:8px; }

/* ---- section titles ---- */
.section-title {
    font-size:1.05rem; font-weight:700; color:#89b4fa;
    letter-spacing:.06em; text-transform:uppercase; margin-bottom:8px;
}

/* ---- table row colors ---- */
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def render_result_badge(result: str, category: str, confidence: float) -> str:
    pct  = round(confidence * 100, 1)
    badge_cls = "badge-offensive" if result == "Offensive" else "badge-safe"
    icon = "🚨" if result == "Offensive" else "✅"
    return (
        f'<span class="{badge_cls}">{icon} {result}</span>'
        f'<span class="badge-category">{category}</span>'
        f'<span class="conf-text">{pct}%</span>'
    )


def color_row(row):
    """Style DataFrame rows: red for offensive, green for safe."""
    if row.get("BERT Result") == "Offensive":
        return ["background-color: #2d1515; color: #fed7d7"] * len(row)
    return ["background-color: #122012; color: #c6f6d5"] * len(row)


def render_dashboard(stats: dict, results: list[dict]):
    """Render the statistics dashboard with charts."""
    st.markdown("---")
    st.markdown("### 📊 Analysis Dashboard")

    # ── Metric cards ──────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Analysed",   stats["total"])
    c2.metric("🚨 Offensive",     stats["offensive"])
    c3.metric("✅ Safe",           stats["safe"])
    c4.metric("Toxicity %",       f"{stats['toxicity_pct']}%")
    c5.metric("Model Agreement",  f"{stats['agreement_pct']}%")

    st.markdown("")

    chart1, chart2, chart3 = st.columns(3)

    # Pie chart
    with chart1:
        st.markdown('<div class="section-title">Safe vs Offensive</div>',
                    unsafe_allow_html=True)
        pie_df = pd.DataFrame({
            "Label": ["Safe", "Offensive"],
            "Count": [stats["safe"], stats["offensive"]],
        })
        fig_pie = px.pie(
            pie_df, values="Count", names="Label",
            color="Label",
            color_discrete_map={"Safe": "#68d391", "Offensive": "#fc8181"},
            hole=0.45,
        )
        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#cdd6f4", margin=dict(t=20, b=10),
            legend=dict(font=dict(color="#cdd6f4")),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    # Category bar chart
    with chart2:
        st.markdown('<div class="section-title">Offensive Categories</div>',
                    unsafe_allow_html=True)
        if stats["category_counts"]:
            cat_df = pd.DataFrame(
                list(stats["category_counts"].items()),
                columns=["Category", "Count"],
            ).sort_values("Count", ascending=False)
            fig_bar = px.bar(
                cat_df, x="Category", y="Count",
                color_discrete_sequence=["#f38ba8"],
            )
            fig_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font_color="#cdd6f4", margin=dict(t=20, b=10),
                xaxis=dict(tickfont=dict(color="#cdd6f4")),
                yaxis=dict(tickfont=dict(color="#cdd6f4")),
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.info("No offensive comments detected.")

    # BERT vs BiLSTM comparison
    with chart3:
        st.markdown('<div class="section-title">BERT vs BiLSTM</div>',
                    unsafe_allow_html=True)
        bert_off   = sum(1 for r in results if r.get("bert_result")   == "Offensive")
        bilstm_off = sum(1 for r in results if r.get("bilstm_result") == "Offensive")
        compare_df = pd.DataFrame({
            "Model":     ["BERT (toxic-bert)", "BiLSTM"],
            "Offensive": [bert_off, bilstm_off],
            "Safe":      [stats["total"] - bert_off, stats["total"] - bilstm_off],
        })
        fig_comp = go.Figure(data=[
            go.Bar(name="Offensive", x=compare_df["Model"],
                   y=compare_df["Offensive"], marker_color="#f38ba8"),
            go.Bar(name="Safe",      x=compare_df["Model"],
                   y=compare_df["Safe"],      marker_color="#a6e3a1"),
        ])
        fig_comp.update_layout(
            barmode="stack",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#cdd6f4", margin=dict(t=20, b=10),
            legend=dict(font=dict(color="#cdd6f4")),
        )
        st.plotly_chart(fig_comp, use_container_width=True)


def render_results_table(results: list[dict]):
    """Render styled results table."""
    df_display = results_to_dataframe(results)
    if df_display.empty:
        st.warning("No results to display.")
        return

    st.markdown(f"**{len(results)} comments analysed**")
    styled = df_display.style.apply(color_row, axis=1)
    st.dataframe(styled, use_container_width=True, height=380, hide_index=True)

    # Download button
    csv_bytes = df_display.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Results CSV",
        data=csv_bytes,
        file_name="detection_results.csv",
        mime="text/csv",
    )


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    max_yt_comments = st.slider("Max YouTube comments", 10, 500, 100, step=10)
    show_only_offensive = st.toggle("Show only offensive comments", value=False)
    st.markdown("---")
    st.markdown("### Models")
    st.markdown("**Primary:** BERT (toxic-bert)")
    st.markdown("**Secondary:** BiLSTM (rule-enhanced)")
    st.markdown("---")
    st.markdown("### YouTube API Key")
    yt_api_key = st.text_input(
        "Paste your key here",
        type="password",
        placeholder="AIza...",
        help="Get a free key at console.cloud.google.com",
    )
    if yt_api_key:
        os.environ["YOUTUBE_API_KEY"] = yt_api_key
        import backend.youtube_api as _yt_mod
        _yt_mod.YOUTUBE_API_KEY = yt_api_key
        st.success("API key saved for this session.")
    st.markdown("---")
    st.caption("🛡️ AI Content Detector v2.0")


# ── Main Header ───────────────────────────────────────────────────────────────
st.markdown("# 🛡️ AI-Powered Offensive Content Detection")
st.markdown(
    "Detect **toxic, abusive, hate speech, threats** and more using "
    "BERT transformer + BiLSTM models."
)
st.markdown("---")

# ── Input Tabs ────────────────────────────────────────────────────────────────
tab_yt, tab_text, tab_csv, tab_live = st.tabs([
    "▶️ YouTube URL",
    "✏️ Text Input",
    "📂 CSV Upload",
    "⚡ Live Detection",
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 – YouTube URL
# ═══════════════════════════════════════════════════════════════════════════════
with tab_yt:
    st.markdown('<div class="section-title">YouTube Comment Analysis</div>',
                unsafe_allow_html=True)
    yt_url = st.text_input(
        "YouTube video URL",
        placeholder="https://www.youtube.com/watch?v=...",
    )
    col_btn, col_note = st.columns([1, 4])
    analyse_yt = col_btn.button("🔍 Analyse", key="yt_btn", type="primary")
    col_note.caption(
        f"Will fetch up to **{max_yt_comments}** comments. "
        "Requires a YouTube Data API key (set in sidebar)."
    )

    if analyse_yt:
        if not yt_url.strip():
            st.warning("Please enter a YouTube URL.")
        else:
            with st.spinner("Fetching YouTube comments…"):
                yt_result = fetch_comments(yt_url.strip(), max_yt_comments)

            if yt_result["error"]:
                st.error(yt_result["error"])
            else:
                comments = yt_result["comments"]
                st.success(f"✅ Fetched **{len(comments)}** comments from video `{yt_result['video_id']}`")

                with st.spinner(f"Running AI detection on {len(comments)} comments…"):
                    results = batch_predict(comments)

                if show_only_offensive:
                    results = [r for r in results if r["bert_result"] == "Offensive"]

                stats = compute_stats(results)
                render_dashboard(stats, results)
                st.markdown("### 📋 Comment Results")
                render_results_table(results)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 – Text Input (single or bulk)
# ═══════════════════════════════════════════════════════════════════════════════
with tab_text:
    st.markdown('<div class="section-title">Manual Comment Input</div>',
                unsafe_allow_html=True)
    st.caption("Enter one comment per line for bulk analysis.")

    user_text = st.text_area(
        "Comments (one per line)",
        height=180,
        placeholder=(
            "Type a single comment, or paste multiple comments separated by newlines.\n\n"
            "Example:\nThis video is great!\nI hate this so much, you're an idiot.\nLove the content!"
        ),
        label_visibility="collapsed",
    )
    analyse_text = st.button("🔍 Analyse", key="text_btn", type="primary")

    if analyse_text:
        if not user_text.strip():
            st.warning("Please enter at least one comment.")
        else:
            lines = [clean_text(l) for l in user_text.strip().splitlines() if l.strip()]
            with st.spinner(f"Analysing {len(lines)} comment(s)…"):
                results = batch_predict(lines)

            if show_only_offensive:
                results = [r for r in results if r["bert_result"] == "Offensive"]

            stats = compute_stats(results)
            render_dashboard(stats, results)
            st.markdown("### 📋 Results")
            render_results_table(results)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 – CSV Upload
# ═══════════════════════════════════════════════════════════════════════════════
with tab_csv:
    st.markdown('<div class="section-title">CSV Dataset Analysis</div>',
                unsafe_allow_html=True)
    st.caption(
        "Upload a CSV with a **comment**, **text**, or **review** column. "
        "The system will auto-detect the column."
    )

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded_file:
        file_bytes = uploaded_file.read()
        col_name = st.text_input(
            "Column name (leave blank for auto-detect)",
            placeholder="comment",
        )
        analyse_csv = st.button("🔍 Analyse CSV", type="primary")

        if analyse_csv:
            with st.spinner("Reading CSV…"):
                comments, err = extract_comments_from_csv(
                    file_bytes, column=col_name.strip() or None
                )

            if err:
                st.error(err)
            elif not comments:
                st.warning("No comments found in the file.")
            else:
                st.info(f"Found **{len(comments)}** comments. Running AI detection…")
                progress = st.progress(0)
                results  = []
                batch_sz = 10

                for i in range(0, len(comments), batch_sz):
                    batch   = comments[i : i + batch_sz]
                    results += batch_predict(batch)
                    progress.progress(min((i + batch_sz) / len(comments), 1.0))

                progress.empty()

                if show_only_offensive:
                    results = [r for r in results if r["bert_result"] == "Offensive"]

                stats = compute_stats(results)
                render_dashboard(stats, results)
                st.markdown("### 📋 Results")
                render_results_table(results)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 – Live Detection
# ═══════════════════════════════════════════════════════════════════════════════
with tab_live:
    st.markdown('<div class="section-title">⚡ Live Detection as You Type</div>',
                unsafe_allow_html=True)
    st.caption("Results update automatically after you stop typing.")

    live_text = st.text_input(
        "Type a comment",
        placeholder="Start typing here…",
        label_visibility="collapsed",
        key="live_input",
    )

    live_result_area = st.empty()

    if live_text.strip():
        with st.spinner(""):
            res = predict(clean_text(live_text))

        bert   = res["bert"]
        bilstm = res["bilstm"]

        css_class = "live-offensive" if bert["result"] == "Offensive" else "live-safe"
        icon = "🚨" if bert["result"] == "Offensive" else "✅"
        pct  = round(bert["confidence"] * 100, 1)

        live_result_area.markdown(
            f'<div class="{css_class}">'
            f'{icon} <strong>BERT:</strong> {bert["result"]} — {bert["category"]}'
            f'<span class="conf-text">{pct}% confidence</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Side-by-side model comparison
        st.markdown("")
        lc1, lc2 = st.columns(2)

        with lc1:
            st.markdown("**🤖 BERT (toxic-bert)**")
            b_pct = round(bert["confidence"] * 100, 1)
            st.markdown(
                render_result_badge(bert["result"], bert["category"], bert["confidence"]),
                unsafe_allow_html=True,
            )
            st.progress(bert["confidence"])

            if bert.get("all_scores"):
                score_df = pd.DataFrame(
                    list(bert["all_scores"].items()),
                    columns=["Label", "Score"],
                ).sort_values("Score", ascending=False)
                fig = px.bar(
                    score_df, x="Label", y="Score",
                    color_discrete_sequence=["#89b4fa"],
                    range_y=[0, 1],
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#cdd6f4",
                    margin=dict(t=10, b=10, l=0, r=0),
                    height=220,
                )
                st.plotly_chart(fig, use_container_width=True)

        with lc2:
            st.markdown("**🧠 BiLSTM**")
            st.markdown(
                render_result_badge(bilstm["result"], bilstm["category"], bilstm["confidence"]),
                unsafe_allow_html=True,
            )
            st.progress(bilstm["confidence"])
            st.markdown("")
            agree = bert["result"] == bilstm["result"]
            if agree:
                st.success("✅ Both models agree")
            else:
                st.warning("⚠️ Models disagree — BERT result is primary")
    else:
        live_result_area.info("Start typing above to see instant results.")