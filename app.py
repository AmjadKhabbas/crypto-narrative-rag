"""Streamlit UI. Run with:  streamlit run app.py

Presentation only: retrieval, answering and the price/coverage calculations live in
retrieve.py and answer.py. Styles are in styles.css and .streamlit/config.toml.
"""

from __future__ import annotations

import html
import re
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from answer import answer, coverage_gaps, daily_moves, load_prices
from retrieve import load_index

st.set_page_config(page_title="Crypto Narrative RAG", page_icon="◆", layout="wide")

CSS_PATH = Path(__file__).with_name("styles.css")
COIN_COLORS = {"BTC": "#F47230", "ETH": "#2F86E8"}   # same in every chart and card
CITED_COLOR = "#8A8A8A"                              # neutral, so it never reads as a coin
TICK_COLOR = "rgba(128,128,128,0.55)"
DEFAULT_DAYS = 7
STALE_AFTER = timedelta(days=2)
EXAMPLES = [
    "What's driving crypto this week?",
    "What's the AI connection to the crypto selloff?",
    "What happened with Trump Media's bitcoin?",
]
PLOT_CONFIG = {"displayModeBar": False, "responsive": True}


# ---------- formatting helpers ----------

def esc(text: str) -> str:
    """HTML-escape, and stop Streamlit reading $...$ as maths."""
    return html.escape(str(text)).replace("$", "&#36;")


def day_label(d: date | datetime) -> str:
    return f"{d:%b} {d.day}"


def pct_html(value: float) -> str:
    arrow, cls = ("▲", "up") if value >= 0 else ("▼", "down")
    return f'<span class="{cls}">{arrow} {abs(value):.1f}%</span>'


def money(value: float) -> str:
    return f"${value:,.0f}" if value >= 1000 else f"${value:,.2f}"


def to_markdown(text: str, citations: list[dict]) -> str:
    """Turn [n] markers into links and escape $ (Streamlit reads $...$ as math)."""
    urls = {c["n"]: c["url"] for c in citations}
    text = text.replace("$", r"\$")
    return re.sub(r"\[(\d+)\]", lambda m: f"[[{m.group(1)}]]({urls[int(m.group(1))]})"
                  if int(m.group(1)) in urls else m.group(0), text)


def bounds(start: date, end: date) -> tuple[datetime, datetime]:
    return datetime.combine(start, time.min, UTC), datetime.combine(end, time.max, UTC)


# ---------- data for the page ----------

def price_frame(start: date, end: date) -> pd.DataFrame:
    rows = []
    for coin, points in load_prices()["coins"].items():
        points = [p for p in points if start <= date.fromisoformat(p["date"]) <= end]
        if not points:
            continue
        base = points[0]["price_usd"]
        for p in points:
            rows.append({"time": pd.Timestamp(p["time"]), "coin": coin, "price_usd": p["price_usd"],
                         "change_pct": round((p["price_usd"] / base - 1) * 100, 2)})
    return pd.DataFrame(rows)


def article_frame(start: date, end: date, citations: list[dict]) -> pd.DataFrame:
    docs, _ = load_index()
    cited = {c["url"]: c["n"] for c in citations}
    rows = [{"time": pd.Timestamp(d["published"]), "title": d["title"], "source": d["source"],
             "url": d["url"], "n": cited.get(d["url"])}
            for d in docs if start <= d["published_dt"].date() <= end]
    frame = pd.DataFrame(rows, columns=["time", "title", "source", "url", "n"])
    return frame.sort_values("time", ascending=False, ignore_index=True)


# ---------- charts ----------

def price_figure(prices: pd.DataFrame, articles: pd.DataFrame, compact: bool) -> go.Figure:
    """% change for BTC and ETH, dashed lines at cited articles, and (full size only)
    a strip below with one tick per article, one row per outlet."""
    cited = articles.dropna(subset=["n"]) if not articles.empty else articles
    lanes = not compact and not articles.empty
    if lanes:
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.76, 0.24],
                            vertical_spacing=0.06)
    else:
        fig = go.Figure()
    row = {"row": 1, "col": 1} if lanes else {}

    for coin, part in prices.groupby("coin", sort=True):
        color = COIN_COLORS.get(coin, "#888888")
        fig.add_trace(go.Scatter(
            x=part["time"], y=part["change_pct"], name=coin, mode="lines+markers",
            line={"color": color, "width": 2}, marker={"size": 6, "color": color},
            customdata=part["price_usd"],
            hovertemplate=f"{coin}  %{{customdata:$,.2f}}  (%{{y:+.2f}}%)<extra></extra>",
        ), **row)
        last = part.iloc[-1]
        # Direct label at the end of each line, so colour is never the only cue.
        fig.add_annotation(x=last["time"], y=last["change_pct"], text=f"<b>{coin}</b>",
                           showarrow=False, xanchor="left", xshift=8, font={"size": 12},
                           **({"xref": "x", "yref": "y"}))

    for t, group in cited.groupby("time"):
        label = "".join(f"[{int(n)}]" for n in sorted(group["n"]))
        fig.add_vline(x=t, line={"dash": "dot", "width": 1, "color": CITED_COLOR}, **row)
        fig.add_annotation(x=t, y=1, yref="y domain" if lanes else "paper", xref="x",
                           text=label, showarrow=False, yanchor="bottom", yshift=2,
                           font={"size": 11, "color": CITED_COLOR})

    if lanes:
        hover = "%{customdata[0]}<br><i>%{y} · %{x|%b %-d, %H:%M} UTC</i><extra></extra>"
        fig.add_trace(go.Scatter(
            x=articles["time"], y=articles["source"], mode="markers", name="Articles",
            marker={"symbol": "line-ns-open", "size": 14, "line": {"width": 1.5, "color": TICK_COLOR}},
            customdata=articles[["title"]].map(lambda s: s if len(s) < 90 else s[:87] + "…"),
            hovertemplate=hover, showlegend=False,
        ), row=2, col=1)
        if not cited.empty:
            fig.add_trace(go.Scatter(
                x=cited["time"], y=cited["source"], mode="markers", name="Cited",
                marker={"symbol": "diamond", "size": 10, "color": CITED_COLOR,
                        "line": {"width": 1.5, "color": "rgba(255,255,255,0.9)"}},
                customdata=cited[["title"]], hovertemplate=hover, showlegend=False,
            ), row=2, col=1)
        fig.update_yaxes(row=2, col=1, showgrid=False, zeroline=False, fixedrange=True,
                         categoryorder="category descending", tickfont={"size": 11})

    start = prices["time"].min().normalize()
    end = prices["time"].max()
    fig.update_xaxes(type="date", range=[start - pd.Timedelta(hours=3), end + pd.Timedelta(hours=14)],
                     dtick=86_400_000, tickformat="%b %-d", hoverformat="%b %-d, %H:%M UTC",
                     showgrid=False, fixedrange=True, showspikes=True, spikemode="across",
                     spikethickness=1, spikedash="dot", spikecolor="rgba(128,128,128,0.6)")
    fig.update_yaxes(ticksuffix="%", zeroline=True, zerolinewidth=1, fixedrange=True,
                     zerolinecolor="rgba(128,128,128,0.45)", gridcolor="rgba(128,128,128,0.15)",
                     **row)
    fig.update_layout(
        height=270 if compact else 430,
        margin={"l": 8, "r": 46, "t": 34, "b": 8},
        hovermode="x unified" if compact else "closest",
        hoverlabel={"font_size": 12},
        legend={"orientation": "h", "x": 0, "y": 1.0, "yanchor": "bottom", "xanchor": "left",
                "font": {"size": 12}, "bgcolor": "rgba(0,0,0,0)"},
        font={"family": "Inter, sans-serif"},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    if not compact:
        fig.update_layout(legend={"y": 1.06})
    return fig


def sparkline(values: list[float], color: str, width: int = 110, height: int = 36) -> str:
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    step = width / max(len(values) - 1, 1)
    points = " ".join(f"{i * step:.1f},{height - 3 - (v - lo) / span * (height - 6):.1f}"
                      for i, v in enumerate(values))
    return (f'<svg class="cnr-spark" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
            f'aria-hidden="true"><polyline points="{points}" fill="none" stroke="{color}" '
            f'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/></svg>')


# ---------- page pieces ----------

def header(docs: list[dict]) -> None:
    prices = load_prices()
    newest = max(d["published_dt"] for d in docs)
    fetched = datetime.fromisoformat(prices["fetched_at"])
    stale = datetime.now(UTC) - newest > STALE_AFTER
    st.html(f"""
      <div class="cnr-brand"><div class="cnr-logo"></div>
        <p class="cnr-title">Crypto Narrative RAG</p></div>
      <p class="cnr-tagline">What's moving crypto, with sources. Coincidence, not causation.</p>
      <div class="cnr-fresh"><span class="cnr-dot{' stale' if stale else ''}"></span>
        News through {day_label(newest)} · {len(docs)} articles ·
        Prices updated {day_label(fetched)}, {fetched:%H:%M} UTC
        {'· <b>run ingest.py to refresh</b>' if stale else ''}</div>
    """)


def notice(kind: str, icon: str, text: str) -> None:
    st.html(f'<div class="cnr-bar {kind}"><span class="icon">{icon}</span><span>{text}</span></div>')


def chips(citations: list[dict]) -> str:
    out = []
    for c in citations:
        out.append(
            f'<a class="cnr-chip" href="{esc(c["url"])}" target="_blank" rel="noopener" '
            f'title="{esc(c["title"])}"><b>{c["n"]}</b><span class="src">{esc(c["source"])}</span>'
            f'<span class="date">{day_label(date.fromisoformat(c["date"][:10]))}</span></a>')
    return '<div class="cnr-chips">' + "".join(out) + "</div>"


def price_cards(prices: pd.DataFrame) -> None:
    cards = []
    for coin, part in prices.groupby("coin", sort=True):
        first, last = part.iloc[0], part.iloc[-1]
        change = (last["price_usd"] / first["price_usd"] - 1) * 100
        color = COIN_COLORS.get(coin, "#888888")
        cards.append(f"""
          <div class="cnr-price"><div>
            <div class="cnr-coin"><span class="cnr-swatch" style="background:{color}"></span>{coin}</div>
            <div class="cnr-big">{esc(money(last["price_usd"]))}</div>
            <div class="cnr-sub">{pct_html(change)} since {day_label(first["time"])} ·
              as of {day_label(last["time"])}, {last["time"]:%H:%M} UTC</div>
          </div>{sparkline(part["price_usd"].tolist(), color)}</div>""")
    st.html('<div class="cnr-prices">' + "".join(cards) + "</div>")


def moves_table(start: date, end: date) -> None:
    lo, hi = bounds(start, end)
    moves = daily_moves(load_prices(), lo, hi)
    if not moves:
        st.caption("No daily moves in this range.")
        return
    gaps, per_day = coverage_gaps(moves, lo, hi)
    gap_days = {g["date"] for g in gaps}
    by_day: dict[str, dict] = {}
    for m in moves:
        by_day.setdefault(m["date"], {})[m["coin"]] = m
    coins = sorted({m["coin"] for m in moves})
    head = "".join(f'<th class="num">{c}</th>' for c in coins)
    rows = []
    for day in sorted(by_day, reverse=True):
        cells = "".join(
            f'<td class="num">{pct_html(by_day[day][c]["change_pct"]) if c in by_day[day] else "–"}</td>'
            for c in coins)
        partial = any(m["partial"] for m in by_day[day].values())
        tags = ('<span class="cnr-tag plain">so far</span>' if partial else "") + \
               ('<span class="cnr-tag">big move, no coverage</span>' if day in gap_days else "")
        rows.append(f"<tr><td>{day_label(date.fromisoformat(day))}{tags}</td>{cells}"
                    f'<td class="num">{per_day[day]}</td></tr>')
    st.html(f'<table class="cnr-table"><thead><tr><th>Day (UTC)</th>{head}'
            f'<th class="num">Articles</th></tr></thead><tbody>{"".join(rows)}</tbody></table>')


def source_rows(items: list[dict], scored: bool) -> str:
    head = ('<div class="cnr-src-head"><span>#</span><span>Headline</span>'
            '<span title="Cosine similarity between the question and the article (0–1). '
            'Below 0.3 for every article, the app answers &quot;No relevant coverage&quot;.">'
            'Relevance</span></div>') if scored else ""
    rows = []
    for i, a in enumerate(items, 1):
        when = datetime.fromisoformat(a["date"])
        cited = f'<span class="cnr-cited">Cited [{a["n"]}]</span>' if a.get("n") else ""
        score = ""
        if scored:
            width = max(0.0, min(1.0, a["raw_sim"])) * 100
            score = (f'<div class="cnr-score"><div class="cnr-meter"><div class="cnr-track">'
                     f'<div class="cnr-fill" style="width:{width:.0f}%"></div></div>{a["raw_sim"]:.2f}</div>'
                     f'<div class="cnr-rrf" title="Rank-fusion score used for ordering (BM25 + vector, '
                     f'plus recency)">rank score {a["score"]:.4f}</div></div>')
        rows.append(
            f'<div class="cnr-src"><span class="cnr-rank">{i}</span><div>'
            f'<a href="{esc(a["url"])}" target="_blank" rel="noopener">{esc(a["title"])}</a>'
            f'<div class="cnr-meta"><span>{esc(a["source"])}</span><span>·</span>'
            f'<span>{day_label(when)}, {when:%H:%M} UTC</span>{cited}</div></div>{score}</div>')
    if not scored:  # no score column: let the headline take the space
        rows = [r.replace('class="cnr-src"', 'class="cnr-src" style="grid-template-columns:2rem 1fr"')
                for r in rows]
    return head + "".join(rows)


def ask(question: str, start: date, end: date) -> None:
    with st.spinner("Searching articles and asking Claude…"):
        try:
            st.session_state["result"] = answer(question, start.isoformat(), end.isoformat())
            st.session_state["asked"] = question
            st.session_state["range"] = (start, end)
        except Exception as e:  # show any failure (missing key, network) in the page
            st.session_state.pop("result", None)
            st.error(str(e))


def use_example(q: str) -> None:
    st.session_state["question"] = q
    st.session_state["run_example"] = True


# ---------- page ----------

st.html(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>")

docs, _ = load_index()
today = datetime.now(UTC).date()

top_left, top_right = st.columns([3, 1.25], vertical_alignment="bottom")
with top_left:
    header(docs)
with top_right:
    picked = st.date_input("Date range (UTC)", value=(today - timedelta(days=DEFAULT_DAYS), today),
                           max_value=today, format="YYYY-MM-DD")
if isinstance(picked, (tuple, list)) and len(picked) == 2:
    start, end = picked
else:  # mid-selection: keep the default window
    start, end = today - timedelta(days=DEFAULT_DAYS), today

st.session_state.setdefault("question", EXAMPLES[0])
tab_ask, tab_market, tab_sources = st.tabs(["Ask", "Market", "Sources"])

# ---- Ask ----
with tab_ask:
    with st.container(key="ask_card"), st.form("ask", border=False):
        q_col, b_col = st.columns([5, 1], vertical_alignment="bottom")
        question = q_col.text_input("Question", key="question",
                                    placeholder="Ask about the news behind this week's prices")
        submitted = b_col.form_submit_button("Ask →", type="primary", width="stretch")

    if st.session_state.pop("run_example", False) or (submitted and question.strip()):
        ask(st.session_state["question"], start, end)

    result = st.session_state.get("result")
    if not result:
        st.html('<p class="cnr-empty">Try one of these:</p>')
        cols = st.columns(len(EXAMPLES))
        for col, q in zip(cols, EXAMPLES, strict=True):
            col.button(q, on_click=use_example, args=(q,), width="stretch")
    else:
        a_start, a_end = st.session_state["range"]
        if (a_start, a_end) != (start, end):
            notice("muted", "↺", f"This answer covers {day_label(a_start)} – {day_label(a_end)}. "
                                 "Ask again to use the new date range.")
        for w in result["warnings"]:
            notice("warn", "!", esc(w))
        if result["coverage_gaps"]:
            gaps = ", ".join(
                f"{g['coin']} {g['change_pct']:+.1f}% on {day_label(date.fromisoformat(g['date']))}"
                for g in result["coverage_gaps"]
            )
            notice("info", "i", f"No articles for these big price moves: {esc(gaps)}")

        if result["model"] is None or result.get("declined"):
            # "No relevant coverage" (Claude not called) or a refusal: a quiet card.
            with st.container(key="notice_card"):
                st.html('<p class="cnr-label">No answer</p>')
                st.markdown(result["answer"].replace("$", r"\$"))
        else:
            with st.container(key="answer_card"):
                st.html(f'<p class="cnr-label">Answer · {esc(st.session_state["asked"])}</p>')
                st.markdown(to_markdown(result["answer"], result["citations"]))
                if result["citations"]:
                    st.html('<p class="cnr-label" style="margin-top:.6rem">Sources</p>'
                            + chips(result["citations"]))

        prices = price_frame(a_start, a_end)
        if not prices.empty:
            with st.container(key="chart_card"):
                st.html('<p class="cnr-label">BTC and ETH over the answer\'s range · '
                        '% change from the first day · dotted lines mark cited articles</p>')
                arts = article_frame(a_start, a_end, result["citations"])
                st.plotly_chart(price_figure(prices, arts, compact=True), config=PLOT_CONFIG,
                                width="stretch", theme="streamlit")

# ---- Market ----
with tab_market:
    prices = price_frame(start, end)
    if prices.empty:
        notice("muted", "i", "No price data for this range. Run <code>python ingest.py</code>.")
    else:
        result = st.session_state.get("result")
        price_cards(prices)
        with st.container(key="market_chart_card"):
            st.html('<p class="cnr-label">% change since the start of the range</p>')
            arts = article_frame(start, end, result["citations"] if result else [])
            st.plotly_chart(price_figure(prices, arts, compact=False), config=PLOT_CONFIG,
                            width="stretch", theme="streamlit")
            st.caption("Strip below the chart: one tick per article, by outlet. Diamonds and dotted "
                       "lines mark articles cited in the current answer. Hover for headlines. "
                       "Prices: CoinGecko, daily at 00:00 UTC plus the latest reading.")
        with st.container(key="moves_card"):
            st.html('<p class="cnr-label">Daily moves · 00:00 to 00:00 UTC</p>')
            moves_table(start, end)

# ---- Sources ----
with tab_sources:
    result = st.session_state.get("result")
    in_range = article_frame(start, end, result["citations"] if result else [])
    views = ["All in range"]
    if result and result["articles"]:
        views.insert(0, "Retrieved for this answer")
    view = st.segmented_control("Show", views, default=views[0], label_visibility="collapsed") or views[0]

    with st.container(key="sources_card"):
        if view == "Retrieved for this answer":
            cited = {c["url"]: c["n"] for c in result["citations"]}
            items = [{**a, "n": cited.get(a["url"])} for a in result["articles"]]
            st.html(f'<p class="cnr-label">{len(items)} articles retrieved for '
                    f'“{esc(st.session_state["asked"])}” · ranked by rank fusion (BM25 + embeddings)</p>'
                    + source_rows(items, scored=True))
        elif in_range.empty:
            notice("muted", "i", "No articles in this date range.")
        else:
            items = [{"title": r.title, "source": r.source, "url": r.url,
                      "date": r.time.isoformat(), "n": None if pd.isna(r.n) else int(r.n)}
                     for r in in_range.itertuples()]
            st.html(f'<p class="cnr-label">{len(items)} articles from {day_label(start)} to '
                    f'{day_label(end)} · newest first</p>' + source_rows(items, scored=False))

st.html('<p class="cnr-foot">News: CoinDesk, Cointelegraph, Decrypt (RSS) · Prices: CoinGecko · '
        "Answers: Claude. Articles are shown alongside price moves; timing is not proof of cause.</p>")
