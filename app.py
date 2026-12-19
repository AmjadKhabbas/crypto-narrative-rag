"""Streamlit UI. Run with:  streamlit run app.py

Presentation only: retrieval, answering and the price/coverage calculations live in
retrieve.py and answer.py. Styles are in styles.css and .streamlit/config.toml.
"""

from __future__ import annotations

import html
import logging
import re
import textwrap
import time as clock
from datetime import UTC, date, datetime, time, timedelta
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from agent import run_agent
from answer import (
    FALLBACK_WARNING,
    MIN_RAW_SIM,
    answer,
    biggest_down_day,
    coverage_gaps,
    daily_moves,
    load_prices,
)
from retrieve import load_index

st.set_page_config(page_title="Crypto Narrative RAG", page_icon="◆", layout="wide")

CSS_PATH = Path(__file__).with_name("styles.css")
COIN_COLORS = {"BTC": "#F47230", "ETH": "#2F86E8"}   # same in every chart and card
CITED_COLOR = "#8A8A8A"                              # neutral, so it never reads as a coin
TICK_COLOR = "rgba(128,128,128,0.55)"
DOWN = "#D93636"                                    # falls, the biggest-day bubble
DOWN_SHADE = "rgba(217,54,54,0.10)"                 # band behind the biggest BTC fall
BUBBLE_DARK = "#20242C"                             # other day bubbles
BUBBLE_EDGE = "rgba(255,255,255,0.28)"
BUBBLE_LINE = "rgba(128,128,128,0.7)"
DEFAULT_DAYS = 7
STALE_AFTER = timedelta(days=2)
EXAMPLES = [
    "What's driving crypto over the past week?",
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


AGENT_FALLBACK = "Agent failed; answered with a single search instead."


# ---------- data for the page ----------

def price_frame(start: date, end: date) -> pd.DataFrame:
    rows = []
    close_day = (end + timedelta(days=1)).isoformat()
    for coin, points in load_prices()["coins"].items():
        # Day D runs from D 00:00 to D+1 00:00, so include the close of the range's last day.
        points = [p for p in points if start <= date.fromisoformat(p["date"]) <= end
                  or (p["date"] == close_day and p["time"][11:16] == "00:00")]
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
    oldest = min(d["published_dt"] for d in docs)
    fetched = datetime.fromisoformat(prices["fetched_at"])
    stale = datetime.now(UTC) - newest > STALE_AFTER
    st.html(f"""
      <div class="cnr-brand"><div class="cnr-logo"></div>
        <p class="cnr-title">Crypto Narrative RAG</p></div>
      <p class="cnr-tagline">What's moving crypto, with sources. Coincidence, not causation.</p>
      <div class="cnr-fresh"><span class="cnr-dot{' stale' if stale else ''}"></span>
        News {day_label(oldest)} to {day_label(newest)} · {len(docs)} articles stored ·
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


# ---------- Ask tab pieces ----------

def range_moves(start: date, end: date) -> list[dict]:
    lo, hi = bounds(start, end)
    return daily_moves(load_prices(), lo, hi)


def hero(prices: pd.DataFrame, start: date, end: date, n_articles: int, is_default: bool,
         range_label: str | None = None) -> None:
    scope = "Answer range" if range_label else ("This week" if is_default else "Selected range")
    eyebrow = f"{scope} · {day_label(start)} – {day_label(end)} · {n_articles} articles"
    parts = []
    for coin, name in (("BTC", "Bitcoin"), ("ETH", "Ether")):
        part = prices[prices["coin"] == coin] if not prices.empty else prices
        if part.empty:
            continue
        change = (part.iloc[-1]["price_usd"] / part.iloc[0]["price_usd"] - 1) * 100
        parts.append(f"{name} {pct_html(change)}.")
    headline = " ".join(parts) or "No price data for this range."
    st.html(f'<div class="cnr-hero"><p class="cnr-eyebrow">{esc(eyebrow)}</p>'
            f'<p class="cnr-headline">{headline}</p>'
            + (f'<p class="cnr-range"><span>Range</span>{esc(range_label)}</p>' if range_label else "")
            + '<p class="cnr-lede">What the news reported each day. Timing is shown, not proven cause.</p>'
            "</div>")


def wrap_note(text: str, width: int = 22) -> str:
    return "<br>".join(html.escape(line) for line in textwrap.wrap(text, width)) or "&nbsp;"


def cite_label(nums: list[int]) -> str:
    return "".join(f"[{n}]" for n in nums)


def ask_figure(prices: pd.DataFrame, days: list[dict], selected: str | None,
               shade_day: str | None) -> go.Figure:
    """% change since the start of the range, the biggest BTC down day shaded, and a
    bubble per answered day (note + citations) with a dashed line down to BTC."""
    fig = go.Figure()
    for coin, part in prices.groupby("coin", sort=True):
        color = COIN_COLORS.get(coin, "#888888")
        fig.add_trace(go.Scatter(
            x=part["time"], y=part["change_pct"], name=coin, mode="lines",
            line={"color": color, "width": 2.4}, customdata=part["price_usd"],
            hovertemplate=f"{coin}  %{{customdata:$,.2f}}  (%{{y:+.2f}}%)<extra></extra>",
        ))
        last = part.iloc[-1]
        fig.add_annotation(x=last["time"], y=last["change_pct"], text=f"<b>{coin}</b>",
                           showarrow=False, xanchor="left", xshift=8, font={"size": 12, "color": color})

    lo, hi = prices["change_pct"].min(), prices["change_pct"].max()
    pad = max(1.0, (hi - lo) * 0.12)
    y_range = [lo - pad, hi + pad]

    if shade_day:
        x0 = pd.Timestamp(shade_day, tz="UTC")
        fig.add_vrect(x0=x0, x1=x0 + pd.Timedelta(days=1), fillcolor=DOWN_SHADE, line_width=0, layer="below")
        fig.add_annotation(x=x0 + pd.Timedelta(hours=12), y=0, yref="paper", yanchor="bottom", yshift=4,
                           text="Biggest BTC fall", showarrow=False, font={"size": 10, "color": DOWN})

    btc = prices[prices["coin"] == "BTC"]
    if days and not btc.empty:
        bx = np.array([t.timestamp() for t in btc["time"]])  # seconds: unit-safe across pandas versions
        by = btc["change_pct"].to_numpy()
        stagger = len(days) > 2  # alternate bubbles between two rows so neighbours never overlap
        xs, ys, dates, sizes, fills, rims = [], [], [], [], [], []
        for i, d in enumerate(days):
            x = pd.Timestamp(d["date"], tz="UTC") + pd.Timedelta(hours=12)
            y = float(np.interp(x.timestamp(), bx, by))
            big = d["date"] == shade_day
            is_sel = d["date"] == selected
            fig.add_shape(type="line", x0=x, x1=x, y0=y, y1=y_range[1], xref="x", yref="y",
                          line={"dash": "dash", "width": 1.2, "color": DOWN if big else BUBBLE_LINE})
            head = f"<b>{day_label(date.fromisoformat(d['date']))}</b>"
            if d["citations"]:
                head += f"  {cite_label(d['citations'])}"
            fig.add_annotation(
                x=x, y=1, xref="x", yref="paper", yanchor="bottom",
                yshift=8 + (58 if stagger and i % 2 else 0),
                text=f"{head}<br>{wrap_note(d['note'])}", showarrow=False, align="left",
                bgcolor=DOWN if big else BUBBLE_DARK, bordercolor=DOWN if big else BUBBLE_EDGE,
                borderwidth=2 if is_sel else 1, borderpad=6, font={"size": 11, "color": "#ffffff"},
            )
            xs.append(x)
            ys.append(y)
            dates.append(d["date"])
            sizes.append(15 if is_sel else 11)
            fills.append((DOWN if big else COIN_COLORS["BTC"]) if is_sel else "#ffffff")
            rims.append(DOWN if big else COIN_COLORS["BTC"])
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers", name="Days", customdata=dates, showlegend=False,
            marker={"size": sizes, "color": fills, "line": {"width": 2, "color": rims}},
            hovertemplate="%{customdata}: click to show this day<extra></extra>",
        ))
        top = 150 if stagger else 92
    else:
        top = 34

    start = prices["time"].min().normalize()
    end = prices["time"].max()
    fig.update_xaxes(type="date", range=[start - pd.Timedelta(hours=3), end + pd.Timedelta(hours=14)],
                     dtick=86_400_000, tickformat="%b %-d", hoverformat="%b %-d, %H:%M UTC",
                     showgrid=False, fixedrange=True)
    fig.update_yaxes(range=y_range, ticksuffix="%", zeroline=True, zerolinewidth=1, fixedrange=True,
                     zerolinecolor="rgba(128,128,128,0.45)", gridcolor="rgba(128,128,128,0.15)")
    fig.update_layout(
        height=340 + top, margin={"l": 8, "r": 46, "t": top, "b": 8},
        hovermode="closest", hoverlabel={"font_size": 12}, dragmode=False, showlegend=False,
        font={"family": "Inter, sans-serif"},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def summary_html(text: str, urls: dict[int, str]) -> str:
    out = esc(text)
    return re.sub(r"\[(\d+)\]", lambda m: (f'<a class="cnr-ref" href="{esc(urls[int(m.group(1))])}" '
                                           f'target="_blank" rel="noopener">[{m.group(1)}]</a>')
                  if int(m.group(1)) in urls else m.group(0), out)


def badge(coin: str, value: float | None) -> str:
    if value is None:
        return ""
    arrow, cls = ("▲", "up") if value >= 0 else ("▼", "down")
    return f'<span class="cnr-badge {cls}">{coin} {arrow} {abs(value):.1f}%</span>'


VERDICT_LABEL = {"supported": "✓ Matches sources", "partial": "Partly supported",
                 "unsupported": "Not in sources"}


def verdict_tag(verification: dict | None, day: str) -> str:
    """The worst verdict among the day's claims, with the checker's reasons on hover."""
    if not verification or "by_day" not in verification or day not in verification["by_day"]:
        return ""
    v = verification["by_day"][day]
    reasons = " · ".join(c["reason"] for c in verification["claims"]
                         if c["date"] == day and c["verdict"] != "supported")
    title = f' title="{esc(reasons)}"' if reasons else ""
    return f'<span class="cnr-verdict {v}"{title}>{VERDICT_LABEL[v]}</span>'


def timeline(structured: dict, citations: list[dict], selected: str | None, shade_day: str | None,
             verification: dict | None = None) -> str:
    by_n = {c["n"]: c for c in citations}
    urls = {n: c["url"] for n, c in by_n.items()}
    cards = []
    for d in structured["days"]:
        day = date.fromisoformat(d["date"])
        classes = ["cnr-day"] + (["selected"] if d["date"] == selected else [])
        classes += ["gap"] if d["gap"] else []
        tags = ""
        if d["date"] == selected:
            tags += '<span class="cnr-sel">Selected on chart</span>'
        if d["date"] == shade_day:
            tags += '<span class="cnr-bigtag">Biggest BTC fall</span>'
        tags += verdict_tag(verification, d["date"])
        cites = [by_n[n] for n in d["citations"] if n in by_n]
        cards.append(
            f'<div class="{" ".join(classes)}"><div class="cnr-day-head">'
            f'<span class="cnr-day-date">{day:%a}, {day_label(day)}</span>'
            f'{badge("BTC", d["btc_pct"])}{badge("ETH", d["eth_pct"])}{tags}</div>'
            f'<p class="cnr-day-text">{summary_html(d["summary"], urls)}</p>'
            f'{chips(cites) if cites else ""}</div>')
    return '<div class="cnr-timeline">' + "".join(cards) + "</div>"


def check_rows(result: dict) -> str:
    warnings = result["warnings"]
    rows = []

    def row(state: str, title: str, text: str) -> None:
        mark = {"ok": "✓", "warn": "!", "info": "i"}[state]
        rows.append(f'<li class="{state}"><span class="mark">{mark}</span><div><b>{esc(title)}</b>'
                    f"<span>{text}</span></div></li>")

    if result.get("structured") is None and FALLBACK_WARNING in warnings:
        row("warn", "Format", "Claude's structured reply was invalid twice, "
                              "so this is the plain-text answer.")
    bad = [w for w in warnings if "do not exist" in w]
    n = len(result["citations"])
    if bad:
        row("warn", "Citations", f"{n} valid sources. {esc(' '.join(bad))}; those numbers were removed.")
    else:
        row("ok", "Citations", f"{n} source{'s' if n != 1 else ''} cited, each one a retrieved article.")
    causal = [w.split(": ", 1)[1] for w in warnings if "causal wording" in w]
    if causal:
        row("warn", "Causal wording", f"Flagged: {esc(', '.join(causal))}.")
    else:
        row("ok", "Causal wording", "None of the banned causal phrases appear.")
    gaps = result["coverage_gaps"]
    if gaps:
        days = sorted({g["date"] for g in gaps})
        listed = ", ".join(day_label(date.fromisoformat(d)) for d in days)
        row("info", "Coverage", f"Big price moves with no articles: {esc(listed)}. "
                                "Shown as gaps, not explained.")
    else:
        row("ok", "Coverage", "Every big price move has articles.")
    v = result.get("verification")
    if v and "error" in v:
        row("warn", "Claims vs sources", f"Claim check unavailable ({esc(v['error'])}); the answer "
                                         "is shown unchecked.")
    elif v:
        n, total = v["counts"], sum(v["counts"].values())
        revision = ""
        if v["revised"]:
            b = v["before"]
            revision = (f" One revision: {b['unsupported']} unsupported and {b['partial']} partly "
                        f"supported before, {n['unsupported']} and {n['partial']} after.")
        elif v["revision_tried"]:
            revision = " A revision was tried and discarded: it was not better."
        if n["partial"] or n["unsupported"]:
            items = "".join(f"<li>{esc(c['text'])} <i>({VERDICT_LABEL[c['verdict']].lower()}: "
                            f"{esc(c['reason'])})</i></li>"
                            for c in v["claims"] if c["verdict"] != "supported")
            row("warn", "Claims vs sources",
                f"{total} claims checked against their articles: {n['supported']} supported, "
                f"{n['partial']} partly supported, {n['unsupported']} not supported.{revision}"
                f'<ul class="cnr-fixes">{items}</ul>')
        else:
            row("ok", "Claims vs sources", f"{total} claim{'s' * (total != 1)} checked against the "
                                           f"articles they cite: all supported.{revision}")
    top = max((a["raw_sim"] for a in result["articles"]), default=0.0)
    row("ok", "Relevance", f"Best match {top:.2f} (answers need at least {MIN_RAW_SIM:.2f}).")
    if result.get("adjustments"):
        items = "".join(f"<li>{esc(a)}</li>" for a in result["adjustments"])
        row("info", "Automatic fixes", f"{len(result['adjustments'])} made to Claude's reply:"
                                       f'<ul class="cnr-fixes">{items}</ul>')
    elif result.get("structured") is not None:
        row("ok", "Prices", "Daily % figures checked against CoinGecko.")
    return ('<p class="cnr-checks-title">How this answer was checked</p>'
            '<ul class="cnr-checks">' + "".join(rows) + "</ul>")


def short_args(args: dict) -> str:
    parts = []
    for k, v in args.items():
        v = str(v)
        parts.append(esc(f'"{v[:40]}…"' if len(v) > 40 else (f'"{v}"' if k in ("text", "query", "description")
                                                              else v)))
    return ", ".join(parts)


def agent_steps(result: dict) -> str:
    info = result.get("agent")
    if not info:
        return ""
    items = []
    for s in info["steps"]:
        state = "auto" if s["auto"] else ("ok" if s["ok"] else "err")
        who = "added by the app" if s["auto"] else ""
        items.append(f'<li class="{state}"><span class="num">{s["n"]}</span><div>'
                     f'<code>{esc(s["tool"])}({short_args(s["input"])})</code>'
                     f'<span>→ {esc(s["summary"])}{" · " + who if who else ""}</span></div></li>')
    cap = f'{info["tool_calls"]} of {info["max_tool_calls"]} tool calls'
    if info["refused_calls"]:
        cap += f', {info["refused_calls"]} refused at the cap'
    usage = result.get("usage") or {}
    meta = []
    if usage.get("calls"):
        meta.append(f'{usage["calls"]} Claude calls · ${usage["cost_usd"]:.3f}')
    if result.get("seconds") is not None:
        meta.append(f'{result["seconds"]:.1f}s')
    return (f'<p class="cnr-checks-title cnr-steps-title">Agent steps <small>{esc(cap)}</small></p>'
            f'<ol class="cnr-steps">{"".join(items)}</ol>'
            + (f'<p class="cnr-steps-meta">{esc(" · ".join(meta))}</p>' if meta else ""))


def day_button_label(day: str, days_by_date: dict[str, dict]) -> str:
    pct = days_by_date[day]["btc_pct"]
    move = "" if pct is None else f"  {'▲' if pct >= 0 else '▼'}{abs(pct):.1f}%"
    return f"{day_label(date.fromisoformat(day))}{move}"


# ---------- callbacks ----------

def ask(question: str, start: date, end: date) -> None:
    with st.spinner("Researching with tools and asking Claude…"):
        started = clock.perf_counter()
        try:
            try:
                result = run_agent(question, start, end)
            except RuntimeError:
                raise  # API problems (key, rate limit, network): show them
            except Exception:  # a bug in the agent: answer the direct way instead
                logging.getLogger("app").exception("Agent failed; using the direct path")
                result = answer(question, start.isoformat(), end.isoformat())
                result["warnings"].append(AGENT_FALLBACK)
            result["seconds"] = clock.perf_counter() - started
            window = result.get("window")
            st.session_state["result"] = result
            st.session_state["asked"] = question
            st.session_state["range"] = (
                (date.fromisoformat(window["start"]), date.fromisoformat(window["end"])) if window
                else (start, end))
            st.session_state["picker_at_ask"] = (start, end)
            st.session_state["answer_id"] = st.session_state.get("answer_id", 0) + 1
        except Exception as e:  # show any failure (missing key, network) in the page
            st.session_state.pop("result", None)
            st.error(str(e))


def request_ask() -> None:
    if st.session_state.get("question", "").strip():
        st.session_state["run_example"] = True


def use_example(q: str) -> None:
    st.session_state["question"] = q
    st.session_state["run_example"] = True


def pick_from_chart(chart_key: str, pick_key: str) -> None:
    points = st.session_state[chart_key].selection.get("points", [])
    for p in points:
        if isinstance(p.get("customdata"), str):  # only the day markers carry a date
            st.session_state[pick_key] = p["customdata"]
            return


def open_sources() -> None:
    st.session_state["main_tab"] = "Sources"


# ---------- page ----------

st.html(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>")

docs, _ = load_index()
today = datetime.now(UTC).date()
default_range = (today - timedelta(days=DEFAULT_DAYS), today)

top_left, top_right = st.columns([3, 1.25], vertical_alignment="bottom")
with top_left:
    header(docs)
with top_right:
    picked = st.date_input("Date range (UTC)", value=default_range, max_value=today, format="YYYY-MM-DD")
if isinstance(picked, (tuple, list)) and len(picked) == 2:
    start, end = picked
else:  # mid-selection: keep the default window
    start, end = default_range

st.session_state.setdefault("question", EXAMPLES[0])
tab_ask, tab_market, tab_sources = st.tabs(["Ask", "Market", "Sources"], key="main_tab", on_change="rerun")

# ---- Ask ----
if tab_ask.open:
    with tab_ask:
        # Ask first, so the hero and chart can show the range the answer resolved.
        if st.session_state.pop("run_example", False):
            ask(st.session_state["question"], start, end)
        result = st.session_state.get("result")
        h_start, h_end = st.session_state["range"] if result else (start, end)
        window = result.get("window") if result else None
        hero(price_frame(h_start, h_end), h_start, h_end, len(article_frame(h_start, h_end, [])),
             (h_start, h_end) == default_range, window["label"] if window else None)

        with st.container(key="ask_card"), st.form("ask", border=False):
            q_col, b_col = st.columns([5, 1], vertical_alignment="bottom")
            q_col.text_input("Question", key="question", label_visibility="collapsed",
                             placeholder="Ask about the news behind this week's prices, e.g. \"last month\"")
            b_col.form_submit_button("Ask →", type="primary", width="stretch", on_click=request_ask)

        if not result:
            st.html('<p class="cnr-empty">Try one of these:</p>')
            cols = st.columns(len(EXAMPLES))
            for col, q in zip(cols, EXAMPLES, strict=True):
                col.button(q, on_click=use_example, args=(q,), width="stretch")
            c_start, c_end = start, end
        else:
            c_start, c_end = st.session_state["range"]
            if st.session_state.get("picker_at_ask") != (start, end):
                notice("muted", "↺", f"This answer covers {day_label(c_start)} – {day_label(c_end)}. "
                                     "Ask again to use the new date range.")
            if AGENT_FALLBACK in result["warnings"]:
                notice("warn", "!", "The research agent failed, so this answer used a single search.")
            if FALLBACK_WARNING in result["warnings"]:
                notice("warn", "!", "Showing a plain-text answer: the structured reply was invalid twice.")

        structured = result.get("structured") if result else None
        days = structured["days"] if structured else []
        shade_day = result["biggest_down_day"] if result else biggest_down_day(range_moves(c_start, c_end))
        rid = st.session_state.get("answer_id", 0)
        pick_key = f"day_pick_{rid}"
        if days:
            dates = [d["date"] for d in days]
            default_day = shade_day if shade_day in dates else dates[0]
            if st.session_state.get(pick_key) not in dates:
                st.session_state[pick_key] = default_day
        selected = st.session_state.get(pick_key) if days else None

        prices = price_frame(c_start, c_end)
        if prices.empty:
            notice("muted", "i", "No price data for this range. Run <code>python ingest.py</code>.")
        else:
            with st.container(key="chart_card"):
                st.html('<p class="cnr-label">% change since the start of the range'
                        + (" · click a day to read it" if days else "") + "</p>")
                chart_key = f"ask_chart_{rid}"
                st.plotly_chart(ask_figure(prices, days, selected, shade_day), config=PLOT_CONFIG,
                                width="stretch", theme="streamlit", key=chart_key,
                                on_select=partial(pick_from_chart, chart_key, pick_key) if days else "ignore",
                                selection_mode="points")
                if days:
                    by_date = {d["date"]: d for d in days}
                    st.segmented_control("Day", [d["date"] for d in days], key=pick_key, required=True,
                                         format_func=lambda d: day_button_label(d, by_date),
                                         label_visibility="collapsed")

        if result and (result["model"] is None or result.get("declined")):
            # "No relevant coverage" (Claude not called) or a refusal: a quiet card.
            left, right = st.columns([1.75, 1], gap="large")
            with left, st.container(key="notice_card"):
                st.html('<p class="cnr-label">Prices only · no news coverage</p>' if result.get("price_only")
                        else '<p class="cnr-label">No answer</p>')
                st.markdown(result["answer"].replace("$", r"\$"))
            if result.get("agent"):
                with right, st.container(key="checks_card"):
                    st.html(agent_steps(result))
        elif result:
            left, right = st.columns([1.75, 1], gap="large")
            with left:
                if structured:
                    urls = {c["n"]: c["url"] for c in result["citations"]}
                    st.html(f'<p class="cnr-label">Answer · {esc(st.session_state["asked"])}</p>'
                            f'<p class="cnr-intro">{summary_html(structured["intro"], urls)}</p>'
                            + timeline(structured, result["citations"], selected, shade_day,
                                       result.get("verification"))
                            + f'<p class="cnr-closing">{summary_html(structured["closing"], urls)}</p>')
                else:
                    with st.container(key="answer_card"):
                        st.html(f'<p class="cnr-label">Answer · {esc(st.session_state["asked"])}</p>')
                        st.markdown(to_markdown(result["answer"], result["citations"]))
                        if result["citations"]:
                            st.html('<p class="cnr-label" style="margin-top:.6rem">Sources</p>'
                                    + chips(result["citations"]))
            with right, st.container(key="checks_card"):
                st.html(check_rows(result) + agent_steps(result))
                st.button("See every retrieved article →", key="to_sources", type="tertiary",
                          on_click=open_sources)

# ---- Market ----
if tab_market.open:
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
if tab_sources.open:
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
