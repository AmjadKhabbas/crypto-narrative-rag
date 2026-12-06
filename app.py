"""Streamlit UI. Run with:  streamlit run app.py"""

from __future__ import annotations

import re
from datetime import UTC, date, datetime, timedelta

import altair as alt
import pandas as pd
import streamlit as st

from answer import answer, load_prices
from retrieve import load_index

st.set_page_config(page_title="Crypto Narrative RAG", layout="wide")


def to_markdown(text: str, citations: list[dict]) -> str:
    """Turn [n] markers into links and escape $ (Streamlit reads $...$ as math)."""
    urls = {c["n"]: c["url"] for c in citations}
    text = text.replace("$", r"\$")
    return re.sub(r"\[(\d+)\]", lambda m: f"[[{m.group(1)}]]({urls[int(m.group(1))]})"
                  if int(m.group(1)) in urls else m.group(0), text)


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
             "cited": f"[{cited[d['url']]}]" if d["url"] in cited else ""}
            for d in docs if start <= d["published_dt"].date() <= end]
    return pd.DataFrame(rows)


def price_chart(prices: pd.DataFrame, articles: pd.DataFrame) -> alt.Chart:
    lines = alt.Chart(prices).mark_line(point=True).encode(
        # One label per day ("Dec 3"); prices are daily, so no hour ticks.
        x=alt.X("time:T", title=None,
                axis=alt.Axis(format="%b %-d", tickCount={"interval": "day", "step": 1}, labelAngle=0)),
        y=alt.Y("change_pct:Q", title="% change since start of range"),
        color=alt.Color("coin:N", title=None),
        tooltip=["coin", alt.Tooltip("time:T", format="%b %d %H:%M"),
                 alt.Tooltip("price_usd:Q", format="$,.2f"), "change_pct"],
    )
    layers = [lines]
    if not articles.empty:
        # Every article in the range: a light tick along the bottom.
        layers.append(alt.Chart(articles).mark_tick(opacity=0.35, thickness=1, size=14).encode(
            x="time:T", y=alt.value(290),
            tooltip=["title", "source", alt.Tooltip("time:T", format="%b %d %H:%M")],
        ))
        cited = articles[articles["cited"] != ""]
        if not cited.empty:
            # Cited articles: a dashed line with its citation number.
            layers.append(alt.Chart(cited).mark_rule(strokeDash=[4, 3], color="gray").encode(
                x="time:T", tooltip=["cited", "title", "source", alt.Tooltip("time:T", format="%b %d %H:%M")],
            ))
            layers.append(alt.Chart(cited).mark_text(dy=-140, fontSize=11, color="gray").encode(
                x="time:T", text="cited",
            ))
    return alt.layer(*layers).properties(height=300)


# ---------- page ----------

st.title("What's driving crypto?")
st.caption("Answers from recent CoinDesk, Cointelegraph and Decrypt articles plus CoinGecko prices. "
           "News is shown alongside price moves; timing is not proof of cause.")

today = datetime.now(UTC).date()
with st.form("ask"):
    question = st.text_input("Question", value="What's driving crypto this week?")
    picked = st.date_input("Date range (UTC)", value=(today - timedelta(days=7), today), max_value=today)
    submitted = st.form_submit_button("Ask")

if isinstance(picked, (tuple, list)) and picked:
    start, end = picked[0], picked[-1]
else:  # the picker is mid-selection or empty
    start, end = today - timedelta(days=7), today

if submitted and question.strip():
    with st.spinner("Searching articles and asking Claude..."):
        try:
            st.session_state["result"] = answer(question, start.isoformat(), end.isoformat())
            st.session_state["range"] = (start, end)
        except Exception as e:  # show any failure (missing key, network) in the page
            st.session_state.pop("result", None)
            st.error(str(e))

result = st.session_state.get("result")
if result:
    start, end = st.session_state["range"]
    st.subheader("Answer")
    for w in result["warnings"]:
        st.warning(w)
    if result.get("declined"):
        st.warning(result["answer"])
    else:
        st.markdown(to_markdown(result["answer"], result["citations"]))
    if result["citations"]:
        st.markdown("**Sources**")
        for c in result["citations"]:
            line = f"{c['n']}. [{c['title']}]({c['url']}) · {c['source']}, {c['date'][:10]}"
            st.markdown(line.replace("$", r"\$"))
    if result["coverage_gaps"]:
        st.info("No articles for these big price moves: " + ", ".join(
            f"{g['coin']} {g['change_pct']:+.1f}% on {g['date']}" for g in result["coverage_gaps"]))

st.subheader("BTC and ETH prices")
prices = price_frame(start, end)
if prices.empty:
    st.write("No price data for this range. Run `python ingest.py`.")
else:
    articles = article_frame(start, end, result["citations"] if result else [])
    st.altair_chart(price_chart(prices, articles), width="stretch")
    st.caption("Ticks along the bottom mark every article in the range; dashed lines mark cited articles. "
               "Prices: CoinGecko, daily at 00:00 UTC plus the latest reading.")

if result:
    with st.expander(f"Retrieved articles ({len(result['articles'])})"):
        cited = {c["url"]: c["n"] for c in result["citations"]}
        st.dataframe(
            pd.DataFrame([{
                "#": i, "cited": "yes" if a["url"] in cited else "", "title": a["title"],
                "source": a["source"], "date": a["date"][:16].replace("T", " "),
                "score": a["score"], "raw_sim": a["raw_sim"], "url": a["url"],
            } for i, a in enumerate(result["articles"], 1)]),
            column_config={"url": st.column_config.LinkColumn("link", display_text="open")},
            hide_index=True, width="stretch",
        )
