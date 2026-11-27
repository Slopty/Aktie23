"""Aktieanalys – visar aktuell kurs och ett resonemang om köp/håll/sälj.

Starta med:  streamlit run app.py
"""
import streamlit as st
import yfinance as yf

from analys import (combine, fundamentals, indicators, news_sentiment, num,
                    parse_news, summary_text, technical, verdict)

st.set_page_config(page_title="Aktieanalys", page_icon="📈", layout="wide")

LABELS = {"fund": "Fundamenta", "tech": "Teknik", "news": "Nyheter"}
PERIOD_DAYS = {"6 månader": 126, "1 år": 252, "2 år": 504}


@st.cache_data(ttl=120, show_spinner=False)
def fetch(ticker: str):
    t = yf.Ticker(ticker)
    hist = t.history(period="2y", auto_adjust=True)
    try:
        info = t.info or {}
    except Exception:
        info = {}
    try:
        news = t.news or []
    except Exception:
        news = []
    return info, hist, news


# ---------- Sidopanel ----------
st.sidebar.header("Inställningar")
ticker = st.sidebar.text_input("Ticker", "MU").strip().upper()
period = st.sidebar.selectbox("Diagramperiod", list(PERIOD_DAYS), index=1)
st.sidebar.subheader("Vikter")
weights = {
    "fund": st.sidebar.slider("Fundamenta", 0.0, 1.0, 0.4, 0.05),
    "tech": st.sidebar.slider("Teknik", 0.0, 1.0, 0.4, 0.05),
    "news": st.sidebar.slider("Nyheter", 0.0, 1.0, 0.2, 0.05),
}
st.sidebar.caption("Svenska aktier har suffix, t.ex. VOLV-B.ST. Amerikanska: AAPL, MU, PLTR.")

st.title("📈 Aktieanalys")

if not ticker:
    st.info("Skriv in en ticker i sidopanelen.")
    st.stop()

with st.spinner(f"Hämtar data för {ticker}..."):
    info, hist, raw_news = fetch(ticker)

if hist.empty:
    st.error(f"Hittade ingen kursdata för '{ticker}'. Kontrollera tickern.")
    st.stop()

close = hist["Close"].dropna()
price = num(info.get("currentPrice")) or num(info.get("regularMarketPrice")) or float(close.iloc[-1])
prev = num(info.get("previousClose")) or (float(close.iloc[-2]) if len(close) > 1 else price)
currency = info.get("currency", "")
name = info.get("longName") or info.get("shortName") or ticker

# ---------- Analys ----------
ind = indicators(close)
modules = {}
modules["fund"] = fundamentals(info, price)
modules["tech"] = technical(ind)
n_score, n_reasons, tagged_news = news_sentiment(parse_news(raw_news))
modules["news"] = (n_score, n_reasons)

total = combine({k: v[0] for k, v in modules.items()}, weights)
v = verdict(total)

# ---------- Överst: kurs + beslut ----------
st.subheader(f"{name} ({ticker})")
c1, c2, c3 = st.columns(3)
c1.metric("Aktuell kurs", f"{price:,.2f} {currency}", f"{price - prev:+.2f} ({(price - prev) / prev * 100:+.2f} %)")
c2.metric("Totalpoäng", f"{total:+.2f}", help="Skala −2 (stark sälj) till +2 (stark köp)")
with c3:
    st.markdown("**Bedömning**")
    {"KÖP": st.success, "SÄLJ": st.error, "HÅLL": st.warning}[v](f"### {v}")

# ---------- Diagram ----------
days = PERIOD_DAYS[period]
st.line_chart(ind[["Kurs", "SMA50", "SMA200"]].tail(days))

# ---------- Resonemang ----------
st.header("Resonemang")
st.markdown(summary_text(name, total, v, modules, weights, LABELS))

st.subheader("Detaljer per område")
for key, (score, reasons) in modules.items():
    with st.expander(f"{LABELS[key]} – poäng {score:+.1f}", expanded=(key == "fund")):
        for text, pts in reasons:
            icon = "✅" if pts > 0 else "⚠️" if pts < 0 else "➖"
            st.markdown(f"{icon} {text} *({pts:+.1f})*")

if tagged_news:
    with st.expander("Senaste nyheter"):
        for n in tagged_news:
            icon = {1: "🟢", -1: "🔴", 0: "⚪"}[n["label"]]
            st.markdown(f"{icon} [{n['title']}]({n['url']})" if n["url"] else f"{icon} {n['title']}")

st.caption("Beslutsstöd baserat på enkla regler och data från Yahoo Finance. Inte finansiell rådgivning.")
