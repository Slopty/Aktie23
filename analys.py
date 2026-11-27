"""Analyslogik: fundamenta, teknik och nyheter -> poäng + förklaringar.

Varje modul returnerar (poäng, skäl) där poängen ligger mellan -2 och +2
och skäl är en lista av (text, poäng) som förklarar hur poängen uppstod.
"""
import math
import re

import pandas as pd


# ---------- Hjälpfunktioner ----------

def num(x):
    """Gör om till float, eller None om värdet saknas/är oändligt."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def clamp(x, lo=-2.0, hi=2.0):
    return max(lo, min(hi, x))


# ---------- 1. Fundamenta ----------

def fundamentals(info, price):
    r = []
    pe = num(info.get("trailingPE"))
    fpe = num(info.get("forwardPE"))
    eps = num(info.get("trailingEps"))

    # Värdering: P/E
    if pe is None or (eps is not None and eps <= 0):
        r.append(("Bolaget saknar positiv vinst (P/E saknas), vilket gör värderingen osäker.", -1))
    elif pe < 15:
        r.append((f"Lågt P/E ({pe:.1f}) – aktien är billig i förhållande till vinsten.", 1))
    elif pe <= 25:
        r.append((f"P/E på {pe:.1f} är rimligt, varken billigt eller dyrt.", 0))
    elif pe <= 40:
        r.append((f"P/E på {pe:.1f} är högt – aktien prissätts för stark tillväxt.", -0.5))
    else:
        r.append((f"Mycket högt P/E ({pe:.1f}) – aktien är övervärderad om inte tillväxten är extrem.", -1))

    # Förväntad vinsttillväxt (forward P/E lägre än nuvarande P/E)
    if pe and fpe and pe > 0 and fpe > 0:
        if fpe < pe * 0.85:
            r.append((f"Förväntat P/E ({fpe:.1f}) är lägre än nuvarande ({pe:.1f}) – vinsten väntas växa.", 0.5))
        elif fpe > pe * 1.1:
            r.append((f"Förväntat P/E ({fpe:.1f}) är högre än nuvarande ({pe:.1f}) – vinsten väntas falla.", -0.5))

    # PEG
    peg = num(info.get("trailingPegRatio")) or num(info.get("pegRatio"))
    if peg is not None and peg > 0:
        if peg < 1:
            r.append((f"PEG-talet är {peg:.2f} (<1) – du betalar lite för tillväxten.", 1))
        elif peg > 2:
            r.append((f"PEG-talet är {peg:.2f} (>2) – tillväxten är dyr.", -1))

    # Skulder (yfinance anger debtToEquity i procent)
    de = num(info.get("debtToEquity"))
    if de is not None:
        if de < 50:
            r.append((f"Låg skuldsättning (skuld/eget kapital {de:.0f} %).", 1))
        elif de > 150:
            r.append((f"Hög skuldsättning (skuld/eget kapital {de:.0f} %) – känsligt vid räntehöjningar.", -1))
        else:
            r.append((f"Måttlig skuldsättning (skuld/eget kapital {de:.0f} %).", 0))

    cr = num(info.get("currentRatio"))
    if cr is not None:
        if cr >= 1.5:
            r.append((f"God kortsiktig likviditet (current ratio {cr:.2f}).", 0.5))
        elif cr < 1:
            r.append((f"Svag kortsiktig likviditet (current ratio {cr:.2f}).", -0.5))

    # Tillväxt och lönsamhet
    g = num(info.get("revenueGrowth"))
    if g is not None:
        if g > 0.10:
            r.append((f"Omsättningen växer starkt ({g * 100:.0f} % senaste perioden).", 1))
        elif g < 0:
            r.append((f"Omsättningen minskar ({g * 100:.0f} %).", -1))

    m = num(info.get("profitMargins"))
    if m is not None:
        if m > 0.15:
            r.append((f"Hög vinstmarginal ({m * 100:.0f} %).", 0.5))
        elif m < 0:
            r.append((f"Bolaget går med förlust (marginal {m * 100:.0f} %).", -1))

    fcf = num(info.get("freeCashflow"))
    if fcf is not None:
        if fcf > 0:
            r.append(("Positivt fritt kassaflöde.", 0.5))
        else:
            r.append(("Negativt fritt kassaflöde – bolaget bränner pengar.", -0.5))

    # Analytikernas riktkurs
    target = num(info.get("targetMeanPrice"))
    if target and price:
        upside = (target - price) / price
        if upside > 0.15:
            r.append((f"Analytikers snittriktkurs ({target:.2f}) ligger {upside * 100:.0f} % över kursen – undervärderad enligt dem.", 1))
        elif upside < -0.10:
            r.append((f"Analytikers snittriktkurs ({target:.2f}) ligger {abs(upside) * 100:.0f} % under kursen – övervärderad enligt dem.", -1))
        else:
            r.append((f"Kursen ligger nära analytikernas snittriktkurs ({target:.2f}).", 0))

    if not r:
        r.append(("Ingen fundamental data hittades.", 0))
    return clamp(sum(p for _, p in r)), r


# ---------- 2. Teknisk analys ----------

def indicators(close: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"Kurs": close})
    df["SMA50"] = close.rolling(50).mean()
    df["SMA200"] = close.rolling(200).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss
    df["RSI"] = 100 - 100 / (1 + rs)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    return df


def technical(df: pd.DataFrame):
    r = []
    if df.empty:
        return 0.0, [("Ingen kurshistorik hittades.", 0)]
    last = df.iloc[-1]
    price = last["Kurs"]

    if pd.notna(last["SMA200"]):
        if price > last["SMA200"]:
            r.append(("Kursen ligger över 200-dagars medelvärde – långsiktig uppåttrend.", 1))
        else:
            r.append(("Kursen ligger under 200-dagars medelvärde – långsiktig nedåttrend.", -1))
        if pd.notna(last["SMA50"]):
            if last["SMA50"] > last["SMA200"]:
                r.append(("50-dagarslinjen är över 200-dagarslinjen (golden cross-läge).", 0.5))
            else:
                r.append(("50-dagarslinjen är under 200-dagarslinjen (death cross-läge).", -0.5))
    elif pd.notna(last["SMA50"]):
        if price > last["SMA50"]:
            r.append(("Kursen ligger över 50-dagars medelvärde.", 0.5))
        else:
            r.append(("Kursen ligger under 50-dagars medelvärde.", -0.5))

    rsi = last["RSI"]
    if pd.notna(rsi):
        if rsi < 30:
            r.append((f"RSI är {rsi:.0f} – översåld, ofta ett tecken på möjlig vändning uppåt.", 1))
        elif rsi > 70:
            r.append((f"RSI är {rsi:.0f} – överköpt, risk för nedgång.", -1))
        else:
            r.append((f"RSI är {rsi:.0f} – neutralt läge.", 0))

    if pd.notna(last["MACD"]) and pd.notna(last["Signal"]):
        if last["MACD"] > last["Signal"]:
            r.append(("MACD ligger över signallinjen – positivt momentum.", 0.5))
        else:
            r.append(("MACD ligger under signallinjen – negativt momentum.", -0.5))

    if not r:
        r.append(("För lite kurshistorik för att beräkna indikatorer.", 0))
    return clamp(sum(p for _, p in r)), r


# ---------- 3. Nyheter ----------

POSITIVE = {
    "beat", "beats", "surge", "surges", "soar", "soars", "jump", "jumps", "rally", "rallies",
    "upgrade", "upgrades", "upgraded", "record", "growth", "strong", "profit", "gain", "gains",
    "rise", "rises", "outperform", "bullish", "boost", "wins", "win", "approval", "approved",
    "raises", "raised", "buyback", "expands", "breakthrough", "partnership", "deal",
}
NEGATIVE = {
    "miss", "misses", "plunge", "plunges", "fall", "falls", "drop", "drops", "slump", "slumps",
    "downgrade", "downgrades", "downgraded", "loss", "losses", "weak", "lawsuit", "probe",
    "investigation", "cut", "cuts", "recall", "bearish", "decline", "declines", "warning",
    "warns", "fraud", "layoffs", "bankruptcy", "fine", "fined", "delay", "delays", "ban",
    "tariff", "tariffs", "sell-off", "selloff",
}


def parse_news(raw):
    out = []
    for n in (raw or [])[:15]:
        c = n.get("content", n) if isinstance(n, dict) else {}
        title = c.get("title") or ""
        if not title:
            continue
        summary = c.get("summary") or ""
        url_obj = c.get("canonicalUrl")
        url = url_obj.get("url") if isinstance(url_obj, dict) else n.get("link")
        out.append({"title": title, "summary": summary, "url": url})
    return out


def news_sentiment(items):
    """Enkel ordlistebaserad sentimentanalys (engelska rubriker)."""
    if not items:
        return 0.0, [("Inga nyheter hittades.", 0)], []
    tagged, total = [], 0
    pos_n = neg_n = 0
    for it in items:
        words = set(re.findall(r"[a-z'\-]+", (it["title"] + " " + it["summary"]).lower()))
        s = len(words & POSITIVE) - len(words & NEGATIVE)
        label = 1 if s > 0 else -1 if s < 0 else 0
        total += label
        pos_n += label == 1
        neg_n += label == -1
        tagged.append({**it, "label": label})
    avg = total / len(items)
    score = clamp(avg * 3)
    text = (f"Av {len(items)} senaste nyheterna är {pos_n} positiva och {neg_n} negativa "
            f"({'övervägande positivt' if avg > 0.1 else 'övervägande negativt' if avg < -0.1 else 'blandat'} sentiment).")
    return score, [(text, round(score, 2))], tagged


# ---------- Beslut ----------

def verdict(total):
    if total >= 0.5:
        return "KÖP"
    if total <= -0.5:
        return "SÄLJ"
    return "HÅLL"


def combine(scores: dict, weights: dict):
    sw = sum(weights.values()) or 1
    return sum(scores[k] * weights[k] for k in scores) / sw


def summary_text(name, total, v, modules: dict, weights: dict, labels: dict):
    sw = sum(weights.values()) or 1
    allr = []
    for key, (_, reasons) in modules.items():
        for text, pts in reasons:
            allr.append((text, pts * weights[key] / sw))
    pros = sorted([x for x in allr if x[1] > 0], key=lambda x: -x[1])[:3]
    cons = sorted([x for x in allr if x[1] < 0], key=lambda x: x[1])[:3]

    head = {
        "KÖP": f"**{name} är i köpläge** med totalpoäng {total:+.2f} (skala −2 till +2).",
        "SÄLJ": f"**{name} är i säljläge** med totalpoäng {total:+.2f} (skala −2 till +2).",
        "HÅLL": f"**{name} är i ett avvaktande läge (håll)** med totalpoäng {total:+.2f} (skala −2 till +2).",
    }[v]

    parts = [head]
    mod_line = ", ".join(f"{labels[k]} {modules[k][0]:+.1f}" for k in modules)
    parts.append(f"Poäng per område: {mod_line}.")
    if pros:
        parts.append("**Det som talar för:** " + " ".join(t for t, _ in pros))
    if cons:
        parts.append("**Det som talar emot:** " + " ".join(t for t, _ in cons))
    parts.append("Detta är ett automatiskt beslutsstöd baserat på enkla regler, inte finansiell rådgivning.")
    return "\n\n".join(parts)
