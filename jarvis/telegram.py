"""The daily Telegram message: what the model ranked, and how far to trust it.

The model's proven strength is the bottom of its ranking, so the message leads
with the avoid list; the top of the ranking is a watchlist to check by hand,
not a buy signal.
"""

from __future__ import annotations

from typing import Callable

import pandas as pd
import requests

from jarvis.news import sentiment_word

TELEGRAM_LIMIT = 4096
MONTHS = [
    "Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
    "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık",
]
FEATURE_LABELS = {
    "EMA20_Distance": "20 günlük ortalamaya uzaklık",
    "EMA50_Distance": "50 günlük ortalamaya uzaklık",
    "Volume_Surge": "hacim artışı",
    "RSI_Momentum_5D": "RSI ivmesi",
    "Relative_Return_1D": "endekse göre günlük getiri",
    "MACD_Normalized": "MACD",
    "ATR_Normalized": "oynaklık (ATR)",
    "ADX_14": "trend gücü (ADX)",
    "CMF_20": "para akışı (CMF)",
    "StochRSI_K": "StochRSI",
    "Rel_Return_5D": "endekse göre 5 günlük getiri",
    "Rel_Return_20D": "endekse göre 1 aylık getiri",
    "Rel_Return_60D": "endekse göre 3 aylık getiri",
    "Rel_Return_120D": "endekse göre 6 aylık getiri",
    "Volatility_20D": "oynaklık (20 gün)",
    "High_252_Distance": "52 hafta zirvesine uzaklık",
    "Volume_Trend": "hacim eğilimi",
    "Beta_60D": "beta",
    "Turnover_Rank": "işlem hacmi sırası",
    "AVWAP_Distance": "AVWAP'a uzaklık",
    "EMA5_EMA8_Gap": "EMA-5 / EMA-8",
    "EMA5_EMA13_Gap": "EMA-5 / EMA-13",
    "EMA9_EMA21_Gap": "EMA-9 / EMA-21",
    "Bollinger_Position": "Bollinger bandındaki yeri",
    "SMA50_Distance": "SMA-50'ye uzaklık",
    "Supertrend": "Supertrend",
    "Cloud_Position": "Ichimoku bulutu",
    "Weekly_KAMA_SMA50_Gap": "haftalık KAMA-10 / SMA-50",
    "Weekly_RSI": "haftalık RSI",
    "Weekly_MACD_V": "haftalık MACD-V",
    "Weekly_EMA9_EMA21_Gap": "haftalık EMA-9 / EMA-21",
}
MACRO_LABELS = {
    "USDTRY": "dolar/TL", "BRENT": "Brent petrol", "GOLD": "altın", "SP500": "S&P 500",
    "VIX": "VIX", "BIST100": "BIST 100", "BISTBANK": "banka endeksi",
}
DISCLAIMER = "Yatırım tavsiyesi değildir."
TIMEFRAMES = {"monthly": "Aylık", "weekly": "Haftalık", "daily": "Günlük", "four_hour": "4 saatlik"}
SIGNALS = {
    "daily_ema5_8": "Hazırlık, günlük EMA-5 > EMA-8",
    "daily_ema5_13": "Artış, günlük EMA-5 > EMA-13",
    "daily_ema9_21": "Artış, günlük EMA-9 > EMA-21",
    "weekly_ema5_8": "Hazırlık, haftalık EMA-5 > EMA-8",
    "weekly_ema5_13": "Artış, haftalık EMA-5 > EMA-13",
    "weekly_ema9_21": "Artış, haftalık EMA-9 > EMA-21",
    "weekly_kama_near": "Haftalık KAMA-10, SMA-50'ye alttan yaklaşıyor",
}
SIGNAL_NAMES = (6, 3, 1)       # names per signal; fewer when the message gets too long
RECENT_CROSS_BARS = 2          # a stock's own line mentions crosses at most this old
KAMA_NEAR = 0.05


class TelegramError(RuntimeError):
    """The message could not be delivered. Never contains the bot token."""


def _date(session: str) -> str:
    day = pd.Timestamp(session)
    return f"{day.day} {MONTHS[day.month - 1]} {day.year}"


def _percent(value: float, decimals: int = 2, signed: bool = True) -> str:
    text = f"{value * 100:+.{decimals}f}" if signed else f"{value * 100:.{decimals}f}"
    return "%" + text.replace(".", ",")


def _thousands(value: int) -> str:
    return f"{int(value):,}".replace(",", ".")


def _feature_label(feature: str) -> str:
    if feature in FEATURE_LABELS:
        return FEATURE_LABELS[feature]
    if feature.endswith("_Rank"):  # the day's rank of a known feature reads the same
        return _feature_label(feature[: -len("_Rank")])
    if feature.startswith("macro_"):
        return MACRO_LABELS.get(feature.split("_")[1], feature)
    return feature


def _reasons(item: dict) -> str:
    """"lehine: ..." are factors that raised this stock's rank, "aleyhine: ..." lowered it."""
    reasons = item.get("reasons") or []
    supporting = [_feature_label(r["feature"]) for r in reasons if r["direction"] == "up"]
    opposing = [_feature_label(r["feature"]) for r in reasons if r["direction"] != "up"]
    parts = []
    if supporting:
        parts.append("lehine: " + ", ".join(supporting))
    if opposing:
        parts.append("aleyhine: " + ", ".join(opposing))
    return " · ".join(parts)


def _news_line(news: dict | None) -> str:
    """"haber: olumlu (+0,45, 5 başlık)"; empty when the score is unknown."""
    if not news or news.get("status") != "scored":
        return ""
    score = news["score"]
    return f"haber: {sentiment_word(score)} ({score:+.2f}, {news['count']} başlık)".replace(".", ",", 1)


def _mark(check: dict | None) -> str:
    if check is None:
        return "–"
    return "✓" if check.get("ok") else "✗"


def _unproven_line(simulated: dict | None) -> str:
    net = (simulated or {}).get("top5_net_of_cost") or {}
    if net.get("days") and net.get("mean_top_excess") is not None:
        text = (
            "⚠️ İzleme listesi kanıtlanmadı. Simülasyonda ilk 5 seçim "
            f"{net['days']} seans boyunca 5 günde endekse göre ortalama "
            f"{_percent(net['mean_top_excess'])} getirdi (maliyet düşülmüş); "
            f"kazanan gün oranı {_percent(net['hit_rate'], 0, signed=False)}."
        )
        spread = net.get("mean_quintile_spread")
        if spread is not None and spread > 0:
            text += (
                " Sıralamanın geneli daha tutarlı: en iyi beşte birlik dilim, en kötü "
                f"beşte birliği ortalama {_percent(spread)} geçti."
            )
        elif spread is not None:
            text += (
                " Sıralamanın geneli de işe yaramadı: en iyi beşte birlik dilim, en kötü "
                f"beşte birlikten ortalama {_percent(spread)} farklı getirdi."
            )
        return text
    return "⚠️ İzleme listesi kanıtlanmadı; canlı karne birikene kadar deneme amaçlıdır."


def _baseline(window: dict, beat: bool = False) -> str:
    """The same two numbers for every eligible stock, so a list's record can be judged."""
    trailed, mean = window.get("all_trailed_rate"), window.get("all_mean_excess")
    if trailed is None or mean is None:
        return ""
    rate = 1 - trailed if beat else trailed
    return f" (tüm uygun hisselerde {_percent(rate, 0, signed=False)} ve {_percent(mean)})"


def _avoid_line(simulated: dict | None, live: dict | None) -> str:
    """Track record of the avoid list: simulated, then live once graded."""
    parts = []
    sim = ((simulated or {}).get("windows") or {}).get("all") or {}
    if sim.get("avoid_count") and sim.get("avoid_hit_rate") is not None:
        parts.append(
            f"Simülasyonda bu listeye giren {_thousands(sim['avoid_count'])} hisseden endeksin "
            f"gerisinde kalan oranı {_percent(sim['avoid_hit_rate'], 0, signed=False)} "
            f"· 5 günde ort. {_percent(sim['avoid_mean_excess'])}{_baseline(sim)}."
        )
    window = ((live or {}).get("windows") or {}).get("60") or {}
    if window.get("avoid_count") and window.get("avoid_hit_rate") is not None:
        parts.append(
            f"Canlı (son 60 seans): {window['avoid_count']} hisse · "
            f"endeksin gerisinde kalan {_percent(window['avoid_hit_rate'], 0, signed=False)} · "
            f"ort. {_percent(window['avoid_mean_excess'])}{_baseline(window)}"
        )
    else:
        parts.append("Canlı karnesi: henüz notlanan yok.")
    return " ".join(parts)


def _side(gap: float) -> str:
    return "üstünde" if gap >= 0 else "altında"


def _distance(gap: float) -> str:
    return f"{_percent(abs(gap), 1, signed=False)} {_side(gap)}"


def _band(position: float) -> str:
    if position > 1:
        return "üst bandın dışında"
    if position < 0:
        return "alt bandın dışında"
    return "üst yarıda" if position >= 0.5 else "alt yarıda"


def _trend_parts(chart: dict) -> list[str]:
    parts = []
    if chart.get("supertrend") is not None:
        parts.append("Supertrend " + ("yukarı" if chart["supertrend"] > 0 else "aşağı"))
    if chart.get("cloud") is not None:
        parts.append({1: "bulutun üstünde", 0: "bulutun içinde", -1: "bulutun altında"}[int(chart["cloud"])])
    return parts


def _kama_part(chart: dict) -> str:
    gap, previous = chart.get("kama_sma50_gap"), chart.get("kama_sma50_previous_gap")
    if gap is None:
        return ""
    text = f"KAMA-10, SMA-50'nin {_distance(gap)}"
    if previous is not None:
        text += ", yaklaşıyor" if abs(gap) < abs(previous) else ", uzaklaşıyor"
    return text


def _index_lines(charts: dict | None) -> list[str]:
    """BIST 100 from the widest time frame to the narrowest."""
    index = (charts or {}).get("index") or {}
    if not index:
        return []
    closed = charts.get("closed") or {}
    close = f"{index['daily']['close']:,.0f}".replace(",", ".")
    lines = [f"📊 BIST 100: {close}"]
    for name, label in TIMEFRAMES.items():
        chart = index.get(name)
        if not chart:
            continue
        change = "" if chart.get("change") is None else _percent(chart["change"])
        if name == "monthly" and not closed.get(name, True):
            change += " (ay sürüyor)"
        if name == "weekly" and not closed.get(name, True):
            change += " (hafta sürüyor)"
        parts = [change] * bool(change) + _trend_parts(chart)
        if chart.get("ema5_8_gap") is not None and chart.get("ema5_13_gap") is not None:
            over_8, over_13 = _side(chart["ema5_8_gap"]), _side(chart["ema5_13_gap"])
            parts.append(f"EMA-5, EMA-8 ve EMA-13'ün {over_8}" if over_8 == over_13
                         else f"EMA-5, EMA-8'in {over_8} ama EMA-13'ün {over_13}")
        if chart.get("ema9_21_gap") is not None:
            parts.append(f"EMA-9, EMA-21'in {_side(chart['ema9_21_gap'])}")
        if chart.get("sma50_gap") is not None:
            parts.append(f"SMA-50'nin {_distance(chart['sma50_gap'])}")
        if chart.get("avwap_gap") is not None:
            parts.append(f"AVWAP'ın {_distance(chart['avwap_gap'])}")
        if chart.get("bollinger") is not None:
            parts.append(f"BB {_band(chart['bollinger'])}")
        if chart.get("kama_sma50_gap") is not None:
            parts.append(_kama_part(chart))
        if chart.get("rsi") is not None:
            parts.append(f"RSI {chart['rsi']:.0f}")
        if chart.get("macd_v") is not None:
            parts.append(f"MACD-V {chart['macd_v']:.0f}")
        lines.append(f"{label}: " + " · ".join(parts))
    return lines + [""]


def _change_parts(stock: dict) -> list[str]:
    return [f"{days} gün {_percent(stock[key], 1)}"
            for days, key in ((5, "change_5d"), (20, "change_20d")) if stock.get(key) is not None]


def _avoid_chart(stock: dict | None) -> str:
    if not stock:
        return ""
    parts = _change_parts(stock)
    gap = stock["daily"].get("avwap_gap")
    if gap is not None and gap < 0:
        parts.append(f"AVWAP'ın {_distance(gap)}")
    return " · ".join(parts)


def _watch_chart(stock: dict | None) -> str:
    if not stock:
        return ""
    daily, weekly = stock["daily"], stock.get("weekly") or {}
    parts = _change_parts(stock) + _trend_parts(daily)
    if daily.get("avwap_gap") is not None:
        parts.append(f"AVWAP'ın {_side(daily['avwap_gap'])}")
    bands = [f"{label} {_band(chart['bollinger'])}"
             for label, chart in (("günlük", daily), ("4s", stock.get("four_hour") or {}))
             if chart.get("bollinger") is not None]
    if bands:
        parts.append("BB " + ", ".join(bands))
    for label, chart, unit in (("günlük", daily, "gün"), ("haftalık", weekly, "hafta")):
        for key, text in (("ema9_21", "EMA-9, EMA-21'i"), ("ema5_13", "EMA-5, EMA-13'ü"),
                          ("ema5_8", "EMA-5, EMA-8'i")):
            since = chart.get(f"{key}_bars_since_up")
            if since is not None and since <= RECENT_CROSS_BARS:
                when = "yeni" if since == 0 else f"{since} {unit} önce"
                parts.append(f"{label} {text} {when} yukarı kesti")
                break  # the slowest pair that crossed says the most
    if weekly.get("kama_sma50_gap") is not None and abs(weekly["kama_sma50_gap"]) < KAMA_NEAR:
        parts.append("haftalık " + _kama_part(weekly))
    return " · ".join(parts)


def _signal_lines(charts: dict | None, avoided: set[str], most: int) -> list[str]:
    lines, marked = [], False
    for name, label in SIGNALS.items():
        items = ((charts or {}).get("signals") or {}).get(name) or []
        names = []
        for item in items[:most]:
            change = "" if item.get("change_5d") is None else " " + _percent(item["change_5d"], 1)
            warning = " ⚠️" if item["ticker"] in avoided else ""
            marked = marked or bool(warning)
            names.append(f"{item['ticker']}{change}{warning}")
        if names:
            more = f" ve {len(items) - most} hisse daha" if len(items) > most else ""
            lines.append(f"{label}: " + ", ".join(names) + more)
    if not lines:
        return []
    note = "Geçmişte EMA kesişimlerinden sonra hisseler ortalamadan farklı gitmedi; tek başına al sinyali değil."
    if marked:
        note = "⚠️ hisse aynı zamanda uzak durulacaklar listesinde. " + note
    return ["🔔 Yeni kesişimler (yanında 5 günlük değişim, çok yükselen önde):", *lines, f"({note})", ""]


def _ranked_lines(items: list[dict], headlines: dict, chart_line: Callable[[str], str]) -> list[str]:
    lines = []
    for item in items:
        reasons = _reasons(item)
        lines.append(f"{item['rank']}. {item['ticker']}" + (f" — {reasons}" if reasons else ""))
        chart = chart_line(item["ticker"])
        if chart:
            lines.append(f"   {chart}")
        mood = _news_line(headlines.get(item["ticker"]))
        if mood:
            lines.append(f"   {mood}")
    return lines


def _live_line(live: dict | None) -> str:
    window = ((live or {}).get("windows") or {}).get("60") or {}
    if not window.get("recommendations"):
        return "İzleme listesi canlı karnesi: henüz notlanan yok (5 işlem günü sonra notlanır)."
    return (
        f"İzleme listesi canlı karnesi (son 60 seans): {window['recommendations']} hisse · "
        f"isabet {_percent(window['hit_rate'], 0, signed=False)} · "
        f"ort. fazla getiri {_percent(window['mean_excess'])}{_baseline(window, beat=True)}"
    )


def _model_lines(model: dict) -> list[str]:
    checks = model.get("checks") or {}
    rows = (checks.get("rows") or {}).get("train_rows")
    if model.get("weights_changed"):
        status = "bugün yeniden eğitildi" + (f" ({_thousands(rows)} satır)" if rows else "")
    elif model.get("model_id"):
        status = "dünkü ağırlıklar korundu"
    else:
        status = "henüz eğitilmiş model yok"
    marks = (
        f"veri {_mark(checks.get('data'))} · sağlık {_mark(checks.get('health'))} · "
        f"kayma {_mark(checks.get('drift'))}"
    )
    return [f"Model: {status}", f"Kontroller: {marks}"]


def _data_line(quality: dict | None) -> list[str]:
    if not quality:
        return ["Veri: kalite raporu bulunamadı."]
    reasons = quality.get("reasons") or {}
    lines = [
        f"Veri: {quality.get('tickers', 0)} hisse · {reasons.get('eligible', 0)} uygun · "
        f"{len(quality.get('quarantined') or {})} karantina · "
        f"{reasons.get('erratic', 0)} düzensiz · {reasons.get('low_liquidity', 0)} düşük hacim"
    ]
    sources = quality.get("exclusion_sources") or {}
    if quality.get("universe_from"):
        lines.append(f"Uyarı: hisse listesi alınamadı, {_date(quality['universe_from'])} "
                     "listesi kullanıldı.")
    if sources.get("measures") == "failed":
        lines.append("Uyarı: tedbir listesi alınamadı, son başarılı liste kullanıldı.")
    if sources.get("kap_markets") == "failed":
        lines.append("Uyarı: KAP pazar bilgisi alınamadı, son başarılı liste kullanıldı.")
    if quality.get("source_lag"):
        lines.append("Uyarı: Yahoo bu seansın fiyatlarını henüz yayınlamamıştı; "
                     "karantinadaki hisselerin çoğu bu yüzden eksik.")
    if quality.get("training_allowed") is False:
        lines.append("Uyarı: veri sorunları yüzünden bugün eğitim yapılmadı.")
    return lines


def _length(text: str) -> int:
    """Telegram counts UTF-16 units, so most emoji take two."""
    return len(text.encode("utf-16-le")) // 2


def format_message(
    daily: dict | None,
    quality: dict | None,
    live: dict | None,
    simulated: dict | None,
    session: str | None = None,
    charts: dict | None = None,
) -> str:
    """Plain-text message. `daily` is None when the training job produced nothing.

    The chart readings give way when the text would pass Telegram's limit, so
    the lists, the track record and the disclaimer always arrive.
    """
    for shown, names in [(charts, most) for most in SIGNAL_NAMES] + [(None, 0)]:
        text = _compose(daily, quality, live, simulated, session, shown, names)
        if _length(text) <= TELEGRAM_LIMIT:
            return text
    return text[:TELEGRAM_LIMIT]


def _compose(
    daily: dict | None,
    quality: dict | None,
    live: dict | None,
    simulated: dict | None,
    session: str | None,
    charts: dict | None,
    signal_names: int,
) -> str:
    session = (daily or {}).get("session") or (quality or {}).get("session") or session
    lines = [f"📡 BIST Jarvis — {_date(session)} kapanışı", ""]

    if daily is None:
        lines += ["Bugün için model sonucu üretilemedi (veri ya da eğitim adımı tamamlanmadı).", ""]
        lines += _data_line(quality) if quality else []
        lines += ["", DISCLAIMER]
        return "\n".join(lines)

    model = daily.get("model") or {}
    health = (model.get("checks") or {}).get("health") or {}
    recommendations = daily.get("recommendations") or []
    bottom = daily.get("bottom") or []
    headlines = daily.get("news") or {}
    stocks = (charts or {}).get("stocks") or {}
    lines += _index_lines(charts)
    if bottom:
        lines.append(f"🚫 Uzak durulacaklar (modelin en zayıf gördüğü {len(bottom)} hisse):")
        lines += _ranked_lines(bottom, headlines, lambda ticker: _avoid_chart(stocks.get(ticker)))
        lines += [_avoid_line(simulated, live), ""]
    if recommendations:
        lines.append(f"👀 İzleme listesi (grafiğe bakılacak {len(recommendations)} aday, al sinyali değil):")
        lines += _ranked_lines(recommendations, headlines, lambda ticker: _watch_chart(stocks.get(ticker)))
    if bottom or recommendations:
        lines.append("(lehine/aleyhine: modelin sıralamasını en çok etkileyen etkenler)")
        if any(_news_line(headlines.get(item["ticker"])) for item in bottom + recommendations):
            lines.append("(haber: son başlıkların Türkçe BERT ile duygu skoru, −1 ile +1; "
                         "modelin sırasına katılmaz)")
    elif health.get("ok") is False:
        lines.append("Bugün liste yok: model sağlık kontrolünü geçemedi.")
    else:
        lines.append("Bugün liste yok.")

    lines.append("")
    lines += _signal_lines(charts, {item["ticker"] for item in bottom}, signal_names)
    lines += [_unproven_line(simulated), _live_line(live), ""]
    lines += _model_lines(model)
    lines += _data_line(quality)
    lines += ["", DISCLAIMER]
    return "\n".join(lines)


def send(token: str, chat_id: str, text: str, post: Callable = requests.post) -> int:
    """Send `text`; returns the Telegram message id or raises TelegramError."""
    if not token or not chat_id:
        raise TelegramError("TELEGRAM_BOT_TOKEN ya da TELEGRAM_CHAT_ID tanımlı değil.")
    try:
        response = post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": text, "disable_web_page_preview": True},
            timeout=(5, 25),
        )
    except Exception as error:
        # The exception text can contain the URL and therefore the token.
        raise TelegramError(f"Telegram'a ulaşılamadı ({type(error).__name__}).") from None
    try:
        body = response.json()
    except ValueError:
        body = {}
    if response.status_code == 200 and isinstance(body, dict) and body.get("ok") is True:
        return int(body["result"]["message_id"])
    raise TelegramError(f"Telegram mesajı kabul etmedi (HTTP {response.status_code}).")
