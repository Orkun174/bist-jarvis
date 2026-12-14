import json

import pandas as pd
import pytest

from jarvis.notify import run as notify
from jarvis.telegram import TelegramError, bold_entities, format_message, send

DAILY = {
    "session": "2026-11-16",
    "eligible": 89,
    "recommendations": [
        {"ticker": "ARCLK", "prob": 0.4899, "rank": 1,
         "reasons": [{"feature": "CMF_20", "direction": "up"},
                     {"feature": "ATR_Normalized", "direction": "up"}]},
        {"ticker": "TSPOR", "prob": 0.4832, "rank": 2, "reasons": []},
    ],
    "top": [],
    "model": {
        "model_id": "2026-11-16-001bde800d",
        "retrained": True,
        "weights_changed": True,
        "checks": {
            "data": {"ok": True}, "rows": {"ok": True, "train_rows": 126481},
            "health": {"ok": True, "mean_rank_ic": 0.084, "days": 120},
            "drift": {"ok": True, "rank_corr": 0.9},
        },
    },
}
QUALITY = {
    "session": "2026-11-16", "tickers": 629, "eligible": 89,
    "quarantined": {"AAA": ["stale"], "BBB": ["stale"], "CCC": ["stale"]},
    "reasons": {"eligible": 89, "erratic": 61, "low_liquidity": 374, "quarantined": 3,
                "excluded:watchlist_market": 39, "excluded:vbts": 1, "limit_moves": 23,
                "short_history": 39},
    "exclusion_sources": {"kap_markets": "ok", "measures": "ok"},
    "training_allowed": True,
}
EMPTY_WINDOW = {"recommendations": 0, "hit_rate": None, "mean_excess": None, "mean_rank_ic": None, "days": 0}
LIVE_EMPTY = {"kind": "live", "windows": {"20": EMPTY_WINDOW, "60": EMPTY_WINDOW, "all": EMPTY_WINDOW}, "pending": 89}
LIVE_FILLED = {
    "kind": "live", "pending": 445,
    "windows": {
        "20": EMPTY_WINDOW, "all": EMPTY_WINDOW,
        "60": {"recommendations": 40, "hit_rate": 0.58, "mean_excess": 0.0081, "mean_rank_ic": 0.05, "days": 8},
    },
}
SIMULATED = {
    "kind": "simulated",
    "top5_net_of_cost": {"days": 245, "mean_top_excess": 0.0004, "mean_rank_ic": 0.078, "hit_rate": 0.469},
}


def test_message_lists_recommendations_with_reasons():
    text = format_message(DAILY, QUALITY, LIVE_EMPTY, SIMULATED)
    lines = text.splitlines()
    assert lines[0] == "📡 BIST Jarvis, 16 Kasım 2026 kapanışı"
    assert "1. ARCLK\n• Lehine: para akışı (CMF), oynaklık (ATR)\n\n2. TSPOR\n\n" in text
    assert lines[-1] == "Yatırım tavsiyesi değildir."
    assert len(text) < 4096


def test_reasons_separate_supporting_and_opposing_factors():
    daily = json.loads(json.dumps(DAILY))
    daily["recommendations"][0]["reasons"] = [
        {"feature": "CMF_20", "direction": "up"}, {"feature": "macro_VIX_1d_lag", "direction": "down"},
    ]
    text = format_message(daily, QUALITY, LIVE_EMPTY, SIMULATED)
    assert "1. ARCLK\n• Lehine: para akışı (CMF)\n• Aleyhine: VIX" in text
    assert "↑" not in text and "↓" not in text


def test_message_states_that_the_model_is_unproven():
    text = format_message(DAILY, QUALITY, LIVE_EMPTY, SIMULATED)
    assert "İzleme listesi kanıtlanmadı" in text
    assert "İzleme listesi, simülasyon (245 seans)\n• Ortalama: %+0,04 (maliyet düşülmüş)\n• Kazanan gün: %47" in text
    assert "'inde" not in text


def test_message_live_scorecard_empty_and_filled():
    empty = format_message(DAILY, QUALITY, LIVE_EMPTY, SIMULATED)
    assert "İzleme listesi, canlı\n• Henüz notlanan yok" in empty
    filled = format_message(DAILY, QUALITY, LIVE_FILLED, SIMULATED)
    assert "İzleme listesi, canlı (40 hisse)\n• Endeksi geçen: %58\n• Ortalama: %+0,81" in filled


def test_message_data_and_model_lines():
    text = format_message(DAILY, QUALITY, LIVE_EMPTY, SIMULATED)
    assert "• Veri: 629 hisse, 89 uygun\n• Elenenler: 3 karantina, 61 düzensiz, 374 düşük hacim" in text
    assert "Model: bugün yeniden eğitildi (126.481 satır)" in text
    assert "• Kontroller: veri ✓, sağlık ✓, kayma ✓" in text


def test_message_when_health_check_fails():
    daily = json.loads(json.dumps(DAILY))
    daily["recommendations"] = []
    daily["model"]["checks"]["health"] = {"ok": False, "mean_rank_ic": -0.02, "days": 120}
    text = format_message(daily, QUALITY, LIVE_EMPTY, SIMULATED)
    assert "Bugün liste yok: model sağlık kontrolünü geçemedi" in text
    assert "sağlık ✗" in text
    assert "1. " not in text


def test_message_when_weights_were_kept():
    daily = json.loads(json.dumps(DAILY))
    daily["model"]["weights_changed"] = False
    daily["model"]["checks"]["drift"] = {"ok": False, "rank_corr": 0.1}
    text = format_message(daily, QUALITY, LIVE_EMPTY, SIMULATED)
    assert "Model: dünkü ağırlıklar korundu" in text and "kayma ✗" in text


def test_message_warns_about_failed_exclusion_source():
    quality = dict(QUALITY, exclusion_sources={"kap_markets": "ok", "measures": "failed"})
    text = format_message(DAILY, quality, LIVE_EMPTY, SIMULATED)
    assert "⚠️ Tedbir listesi alınamadı" in text


def test_message_explains_a_late_price_source():
    quality = dict(QUALITY, source_lag=True)
    text = format_message(None, quality, LIVE_EMPTY, None, session="2026-11-16")
    assert "Yahoo bu seansın fiyatlarını henüz yayınlamamıştı" in text
    assert "Yahoo" not in format_message(None, QUALITY, LIVE_EMPTY, None, session="2026-11-16")


def test_message_without_daily_result():
    text = format_message(None, QUALITY, LIVE_EMPTY, None, session="2026-11-16")
    assert "Bugün için model sonucu üretilemedi" in text
    assert text.splitlines()[-1] == "Yatırım tavsiyesi değildir."


def test_message_without_simulation():
    text = format_message(DAILY, QUALITY, LIVE_EMPTY, None)
    assert "İzleme listesi kanıtlanmadı" in text and "simülasyon" not in text


class Response:
    def __init__(self, status=200, body=None):
        self.status_code = status
        self._body = {"ok": True, "result": {"message_id": 7}} if body is None else body

    def json(self):
        return self._body


def test_send_posts_plain_text_to_the_bot_api():
    calls = []

    def post(url, json, timeout):
        calls.append((url, json))
        return Response()

    assert send("TOKEN", "42", "merhaba", post=post) == 7
    url, payload = calls[0]
    assert url == "https://api.telegram.org/botTOKEN/sendMessage"
    assert payload == {"chat_id": "42", "text": "merhaba", "entities": [], "disable_web_page_preview": True}


def test_send_raises_without_leaking_the_token():
    def rejected(url, json, timeout):
        return Response(status=401, body={"ok": False})

    with pytest.raises(TelegramError) as error:
        send("SECRET-TOKEN", "42", "x", post=rejected)
    assert "SECRET-TOKEN" not in str(error.value) and "401" in str(error.value)

    def broken(url, json, timeout):
        raise OSError("https://api.telegram.org/botSECRET-TOKEN/sendMessage unreachable")

    with pytest.raises(TelegramError) as error:
        send("SECRET-TOKEN", "42", "x", post=broken)
    assert "SECRET-TOKEN" not in str(error.value)


def test_send_requires_credentials():
    with pytest.raises(TelegramError):
        send("", "42", "x", post=lambda *a, **k: Response())


def write(root, name, payload):
    path = root / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


AS_OF = pd.Timestamp("2026-11-16 22:30", tz="Europe/Istanbul")


def test_notify_dry_run_reads_data_folder_and_sends_nothing(tmp_path):
    write(tmp_path, "daily/2026-11-16", DAILY)
    write(tmp_path, "quality/2026-11-16", QUALITY)
    write(tmp_path, "scorecard/scorecard", LIVE_EMPTY)
    write(tmp_path, "scorecard/simulated", SIMULATED)
    sent = []
    text = notify(tmp_path, AS_OF, dry_run=True, sender=lambda *a: sent.append(a))
    assert "1. ARCLK" in text and sent == []


def test_notify_sends_with_environment_credentials(tmp_path, monkeypatch):
    write(tmp_path, "daily/2026-11-16", DAILY)
    write(tmp_path, "quality/2026-11-16", QUALITY)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "T")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "C")
    sent = []
    text = notify(tmp_path, AS_OF, sender=lambda token, chat, message: sent.append((token, chat, message)))
    assert sent == [("T", "C", text)]


def test_notify_still_reports_when_nothing_was_produced(tmp_path, monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "T")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "C")
    sent = []
    text = notify(tmp_path, AS_OF, sender=lambda token, chat, message: sent.append(message))
    assert "Bugün için model sonucu üretilemedi" in text and "16 Kasım 2026" in text
    assert len(sent) == 1


def test_ranked_feature_reads_like_the_feature_it_ranks():
    from jarvis.telegram import _feature_label

    assert _feature_label("CMF_20_Rank") == _feature_label("CMF_20")
    assert _feature_label("Rel_Return_60D_Rank") == "endekse göre 3 aylık getiri"
    assert _feature_label("Turnover_Rank") == "işlem hacmi sırası"


def test_message_lists_the_bottom_of_the_ranking_when_present():
    daily = {**DAILY, "bottom": [{"ticker": "ZZZ", "rank": 89}, {"ticker": "YYY", "rank": 88}]}
    text = format_message(daily, QUALITY, LIVE_EMPTY, SIMULATED)
    assert "🚫 Uzak durulacaklar (modelin en zayıf gördüğü 2 hisse)\n\n89. ZZZ\n\n88. YYY\n" in text
    assert text.index("🚫") < text.index("👀")
    assert "Uzak durulacaklar, canlı\n• Henüz notlanan yok" in text
    assert "Uzak durulacaklar" not in format_message(DAILY, QUALITY, LIVE_EMPTY, SIMULATED)


def test_avoid_list_shows_its_simulated_and_live_record():
    daily = {**DAILY, "bottom": [{"ticker": "ZZZ", "rank": 89, "reasons": [{"feature": "ATR_Normalized", "direction": "down"}]}]}
    window = {"avoid_count": 1225, "avoid_hit_rate": 0.66, "avoid_mean_excess": -0.0186}
    simulated = {**SIMULATED, "windows": {"all": window}}
    live = {**LIVE_FILLED, "windows": {**LIVE_FILLED["windows"], "60": {**LIVE_FILLED["windows"]["60"],
            "avoid_count": 40, "avoid_hit_rate": 0.7, "avoid_mean_excess": -0.012}}}
    text = format_message(daily, QUALITY, live, simulated)
    assert "89. ZZZ\n• Aleyhine: oynaklık (ATR)" in text
    assert "Uzak durulacaklar, simülasyon (1.225 hisse)\n• Endeksin gerisinde kalan: %66\n• Ortalama: %-1,86\n" in text
    assert "Uzak durulacaklar, canlı (40 hisse)\n• Endeksin gerisinde kalan: %70\n• Ortalama: %-1,20\n" in text


def test_unproven_line_adds_the_quintile_spread_when_known():
    simulated = {"top5_net_of_cost": {**SIMULATED["top5_net_of_cost"], "mean_quintile_spread": 0.0095}}
    text = format_message(DAILY, QUALITY, LIVE_EMPTY, simulated)
    assert "en iyi beşte bir, en kötüyü %+0,95 geçti" in text
    assert "beşte bir" not in format_message(DAILY, QUALITY, LIVE_EMPTY, SIMULATED)


def test_unproven_line_does_not_praise_a_failed_ranking():
    simulated = {"top5_net_of_cost": {**SIMULATED["top5_net_of_cost"], "mean_quintile_spread": -0.003}}
    text = format_message(DAILY, QUALITY, LIVE_EMPTY, simulated)
    assert "daha tutarlı" not in text and "geçti" not in text
    assert "Sıralamanın geneli de işe yaramadı" in text and "%-0,30" in text


def test_message_shows_headline_sentiment_under_each_scored_pick():
    first = DAILY["recommendations"][0]["ticker"]
    daily = {**DAILY, "news": {first: {"status": "scored", "score": 0.45, "count": 5, "headlines": []}}}
    text = format_message(daily, QUALITY, LIVE_EMPTY, SIMULATED)
    assert "• Haber: olumlu (+0,45, 5 başlık)" in text
    assert "duygu skoru" in text
    plain = format_message(DAILY, QUALITY, LIVE_EMPTY, SIMULATED)
    assert "Haber:" not in plain and "duygu skoru" not in plain



INDEX_CHART = {"close": 10776.0, "change": -0.0059, "supertrend": -1.0, "cloud": -1.0}
CHARTS = {
    "closed": {"weekly": False, "monthly": False},
    "index": {
        "daily": {**INDEX_CHART, "bollinger": 0.3, "ema5_8_gap": 0.01, "ema5_13_gap": -0.01, "avwap_gap": -0.002},
        "weekly": {**INDEX_CHART, "rsi": 34.1, "macd_v": -112.8, "kama_sma50_gap": -0.12, "kama_sma50_previous_gap": -0.115},
        "four_hour": {**INDEX_CHART, "bollinger": 1.2},
    },
    "stocks": {
        "ARCLK": {"change_5d": 0.042, "change_20d": -0.01, "weekly": {"kama_sma50_gap": -0.02, "kama_sma50_previous_gap": -0.04},
                  "daily": {"supertrend": 1.0, "cloud": 0.0, "avwap_gap": 0.1, "bollinger": 0.8,
                            "ema5_8_bars_since_up": 0, "ema5_13_bars_since_up": 1, "ema9_21_bars_since_up": 9}},
        "ZZZ": {"change_5d": -0.05, "change_20d": None, "daily": {"avwap_gap": -0.096}},
    },
    "signals": {"daily_ema5_8": [{"ticker": f"T{i}", "change_5d": 0.05} for i in range(8)] + [{"ticker": "ZZZ", "change_5d": None}]},
}


def test_message_reads_the_index_and_the_listed_charts():
    daily = {**DAILY, "bottom": [{"ticker": "ZZZ", "rank": 89}]}
    text = format_message(daily, QUALITY, LIVE_EMPTY, SIMULATED, charts=CHARTS)
    assert "📊 BIST 100: 10.776" in text
    assert "Günlük: %-0,59\n• Supertrend aşağı, bulutun altında\n• EMA-5, EMA-8'in üstünde ama EMA-13'ün altında\n" in text
    assert "Haftalık (hafta sürüyor): %-0,59\n" in text
    assert "• KAMA-10, SMA-50'nin %12,0 altında, uzaklaşıyor\n• RSI 34, MACD-V -113" in text
    assert "4 saatlik: %-0,59\n• Supertrend aşağı, bulutun altında\n• Bollinger: üst bandın dışında" in text
    assert "• 5 gün %+4,2 · 20 gün %-1,0\n• Supertrend yukarı, bulutun içinde\n" in text
    assert "• Günlük EMA-5, EMA-13'ü 1 gün önce yukarı kesti" in text and "EMA-8'i yeni" not in text
    assert "• Haftalık KAMA-10, SMA-50'nin %2,0 altında, yaklaşıyor" in text
    assert "• 5 gün %-5,0\n• AVWAP'ın %9,6 altında" in text
    assert "• T5 %+5,0\n• ve 3 hisse daha" in text


def test_signal_also_on_the_avoid_list_is_marked():
    charts = {"signals": {"daily_ema5_13": [{"ticker": "ZZZ", "change_5d": 0.01}]}}
    text = format_message({**DAILY, "bottom": [{"ticker": "ZZZ", "rank": 89}]}, QUALITY, LIVE_EMPTY, SIMULATED, charts=charts)
    assert "Günlük EMA-5 > EMA-13 (artış)\n• ZZZ %+1,0 ⚠️" in text
    assert "uzak durulacaklar listesinde" in text
    assert "kesişimler" not in format_message(DAILY, QUALITY, LIVE_EMPTY, SIMULATED)


def test_long_message_gives_up_chart_details_not_the_disclaimer():
    names = [{"ticker": "X" * 90, "change_5d": 0.05}] * 6
    charts = {**CHARTS, "signals": {name: names for name in (
        "daily_ema5_8", "daily_ema5_13", "daily_ema9_21", "weekly_ema5_8", "weekly_ema5_13", "weekly_ema9_21")}}
    text = format_message(DAILY, QUALITY, LIVE_EMPTY, SIMULATED, charts=charts)
    assert len(text.encode("utf-16-le")) // 2 <= 4096
    assert text.endswith("Yatırım tavsiyesi değildir.") and "ve 3 hisse daha" in text


def test_records_are_shown_next_to_the_average_stock():
    window = {"recommendations": 55, "hit_rate": 0.27, "mean_excess": -0.0194, "avoid_count": 55,
              "avoid_hit_rate": 0.62, "avoid_mean_excess": -0.0091, "all_trailed_rate": 0.62, "all_mean_excess": -0.0109}
    daily = {**DAILY, "bottom": [{"ticker": "ZZZ", "rank": 89}]}
    text = format_message(daily, QUALITY, {"windows": {"60": window}}, SIMULATED)
    assert "• Endeksin gerisinde kalan: %62 (tüm hisselerde %62)\n• Ortalama: %-0,91 (tüm hisselerde %-1,09)" in text
    assert "• Endeksi geçen: %27 (tüm hisselerde %38)\n• Ortalama: %-1,94 (tüm hisselerde %-1,09)" in text


def test_stored_symbol_list_is_reported():
    text = format_message(DAILY, {**QUALITY, "universe_from": "2026-11-13"}, None, SIMULATED)
    assert "⚠️ Hisse listesi alınamadı, 13 Kasım 2026 listesi kullanıldı." in text
    assert "Hisse listesi alınamadı" not in format_message(DAILY, QUALITY, None, SIMULATED)


def test_bold_covers_titles_and_stock_names_only():
    text = format_message(DAILY, QUALITY, LIVE_EMPTY, SIMULATED, charts=CHARTS)
    units = text.encode("utf-16-le")                # Telegram counts offsets in UTF-16 units
    bold = [units[2 * e["offset"]: 2 * (e["offset"] + e["length"])].decode("utf-16-le") for e in bold_entities(text)]
    assert {"📊 BIST 100: 10.776", "Günlük: %-0,59", "1. ARCLK", "⚙️ Model ve veri"} <= set(bold)
    assert all(line in text.split("\n") and not line.startswith("•") for line in bold)
    assert "Yatırım tavsiyesi değildir." not in bold
    assert len(bold) <= 100                         # Telegram ignores formatting past 100 entities


def test_very_long_signals_shrink_to_a_count_before_the_charts_go():
    charts = {**CHARTS, "signals": {"daily_ema5_8": [{"ticker": "X" * 3000, "change_5d": 0.05}] * 2}}
    text = format_message(DAILY, QUALITY, LIVE_EMPTY, SIMULATED, charts=charts)
    assert "Günlük EMA-5 > EMA-8 (hazırlık)\n• 2 hisse\n" in text and "📊 BIST 100" in text
