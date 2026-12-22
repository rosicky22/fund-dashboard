from __future__ import annotations

import csv
import io
import json
import os
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
INSTRUMENTS_PATH = BASE_DIR / "data" / "instruments.json"
MANUAL_NAV_PATH = BASE_DIR / "data" / "manual_nav.json"
OUTPUT_PATH = BASE_DIR / "data" / "latest.json"
HISTORY_DIR = BASE_DIR / "data" / "history"
HISTORY_DAILY_DIR = HISTORY_DIR / "daily"
HISTORY_SERIES_PATH = HISTORY_DIR / "series.json"

JST = timezone(timedelta(hours=9))
USER_AGENT = "Mozilla/5.0"
HTTP_TIMEOUT = 20
DIFF_NAV_THRESHOLD = 0.005  # 0.5% 以上の乖離で警告

FX_API_URLS: tuple[str, ...] = (
    "https://api.frankfurter.dev/v1/latest?base=USD&symbols=JPY",
    "https://open.er-api.com/v1/latest/USD",
)

# WealthAdvisor 基準価額CSV（協会コード：全15銘柄）
ASSOC_CODES: dict[str, str] = {
    # 本体枠（11銘柄）
    "NOMURA_GLOBAL_SEMI_TR": "01313098",
    "EMAXIS_NIKKEI_SEMI_TR": "03311247",
    "NISSAY_SOX_TR": "29314233",
    "BIGDATA_EM_SMALL_TR": "0231119A",
    "IFREE_FANG_PLUS_TR": "04311181",
    "NZAM_BETA_SP500_TR": "25314202",
    "NISSAY_US_MEGA10_TR": "2931225B",
    "ONE_JP_DIV_SELECT_TR": "4731119B",
    "SMT_JP_DIV_ARISTOCRATS_TR": "64316168",
    "RAKUTEN_VTI_TR": "9I312179",
    "EMAXIS_SLIM_ACWI_TR": "0331418A",
    # ウォッチ枠（4銘柄）
    "NISSAY_NIKKEI_NL": "2931316B",
    "EMAXIS_SLIM_TOPIX": "03317172",
    "EMAXIS_SLIM_SP500": "03311187",
    "EMAXIS_SLIM_EM": "0331C177",
}

# instruments.json に fx_mode が無い場合のフォールバック
DEFAULT_FX_MODES: dict[str, str] = {
    "NOMURA_GLOBAL_SEMI_TR": "proxy_usd",
    "EMAXIS_NIKKEI_SEMI_TR": "none",
    "NISSAY_SOX_TR": "direct",
    "BIGDATA_EM_SMALL_TR": "proxy_usd",
    "IFREE_FANG_PLUS_TR": "direct",
    "NZAM_BETA_SP500_TR": "direct",
    "NISSAY_US_MEGA10_TR": "direct",
    "ONE_JP_DIV_SELECT_TR": "none",
    "SMT_JP_DIV_ARISTOCRATS_TR": "none",
    "RAKUTEN_VTI_TR": "direct",
    "EMAXIS_SLIM_ACWI_TR": "proxy_usd",
    "NISSAY_NIKKEI_NL": "none",
    "EMAXIS_SLIM_TOPIX": "none",
    "EMAXIS_SLIM_SP500": "direct",
    "EMAXIS_SLIM_EM": "proxy_usd",
}

# MUFG 公開JSON API を一次ソースとして使う銘柄（GitHub Actions 等で 403 が出る場合は USE_MUFG_API=0 で無効化）
MUFG_PRIMARY_IDS: set[str] = {
    "EMAXIS_SLIM_ACWI_TR",
    "EMAXIS_NIKKEI_SEMI_TR",
    "EMAXIS_SLIM_TOPIX",
    "EMAXIS_SLIM_SP500",
    "EMAXIS_SLIM_EM",
}

USE_MUFG_API: bool = os.environ.get("USE_MUFG_API", "0").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

MUFG_API_URL_TEMPLATE = (
    "https://developer.am.mufg.jp/fund_information_latest/association_fund_cd/{code}"
)

# Gemini バッチ設定
GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
GEMINI_MODEL_ENV = "GEMINI_MODEL"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_API_URL_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)


class RunTracker:
    def __init__(self) -> None:
        self.warnings: list[str] = []
        self.errors: list[str] = []
        self.gemini_status: str = "disabled"

    def warn(self, msg: str) -> None:
        print(f"[WARN] {msg}")
        self.warnings.append(msg)

    def error(self, msg: str) -> None:
        print(f"[ERROR] {msg}")
        self.errors.append(msg)


def _pct(curr: float | None, prev: float | None) -> float | None:
    if curr is None or prev in (None, 0):
        return None
    return round((curr / prev - 1.0) * 100.0, 2)


def _to_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(str(val).replace(",", "").strip())
    except ValueError:
        return None


def _normalize_date(raw_date: str | None) -> str | None:
    if not raw_date:
        return None
    digits = "".join(ch for ch in str(raw_date) if ch.isdigit())
    if len(digits) != 8:
        return None
    return f"{digits[:4]}-{digits[4:6]}-{digits[6:8]}"


def _http_get_bytes(url: str) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json,*/*",
        },
    )
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
        return resp.read()


def load_json_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def load_existing_latest(path: Path = OUTPUT_PATH) -> dict[str, Any]:
    return load_json_dict(path)


def fetch_fx_usd_jpy(
    fallback_fx: dict[str, Any] | None = None,
    fx_history: list[dict[str, Any]] | None = None,
    tracker: RunTracker | None = None,
) -> dict[str, Any] | None:
    """USD/JPY 為替レートを取得する。失敗時は既存 fx を引き継ぎ、無ければ None。"""
    now_iso = datetime.now(timezone.utc).isoformat()
    prev_rate = (
        _to_float(fallback_fx.get("rate"))
        if isinstance(fallback_fx, dict)
        else None
    )

    def _calc_change_1d(rate: float, as_of: str | None) -> float | None:
        if fx_history:
            prior = [
                row for row in fx_history
                if isinstance(row, dict)
                and _to_float(row.get("rate")) is not None
                and (as_of is None or str(row.get("as_of")) != str(as_of))
            ]
            if prior:
                prior_sorted = sorted(
                    prior,
                    key=lambda r: str(r.get("as_of") or ""),
                )
                prior_rate = _to_float(prior_sorted[-1].get("rate"))
                if prior_rate:
                    return _pct(rate, prior_rate)
        if prev_rate and (
            not isinstance(fallback_fx, dict) or str(fallback_fx.get("as_of")) != str(as_of)
        ):
            return _pct(rate, prev_rate)
        if isinstance(fallback_fx, dict):
            return _to_float(fallback_fx.get("change_1d_pct"))
        return None

    # 1. Frankfurter API
    try:
        raw = _http_get_bytes(FX_API_URLS[0])
        payload = json.loads(raw.decode("utf-8", errors="replace"))
        rates = payload.get("rates") if isinstance(payload, dict) else None
        rate = _to_float(rates.get("JPY")) if isinstance(rates, dict) else None
        if rate is not None:
            as_of = payload.get("date") if isinstance(payload, dict) else None
            rounded = round(rate, 4)
            return {
                "pair": "USD/JPY",
                "rate": rounded,
                "usd_jpy": rounded,
                "change_1d_pct": _calc_change_1d(rounded, as_of),
                "as_of": as_of,
                "source": "frankfurter",
                "fetched_at_utc": now_iso,
                "stale": False,
            }
    except (urllib.error.URLError, TimeoutError, ValueError, OSError, json.JSONDecodeError) as exc:
        msg = f"FX frankfurter failed: {exc}"
        if tracker:
            tracker.warn(msg)
        else:
            print(f"[WARN] {msg}")

    # 2. ExchangeRate-API (open)
    try:
        raw = _http_get_bytes(FX_API_URLS[1])
        payload = json.loads(raw.decode("utf-8", errors="replace"))
        rates = payload.get("rates") if isinstance(payload, dict) else None
        rate = _to_float(rates.get("JPY")) if isinstance(rates, dict) else None
        if rate is not None:
            as_of_unix = (
                _to_float(payload.get("time_last_update_unix"))
                if isinstance(payload, dict)
                else None
            )
            as_of_str = (
                datetime.fromtimestamp(as_of_unix, tz=timezone.utc).strftime("%Y-%m-%d")
                if as_of_unix is not None
                else None
            )
            rounded = round(rate, 4)
            return {
                "pair": "USD/JPY",
                "rate": rounded,
                "usd_jpy": rounded,
                "change_1d_pct": _calc_change_1d(rounded, as_of_str),
                "as_of": as_of_str,
                "source": "open.er-api",
                "fetched_at_utc": now_iso,
                "stale": False,
            }
    except (urllib.error.URLError, TimeoutError, ValueError, OSError, json.JSONDecodeError) as exc:
        msg = f"FX open.er-api failed: {exc}"
        if tracker:
            tracker.warn(msg)
        else:
            print(f"[WARN] {msg}")

    # 3. 既存 latest.json の fx を引き継ぐ
    if isinstance(fallback_fx, dict) and _to_float(fallback_fx.get("rate")) is not None:
        copied = dict(fallback_fx)
        copied["stale"] = True
        if tracker:
            tracker.warn("FX all sources failed; using stale fallback rate")
        return copied

    if tracker:
        tracker.error("FX fetch failed with no fallback available")
    return None


def fetch_wealthadvisor_series(assoc_code: str) -> list[tuple[str, float]]:
    url = (
        "https://apl.wealthadvisor.jp/webasp/yahoo-fund/fund/download.aspx"
        f"?type=1&fnc={assoc_code}"
    )
    raw = _http_get_bytes(url)
    text = raw.decode("cp932", errors="replace").lstrip("\ufeff")

    rows: list[tuple[str, float]] = []
    for cols in csv.reader(io.StringIO(text)):
        if len(cols) < 2:
            continue
        d = cols[0].strip().replace("/", "").replace("-", "")
        v = cols[1].strip().replace(",", "")
        if len(d) == 8 and d.isdigit():
            try:
                rows.append((d, float(v)))
            except ValueError:
                continue

    dedup: dict[str, float] = {d: v for d, v in rows}
    return sorted(dedup.items(), key=lambda x: x[0])


def build_metrics_from_series(
    rows: list[tuple[str, float]], source: str
) -> dict[str, Any] | None:
    if not rows:
        return None

    latest_d, latest_v = rows[-1]
    prev_v = rows[-2][1] if len(rows) >= 2 else None
    w1_v = rows[-6][1] if len(rows) >= 6 else None
    m1_v = rows[-22][1] if len(rows) >= 22 else None

    ytd_candidates = [nav for d, nav in rows if d < f"{latest_d[:4]}0101"]
    ytd_base = ytd_candidates[-1] if ytd_candidates else None

    return {
        "base_date": f"{latest_d[:4]}-{latest_d[4:6]}-{latest_d[6:8]}",
        "nav_jpy": latest_v,
        "return_1d_pct": _pct(latest_v, prev_v),
        "return_1w_pct": _pct(latest_v, w1_v),
        "return_1m_pct": _pct(latest_v, m1_v),
        "return_ytd_pct": _pct(latest_v, ytd_base),
        "source": source,
    }


def fetch_mufg_record(inst_id: str) -> dict[str, Any] | None:
    if inst_id not in MUFG_PRIMARY_IDS:
        return None
    code = ASSOC_CODES.get(inst_id)
    if not code:
        return None

    url = MUFG_API_URL_TEMPLATE.format(code=code)
    raw = _http_get_bytes(url)
    payload = json.loads(raw.decode("utf-8", errors="replace"))
    if not isinstance(payload, dict):
        return None

    result = payload.get("result") or {}
    errors = payload.get("errors") or {}
    if result.get("status") != 200 or (errors.get("count") or 0) != 0:
        return None

    datasets = payload.get("datasets") or []
    if not datasets or not isinstance(datasets[0], dict):
        return None

    rec = datasets[0]
    base_date = _normalize_date(rec.get("base_date"))
    nav_jpy = _to_float(rec.get("nav"))
    if not base_date or nav_jpy is None:
        return None

    return {
        "base_date": base_date,
        "nav_jpy": nav_jpy,
        "return_1d_pct": _to_float(rec.get("percentage_change")),
        "return_1w_pct": None,
        "return_1m_pct": _to_float(rec.get("percentage_change_1m")),
        "return_ytd_pct": None,
        "source": "mufg_api",
    }


def load_instruments(path: Path = INSTRUMENTS_PATH) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("instruments", [])


def load_manual_nav(path: Path = MANUAL_NAV_PATH) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def resolve_fund_record(
    inst_id: str,
    manual_map: dict[str, dict[str, Any]],
    tracker: RunTracker | None = None,
) -> tuple[dict[str, Any], list[tuple[str, float]]]:
    csv_record: dict[str, Any] | None = None
    series: list[tuple[str, float]] = []
    assoc_code = ASSOC_CODES.get(inst_id)
    if assoc_code:
        try:
            series = fetch_wealthadvisor_series(assoc_code)
            csv_record = build_metrics_from_series(series, "wealthadvisor_csv")
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            msg = f"CSV failed for {inst_id} ({assoc_code}): {exc}"
            if tracker:
                tracker.warn(msg)
            else:
                print(f"[WARN] {msg}")

    mufg_record: dict[str, Any] | None = None
    if USE_MUFG_API and inst_id in MUFG_PRIMARY_IDS:
        try:
            mufg_record = fetch_mufg_record(inst_id)
        except (
            urllib.error.URLError,
            TimeoutError,
            ValueError,
            OSError,
            json.JSONDecodeError,
        ) as exc:
            msg = f"MUFG API failed for {inst_id}: {exc}"
            if tracker:
                tracker.warn(msg)
            else:
                print(f"[WARN] {msg}")

    if mufg_record and csv_record:
        if mufg_record.get("base_date") != csv_record.get("base_date"):
            msg = (
                f"[DIFF] {inst_id} base_date mufg={mufg_record.get('base_date')} "
                f"csv={csv_record.get('base_date')}"
            )
            print(msg)
            if tracker:
                tracker.warnings.append(msg)
        m_nav = mufg_record.get("nav_jpy")
        c_nav = csv_record.get("nav_jpy")
        if m_nav and c_nav and abs(m_nav / c_nav - 1.0) > DIFF_NAV_THRESHOLD:
            msg = f"[DIFF] {inst_id} nav mufg={m_nav} csv={c_nav}"
            print(msg)
            if tracker:
                tracker.warnings.append(msg)

        merged = {
            **csv_record,
            **{k: v for k, v in mufg_record.items() if v is not None},
            "source": "mufg_api+wealthadvisor_csv",
        }
        return {**merged, "status": "ok"}, series

    if mufg_record:
        return {**mufg_record, "status": "ok"}, series

    if csv_record:
        return {**csv_record, "status": "ok"}, series

    manual = manual_map.get(inst_id)
    if isinstance(manual, dict) and manual.get("nav_jpy") is not None:
        return {
            "base_date": _normalize_date(manual.get("base_date")),
            "nav_jpy": float(manual["nav_jpy"]),
            "return_1d_pct": manual.get("return_1d_pct"),
            "return_1w_pct": manual.get("return_1w_pct"),
            "return_1m_pct": manual.get("return_1m_pct"),
            "return_ytd_pct": manual.get("return_ytd_pct"),
            "source": "manual_nav",
            "status": "manual",
        }, series

    return {
        "base_date": None,
        "nav_jpy": None,
        "return_1d_pct": None,
        "return_1w_pct": None,
        "return_1m_pct": None,
        "return_ytd_pct": None,
        "source": None,
        "status": "missing",
    }, series


def _fallback_daily_summary(results: dict[str, dict[str, Any]]) -> dict[str, str]:
    valid = [
        v for v in results.values()
        if not v.get("watchlist_only") and _to_float(v.get("return_1d_pct")) is not None
    ]
    if not valid:
        return {
            "entertain": "確定済みの基準価額データがないため、前日総評を算出できません。",
            "cool": "前日総評: 確定データ不足のため算出不可。",
        }
    w_1d = sum(
        (_to_float(v.get("weight_pct")) or 0.0) * (_to_float(v.get("return_1d_pct")) or 0.0)
        for v in valid
    ) / 100.0
    best = max(
        valid,
        key=lambda v: (_to_float(v.get("weight_pct")) or 0.0) * (_to_float(v.get("return_1d_pct")) or 0.0),
    )
    worst = min(
        valid,
        key=lambda v: (_to_float(v.get("weight_pct")) or 0.0) * (_to_float(v.get("return_1d_pct")) or 0.0),
    )
    worst_pt = ((_to_float(worst.get("weight_pct")) or 0.0) * (_to_float(worst.get("return_1d_pct")) or 0.0)) / 100.0
    sign = "+" if w_1d >= 0 else ""
    if worst_pt < 0:
        return {
            "entertain": f"前日の加重1Dは{sign}{w_1d:.2f}%。{best['name'][:14]}が牽引し、{worst['name'][:14]}が重しに。",
            "cool": f"前日総評: 加重1D {sign}{w_1d:.2f}%。最大寄与は{best['id']}、最大負寄与は{worst['id']}。",
        }
    return {
        "entertain": f"前日の加重1Dは{sign}{w_1d:.2f}%。{best['name'][:14]}が牽引し、マイナス寄与はなし。",
        "cool": f"前日総評: 加重1D {sign}{w_1d:.2f}%。最大寄与は{best['id']}、最大負寄与は該当なし。",
    }


def _fallback_mood_comment(rec: dict[str, Any]) -> str:
    if rec.get("status") == "missing" or _to_float(rec.get("return_1d_pct")) is None:
        return "基準価額未取得（計算除外・参照要確認）"
    d1 = _to_float(rec.get("return_1d_pct")) or 0.0
    m1 = _to_float(rec.get("return_1m_pct"))
    w1 = _to_float(rec.get("return_1w_pct"))
    lag = f"{rec['freshness']}反映：" if rec.get("freshness") not in (None, "", "D-0") else ""
    if rec.get("watchlist_only"):
        return f"{lag}本体との乖離・代替候補として確認"
    if d1 > 0.5 and m1 is not None and m1 < 0:
        return f"{lag}月次マイナス圏からの戻し局面"
    if d1 < 0.5 and w1 is not None and w1 >= 5.0:
        return f"{lag}短期は一服も週次トレンドは優位"
    return f"{lag}{'買い優勢' if d1 >= 0 else '売り優勢'}"


def generate_ai_comments_gemini(
    results: dict[str, dict[str, Any]],
    fx: dict[str, Any] | None,
    now_jst: datetime,
    tracker: RunTracker | None = None,
) -> tuple[dict[str, str], dict[str, str], str]:
    """1回のGemini API呼び出しで ai_summary と各銘柄の mood_comment を生成する。"""
    fallback_summary = _fallback_daily_summary(results)
    fallback_moods = {k: _fallback_mood_comment(v) for k, v in results.items()}

    api_key = os.environ.get(GEMINI_API_KEY_ENV, "").strip()
    if not api_key:
        if tracker:
            tracker.gemini_status = "disabled"
        return fallback_summary, fallback_moods, "disabled"

    model = os.environ.get(GEMINI_MODEL_ENV, DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    compact_rows = [
        {
            "id": k,
            "name": v.get("name"),
            "weight_pct": v.get("weight_pct", 0),
            "watchlist_only": bool(v.get("watchlist_only", False)),
            "freshness": v.get("freshness"),
            "return_1d_pct": v.get("return_1d_pct"),
            "return_1w_pct": v.get("return_1w_pct"),
            "return_1m_pct": v.get("return_1m_pct"),
            "return_ytd_pct": v.get("return_ytd_pct"),
            "fx_impact_pct": v.get("fx_impact_pct"),
        }
        for k, v in results.items()
    ]

    prompt = (
        "あなたは円建て投資信託ポートフォリオのアナリストです。"
        "入力JSONの数値・期間ねじれ・本体との比較だけを使い、日本語で短評を作成してください。\n"
        "厳守ルール:\n"
        "1. 入力にないニュース・決算・材料を創作しないこと。\n"
        "2. 1Dや為替%の単なる言い換えを避け、期間ねじれや役割・比較視点を書くこと。\n"
        "3. 「監視枠」という語は使わず、本体との比較・代替候補としての位置取りを書くこと。\n"
        "4. 各mood_commentは全角45文字以内、ai_summaryは各120文字以内。\n"
        "5. 出力は必ずJSONオブジェクトのみとし、キーは "
        '{"ai_summary": {"entertain": "...", "cool": "..."}, "mood_comments": {"<id>": "..."}} '
        "としてください。\n\n"
        f"基準日時(JST): {now_jst.isoformat()}\n"
        f"FX: {json.dumps(fx or {}, ensure_ascii=False)}\n"
        f"銘柄データ: {json.dumps(compact_rows, ensure_ascii=False)}"
    )

    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.3,
            "response_mime_type": "application/json",
        },
    }).encode("utf-8")

    url = f"{GEMINI_API_URL_TEMPLATE.format(model=model)}?key={api_key}"
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
        parts = raw["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        parsed = json.loads(text)

        ai_sum = parsed.get("ai_summary") or {}
        summary = {
            "entertain": str(ai_sum.get("entertain") or "").strip() or fallback_summary["entertain"],
            "cool": str(ai_sum.get("cool") or "").strip() or fallback_summary["cool"],
        }
        mood_map = parsed.get("mood_comments") or {}
        moods = {
            k: (str(mood_map.get(k) or "").strip() or fallback_moods[k])
            for k in results
        }
        if tracker:
            tracker.gemini_status = "ok"
        return summary, moods, "ok"
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        msg = f"Gemini batch failed, fallback to rule-based: HTTP {exc.code}: {detail}"
        if tracker:
            tracker.warn(msg)
            tracker.gemini_status = "fallback"
        else:
            print(f"[WARN] {msg}")
        return fallback_summary, fallback_moods, "fallback"
    except Exception as exc:
        msg = f"Gemini batch failed, fallback to rule-based: {exc}"
        if tracker:
            tracker.warn(msg)
            tracker.gemini_status = "fallback"
        else:
            print(f"[WARN] {msg}")
        return fallback_summary, fallback_moods, "fallback"


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    replaced = False
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_name, path)
        replaced = True
    finally:
        if not replaced and os.path.exists(tmp_name):
            os.remove(tmp_name)


def update_history_files(
    payload: dict[str, Any],
    series_by_id: dict[str, list[tuple[str, float]]],
    fx: dict[str, Any] | None,
    now_jst: datetime,
) -> None:
    HISTORY_DAILY_DIR.mkdir(parents=True, exist_ok=True)
    daily_date = now_jst.strftime("%Y-%m-%d")
    daily_path = HISTORY_DAILY_DIR / f"{daily_date}.json"
    write_json_atomic(daily_path, payload)

    prev_series = load_json_dict(HISTORY_SERIES_PATH)
    prev_instruments = (
        prev_series.get("instruments")
        if isinstance(prev_series.get("instruments"), dict)
        else {}
    )
    prev_fx_history = (
        prev_series.get("fx_history")
        if isinstance(prev_series.get("fx_history"), list)
        else []
    )

    updated_instruments: dict[str, dict[str, list[Any]]] = {}
    for inst_id, rec in payload.get("instruments", {}).items():
        existing_entry = (
            prev_instruments.get(inst_id)
            if isinstance(prev_instruments.get(inst_id), dict)
            else {}
        )
        point_map: dict[str, float] = {}

        old_dates = existing_entry.get("dates") or []
        old_navs = existing_entry.get("nav_jpy") or []
        for d, v in zip(old_dates, old_navs):
            fv = _to_float(v)
            if d and fv is not None:
                point_map[str(d)] = fv

        for d_raw, v in series_by_id.get(inst_id, []):
            iso_d = f"{d_raw[:4]}-{d_raw[4:6]}-{d_raw[6:8]}"
            point_map[iso_d] = float(v)

        base_date = rec.get("base_date")
        nav_jpy = _to_float(rec.get("nav_jpy"))
        if base_date and nav_jpy is not None:
            point_map[str(base_date)] = nav_jpy

        sorted_dates = sorted(point_map.keys())
        updated_instruments[inst_id] = {
            "dates": sorted_dates,
            "nav_jpy": [point_map[d] for d in sorted_dates],
        }

    fx_map: dict[str, dict[str, Any]] = {}
    for row in prev_fx_history:
        if isinstance(row, dict) and row.get("as_of") and _to_float(row.get("rate")) is not None:
            fx_map[str(row["as_of"])] = row
    if isinstance(fx, dict) and fx.get("as_of") and _to_float(fx.get("rate")) is not None:
        fx_map[str(fx["as_of"])] = {
            "as_of": str(fx["as_of"]),
            "rate": _to_float(fx["rate"]),
            "source": fx.get("source"),
        }
    sorted_fx_history = [fx_map[d] for d in sorted(fx_map.keys())]

    series_payload = {
        "updated_at_jst": now_jst.isoformat(),
        "instruments": updated_instruments,
        "fx_history": sorted_fx_history,
    }
    write_json_atomic(HISTORY_SERIES_PATH, series_payload)


def main() -> None:
    now_utc = datetime.now(timezone.utc)
    now_jst = now_utc.astimezone(JST)
    tracker = RunTracker()

    existing = load_existing_latest(OUTPUT_PATH)
    existing_fx = existing.get("fx") if isinstance(existing.get("fx"), dict) else None
    prev_series = load_json_dict(HISTORY_SERIES_PATH)
    fx_history = (
        prev_series.get("fx_history")
        if isinstance(prev_series.get("fx_history"), list)
        else []
    )

    instruments = load_instruments()
    manual_map = load_manual_nav()

    results: dict[str, dict[str, Any]] = {}
    series_by_id: dict[str, list[tuple[str, float]]] = {}

    for inst in instruments:
        inst_id = inst["id"]
        rec, series = resolve_fund_record(inst_id, manual_map, tracker=tracker)
        series_by_id[inst_id] = series
        fx_mode = inst.get("fx_mode") or DEFAULT_FX_MODES.get(inst_id, "none")
        results[inst_id] = {
            "id": inst_id,
            "name": inst.get("name"),
            "weight_pct": inst.get("weight_pct", 0),
            "watchlist_only": bool(inst.get("watchlist_only", False)),
            "fx_mode": fx_mode,
            **rec,
        }

    fx = fetch_fx_usd_jpy(fallback_fx=existing_fx, fx_history=fx_history, tracker=tracker)
    fx_chg = _to_float(fx.get("change_1d_pct")) if isinstance(fx, dict) else None
    for inst_id, rec in results.items():
        fx_mode = rec.get("fx_mode") or DEFAULT_FX_MODES.get(inst_id, "none")
        rec["fx_impact_pct"] = 0.0 if fx_mode == "none" else fx_chg

    ai_summary, mood_comments, gemini_status = generate_ai_comments_gemini(
        results, fx, now_jst, tracker=tracker
    )
    for inst_id, rec in results.items():
        rec["mood_comment"] = mood_comments[inst_id]

    ok_count = sum(1 for v in results.values() if v["status"] in ("ok", "manual"))
    missing_ids = [k for k, v in results.items() if v["status"] == "missing"]
    fx_stale = bool(fx.get("stale")) if isinstance(fx, dict) else True

    if tracker.errors or ok_count == 0:
        run_status = "error"
    elif tracker.warnings or missing_ids or fx_stale or gemini_status == "fallback":
        run_status = "warn"
    else:
        run_status = "ok"

    run_meta = {
        "run_status": run_status,
        "gemini_status": gemini_status,
        "resolved_count": ok_count,
        "total_count": len(results),
        "missing_ids": missing_ids,
        "fx_source": fx.get("source") if isinstance(fx, dict) else None,
        "fx_stale": fx_stale,
        "warnings": tracker.warnings,
        "errors": tracker.errors,
    }

    payload = {
        "generated_at_utc": now_utc.isoformat(),
        "updated_at_jst": now_jst.isoformat(),
        "base_currency": "JPY",
        "fx": fx,
        "run_meta": run_meta,
        "ai_summary": ai_summary,
        "instruments": results,
    }
    write_json_atomic(OUTPUT_PATH, payload)
    update_history_files(payload, series_by_id, fx, now_jst)

    fx_rate = fx.get("rate") if isinstance(fx, dict) else None
    print(
        f"Done: {ok_count}/{len(results)} instruments resolved "
        f"(USD/JPY={fx_rate}, status={run_status}, gemini={gemini_status}) -> "
        f"{OUTPUT_PATH} & {HISTORY_SERIES_PATH}"
    )


if __name__ == "__main__":
    main()
