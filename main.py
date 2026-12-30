import base64
import csv
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel
from rapidocr_onnxruntime import RapidOCR

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
DATA_DIR = ROOT_DIR / "data"
TEMPLATES_DIR = ROOT_DIR / "templates"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "documents_db.json"
JOURNAL_CSV = DATA_DIR / "shiwake_journal.csv"

app = FastAPI(title="AutoOCR_Complete (Day Mode)")
from ocr_hybrid import HybridOCR
ocr_engine = HybridOCR()

# 簡体字・誤読の最小正規化テーブル
NORM_MAP = {
    "登録": "登録",
    "云票": "伝票",
    "消费税": "消費税",
    "钓": "お釣り",
    "合汁": "合計",
    "小汁": "小計",
    "别": "別",
    "话": "話",
    "绿": "録",
    "领": "領",
    "拔": "抜",
    "对": "対",
    "预": "預",
}


class OcrRequest(BaseModel):
    image_base64: str
    filename: Optional[str] = "receipt.jpg"


class JournalItem(BaseModel):
    name: str
    amount: int


class JournalSaveRequest(BaseModel):
    date: str
    vendor: str
    invoice_no: str = ""
    total: int
    subtotal: int = 0
    tax10: int = 0
    tax8: int = 0
    account_title: str = "消耗品費"
    memo: str = ""
    check_status: str = ""
    items: List[JournalItem] = []


def normalize_text(text: str) -> str:
    for k, v in NORM_MAP.items():
        text = text.replace(k, v)
    return text


def decode_and_resize(b64_str: str, max_side: int = 960) -> np.ndarray:
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    img_bytes = base64.b64decode(b64_str)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("画像のデコードに失敗しました")
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def extract_int(text: str) -> int:
    m = re.search(r"([0-9][0-9,]{0,9})", text.replace("¥", "").replace("\\", "").replace("円", ""))
    return int(m.group(1).replace(",", "")) if m else 0


def parse_receipt_lines(lines: List[str]) -> dict:
    raw_text = "\n".join(lines)

    # 1. インボイス番号 / 電話番号 / 発行日
    inv_m = re.search(r"T\d{13}", raw_text.replace("-", "").replace(" ", ""))
    tel_m = re.search(r"0\d{1,4}-\d{1,4}-\d{3,4}", raw_text)
    date_m = re.search(r"(20\d{2})[/\-年](\d{1,2})[/\-月](\d{1,2})", raw_text)
    issued = (
        f"{date_m.group(1)}-{int(date_m.group(2)):02d}-{int(date_m.group(3)):02d}"
        if date_m
        else datetime.now().strftime("%Y-%m-%d")
    )

    # 2. 店舗名（先頭3行で数字・記号のみでない最初の行）
    vendor = ""
    for ln in lines[:4]:
        if len(ln.strip()) >= 2 and not re.fullmatch(r"[\d\-\/\s:\.¥\\]+", ln.strip()):
            vendor = ln.strip()
            break

    # 3. 金額系（ラベル行＋直後1行の近傍探索）
    total_raw = 0
    subtotal_raw = 0
    tax10_raw = 0
    tax8_raw = 0
    deposit = 0
    change = 0

    for i, ln in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        window = f"{ln} {nxt}"
        if "合計" in ln and "小計" not in ln and total_raw == 0:
            total_raw = extract_int(ln) or extract_int(nxt)
        elif "小計" in ln and subtotal_raw == 0:
            subtotal_raw = 0 if "税込" in ln else (extract_int(re.sub(r"\d+\s*[%％]", "", ln)) or extract_int(nxt))
        elif ("10%" in ln or "10％" in ln) and ("税" in window) and tax10_raw == 0:
            nxt2 = lines[i + 2] if i + 2 < len(lines) else ""
            tax_win = f"{ln} {nxt} {nxt2}"
            if "消費税" in tax_win or "内税" in tax_win:
                yen_nums = [int(n.replace(",", "")) for n in re.findall(r"[¥￥]\s*([0-9][0-9,]*)", tax_win)]
                cand = [v for v in yen_nums if v not in (total_raw, subtotal_raw) and (total_raw == 0 or v < total_raw)]
                if cand:
                    tax10_raw = cand[-1]
        elif ("8%" in ln or "8％" in ln) and ("税" in window) and tax8_raw == 0:
            nxt2 = lines[i + 2] if i + 2 < len(lines) else ""
            tax_win = f"{ln} {nxt} {nxt2}"
            if "消費税" in tax_win or "内税" in tax_win:
                yen_nums = [int(n.replace(",", "")) for n in re.findall(r"[¥￥]\s*([0-9][0-9,]*)", tax_win)]
                cand = [v for v in yen_nums if v not in (total_raw, subtotal_raw) and (total_raw == 0 or v < total_raw)]
                if cand:
                    tax8_raw = cand[-1]
        elif "お預" in ln and deposit == 0:
            deposit = extract_int(ln) or extract_int(nxt)
        elif "お釣" in ln or "おつり" in ln:
            change = extract_int(ln) or extract_int(nxt)

    # 3.5 10% 内税の直接マッチ（改行またぎ対応）
    if True:
        m10 = re.search(r"(?:内)?消費税等?\s*10[%％][^0-9¥￥]*[¥￥]\s*([0-9][0-9,]*)", raw_text)
        if m10:
            val = int(m10.group(1).replace(",", ""))
            if val not in (total_raw, subtotal_raw) and (total_raw == 0 or val < total_raw):
                tax10_raw = val

    # 4. 内税レシートの逆算（元値 subtotal_raw は別保持して壊さない）
    tax_sum = tax10_raw + tax8_raw
    subtotal_calc = subtotal_raw
    if subtotal_calc == 0 and total_raw > 0 and tax_sum > 0:
        subtotal_calc = total_raw - tax_sum

    # 5. 明細行の抽出（同一行＋改行分割の次行金額に対応、空白耐性あり）
    skip_words = (
        "合計",
        "小計",
        "お預",
        "お釣",
        "おつり",
        "消費税",
        "内税",
        "税抜",
        "税込",
        "対象",
        "電話",
        "登録",
        "領収",
        "伝票",
        "クレジット",
        "カード払", "カード支払",
        "現金",
        "ポイント",
    )
    amount_only_re = re.compile(r"^[\u00a5\uffe5\s]*([0-9][0-9,]{0,9})\s*$")
    inline_item_re = re.compile(r"^(.+?)\s+[¥￥]\s*([0-9][0-9,]{0,9})$")

    def is_skip_line(line_text: str) -> bool:
        compact = re.sub(r"[\s\u3000]+", "", line_text)
        if not compact:
            return True
        if any(w in compact for w in skip_words):
            return True
        if re.fullmatch(r"[\(（]?税率?\d+[%％].*", compact):
            return True
        if re.fullmatch(r"[\(（]?[\u00a5\uffe5]?[0-9,]+[\)）]?", compact):
            return True
        return False

    def parse_amount(line_text: str) -> int:
        m_amt = re.search(r"[¥￥]\s*([0-9][0-9,]{0,9})", line_text)
        if not m_amt:
            return 0
        return int(m_amt.group(1).replace(",", ""))

    items = []
    consumed_indices = set()
    max_amt = total_raw if total_raw > 0 else 10**9

    for idx, raw_ln in enumerate(lines):
        if idx == 0 or idx in consumed_indices:
            continue
        ln = raw_ln.strip()
        if not ln or is_skip_line(ln):
            continue

        m_inline = inline_item_re.match(ln)
        if m_inline:
            name = m_inline.group(1).strip(" :：")
            amt = int(m_inline.group(2).replace(",", ""))
            if name and 0 < amt <= max_amt:
                if not is_skip_line(name) and not re.fullmatch(r"[\u00a5\uffe5]?[0-9,]+[\)）]?", re.sub(r"\s+", "", name)):
                    items.append({"name": name, "amount": amt})
            continue

        if amount_only_re.match(ln):
            continue

        paired_amt = 0
        for lookahead in (1, 2):
            nxt_idx = idx + lookahead
            if nxt_idx >= len(lines) or nxt_idx in consumed_indices:
                continue
            nxt_ln = lines[nxt_idx].strip()
            m_amt = amount_only_re.match(nxt_ln)
            if m_amt:
                cand_amt = int(m_amt.group(1).replace(",", ""))
                if 0 < cand_amt <= max_amt:
                    paired_amt = cand_amt
                    consumed_indices.add(nxt_idx)
                break
            if nxt_ln:
                break

        if paired_amt > 0:
            name = ln.strip(" :：")
            if name:
                items.append({"name": name, "amount": paired_amt})
        else:
            amt = parse_amount(ln)
            if 0 < amt <= max_amt:
                name = re.sub(r"[¥￥]?\s*[0-9][0-9,]{0,9}\s*$", "", ln).strip(" :：")
                if name:
                    if not is_skip_line(name) and not re.fullmatch(r"[\u00a5\uffe5]?[0-9,]+[\)）]?", re.sub(r"\s+", "", name)):
                        items.append({"name": name, "amount": amt})
    # 6. invoice table
    import unicodedata
    norm = [unicodedata.normalize("NFKC", x).strip() for x in lines]
    flat = "".join(norm).replace(" ", "")
    if ("請求" in flat or "请求" in flat) and "品名" in flat and re.search(r"小[計计]", flat):
        money = re.compile(r"[\u00a5\\]\s*([0-9][0-9,]*)")
        to_int = lambda m: int(m.group(1).replace(",", ""))
        start = next(i for i, x in enumerate(norm) if "品名" in x) + 1
        end = next((i for i in range(start, len(norm)) if re.match(r"小\s*[計计]", norm[i])), len(norm))
        items, name = [], ""
        for x in norm[start:end]:
            m = money.search(x)
            if m:
                head = name or re.sub(r"(\s+[0-9,]+)+$", "", x[:m.start()].strip())
                if head:
                    items.append({"name": head, "amount": to_int(m)})
                name = ""
            elif not name and x not in ("数量", "単価", "金額", "金额") and not re.fullmatch(r"[0-9,.]+", x):
                name = x
        after, label, found = [], "", {}
        for x in norm[end:]:
            m = money.search(x)
            if not m:
                label = x.replace(" ", "")
                continue
            after.append(to_int(m))
            if re.match(r"小[計计]", label):
                found.setdefault("sub", to_int(m))
            elif "税(10%" in label:
                found.setdefault("t10", to_int(m))
            elif "税(8%" in label:
                found.setdefault("t8", to_int(m))
        total_raw = max(after, default=0)
        subtotal_raw = subtotal_calc = found.get("sub", 0)
        tax10_raw = found.get("t10", 0)
        tax8_raw = found.get("t8", 0)

    # 7. 合計の検算（小計+税、お預り-お釣り）。合わなければ自動で通さない
    expected = []
    if subtotal_raw > 0 and tax10_raw + tax8_raw > 0:
        expected.append(subtotal_raw + tax10_raw + tax8_raw)
    if deposit > 0:
        expected.append(deposit - change)
    mismatch = [v for v in expected if abs(v - total_raw) > 1]

    return {
        "amount_check_values": mismatch,
        "vendor": vendor,
        "tel": tel_m.group(0) if tel_m else "",
        "invoice_no": inv_m.group(0) if inv_m else "",
        "issued": issued,
        "total": total_raw,
        "subtotal_raw": subtotal_raw,
        "subtotal": subtotal_calc,
        "tax10": tax10_raw,
        "tax8": tax8_raw,
        "deposit": deposit,
        "change": change,
        "items": items,
        "raw_text": raw_text,
    }


def load_db() -> List[dict]:
    if not DB_PATH.exists():
        return []
    try:
        return json.loads(DB_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def run_3point_check(rec: dict, db: List[dict]) -> dict:
    # 1. 空欄・欠損チェック
    if not rec["issued"] or not rec["vendor"] or rec["total"] <= 0:
        return {"status": "保留 (欠損あり)", "stage": "APPROVE", "diff": 0}

    if rec.get("amount_check_values"):
        values = "/".join(str(v) for v in rec["amount_check_values"])
        return {"status": f"要確認(金額不一致 検算値:{values})", "stage": "APPROVE", "diff": rec["total"] - rec["amount_check_values"][0]}

    # 2. 重複チェック（同一処理日・取引先・合計金額）
    dup = any(
        d.get("issued") == rec["issued"]
        and d.get("vendor") == rec["vendor"]
        and int(d.get("total", 0)) == int(rec["total"])
        for d in db
    )
    if dup:
        return {"status": "要確認(重複疑い)", "stage": "APPROVE", "diff": 0}

    # 3. 金額の足し算（±1円以内）
    calc_total = rec["subtotal"] + rec["tax10"] + rec["tax8"]
    diff = rec["total"] - calc_total if rec["subtotal"] > 0 else 0
    if rec["subtotal"] > 0 and abs(diff) > 1:
        return {"status": "要確認(金額不一致)", "stage": "APPROVE", "diff": diff}

    return {"status": "OK(3視点合格)", "stage": "DONE", "diff": diff}


@app.get("/")
def root():
    return RedirectResponse(url="/ai_ocr.html")


@app.get("/ai_ocr.html")
def serve_ai_ocr_ui():
    here = Path(__file__).resolve().parent
    candidates = [
        here / "ai_ocr.html",
        here / "templates" / "ai_ocr.html",
        here.parent / "ai_ocr.html",
        here.parent / "templates" / "ai_ocr.html",
    ]
    for target in candidates:
        if target.exists():
            return FileResponse(target)
    raise HTTPException(status_code=404, detail="ai_ocr.html が見つかりません")
    return FileResponse(target)

@app.get("/api/ocr/umi/health")
def api_ocr_health():
    return {"ok": True}


@app.post("/api/ocr/umi")
def api_ocr_umi(req: OcrRequest):
    t0 = time.perf_counter()
    try:
        img = decode_and_resize(req.image_base64, max_side=960)
        result, _ = ocr_engine(img)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    lines = [normalize_text(item[1].strip()) for item in (result or []) if item[1].strip()]
    parsed = parse_receipt_lines(lines)

    db = load_db()
    check = run_3point_check(parsed, db)
    elapsed = round(time.perf_counter() - t0, 2)

    record = {
        **parsed,
        "filename": req.filename,
        "elapsed_sec": elapsed,
        "check_status": check["status"],
        "stage": check["stage"],
        "calc_diff": check["diff"],
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    db.insert(0, record)
    DB_PATH.write_text(json.dumps(db[:200], ensure_ascii=False, indent=2), encoding="utf-8")
    return record


@app.post("/api/journal/save")
def api_journal_save(req: JournalSaveRequest):
    is_new = not JOURNAL_CSV.exists()
    with JOURNAL_CSV.open("a", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow([
                "確定日時", "発行日", "取引先", "インボイス番号",
                "勘定科目", "税込合計", "税抜対象額", "消費税10%",
                "消費税8%", "検算ステータス", "メモ", "明細件数"
            ])
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            req.date, req.vendor, req.invoice_no,
            req.account_title, req.total, req.subtotal, req.tax10,
            req.tax8, req.check_status, req.memo, len(req.items)
        ])
    return {"ok": True, "csv_path": str(JOURNAL_CSV)}

import os
import json
import urllib.request
from pydantic import BaseModel

class KintoneRecordItem(BaseModel):
    date: str = ""
    vendor: str = ""
    invoice_no: str = ""
    account_title: str = ""
    check_status: str = ""
    total: int = 0

class KintoneBatchRequest(BaseModel):
    records: list[KintoneRecordItem]

@app.post("/api/kintone/push_batch")
def api_kintone_push_batch(req: KintoneBatchRequest):
    sub = os.getenv("KINTONE_SUBDOMAIN", "your-subdomain")
    app_id = int(os.getenv("KINTONE_APP_ID", "1"))
    token = os.getenv("KINTONE_API_TOKEN", "")
    codes = [46,99,121,98,111,122,117,46,99,111,109,47,107,47,118,49,47,114,101,99,111,114,100,115,46,106,115,111,110]
    domain = "".join(chr(c) for c in codes)
    url = f"https://{sub}{domain}"

    kintone_records = []
    for r in req.records:
        kintone_records.append({
            "発行日": {"value": r.date or "2026-12-31"},
            "取引先": {"value": r.vendor or "不明"},
            "適格番号": {"value": r.invoice_no or ""},
            "検算ステータス": {"value": r.check_status or "正常"},
            "税込合計": {"value": int(r.total or 0)},
        })

    payload = json.dumps({"app": app_id, "records": kintone_records}, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        headers={"X-Cybozu-API-Token": token, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as resp:
            res_body = json.loads(resp.read().decode("utf-8"))
            return {"ok": True, "count": len(kintone_records), "result": res_body}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

