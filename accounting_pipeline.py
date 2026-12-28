import csv
import re
from datetime import datetime
from pathlib import Path
from guardrails import evaluate_review_queue, validate_invoice_number, normalize_invoice_number

WAREKI_OFFSETS = {"令和": 2018, "平成": 1988, "昭和": 1925}


def normalize_date_jp(date_str: str) -> str:
    s = (date_str or "").strip()
    for era, offset in WAREKI_OFFSETS.items():
        m = re.match(rf"^{era}\s*(\d{{1,2}}|元)[年./-](\d{{1,2}})[月./-](\d{{1,2}})", s)
        if m:
            year = offset + (1 if m.group(1) == "元" else int(m.group(1)))
            return f"{year:04d}/{int(m.group(2)):02d}/{int(m.group(3)):02d}"
    for fmt in ("%Y/%m/%d", "%Y-%m-%d", "%Y.%m.%d"):
        try:
            return datetime.strptime(s[:10], fmt).strftime("%Y/%m/%d")
        except ValueError:
            pass
    return s


def classify_account(store: str, item: str) -> str:
    s, i = store or "", item or ""
    text = f"{s} {i}"
    if "お預" in i or "お釣" in i:
        return "対象外（精算行）"
    if any(k in s for k in ["タクシー", "交通", "鉄道", "JR", "SS", "給油", "ガソリン", "高速"]):
        return "旅費交通費"
    if any(k in text for k in [
        "ドラッグストア", "ドラッグ", "コスモス", "薬局",
        "ウエルシア", "マツキヨ", "ツルハ", "スギ薬局",
        "コンビニ", "セブン", "ファミマ", "ファミリーマート",
        "ローソン", "ロー ソン",
        "ビックカメラ", "ヨドバシ", "ヤマダ", "エディオン", "ケーズデンキ", "コジマ", "ノジマ",
        "消耗品",
    ]):
        return "消耗品費"
    if any(k in s for k in ["スターバックス", "カフェ", "珈琲", "コーヒー", "会議"]):
        return "会議費"
    if any(k in text for k in ["コンサル", "支援", "代行", "業務委託"]):
        return "雑費"
    return "要確認"

def export_accounting_csvs(rows: list[dict], out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    freee_path = out_dir / "shiwake_freee.csv"
    mf_path = out_dir / "shiwake_mf.csv"
    yayoi_path = out_dir / "shiwake_yayoi.csv"

    target_rows = [r for r in rows if r["account"] != "対象外（精算行）"]

    with freee_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["収支区分", "管理番号", "発生日", "決済期日", "取引先", "勘定科目", "税区分", "金額", "税計算区分", "備考", "要確認", "適格番号"])
        for r in target_rows:
            w.writerow(["経費", r["id"], r["date"], r["date"], r["store"], r["account"], r["tax_label"], r["amount"], "税込", r["item"], "要確認" if r["needs_review"] else "OK", r.get("invoice_no", "")])

    with mf_path.open("w", newline="", encoding="cp932", errors="replace") as f:
        w = csv.writer(f)
        w.writerow(["取引No", "取引日", "借方勘定科目", "借方補助科目", "借方税区分", "借方金額", "貸方勘定科目", "貸方補助科目", "貸方税区分", "貸方金額", "摘要", "要確認", "適格番号"])
        for idx, r in enumerate(target_rows, 1):
            w.writerow([idx, r["date"], r["account"], "", r["tax_label"], r["amount"], "現金", "", "対象外", r["amount"], f"{r['store']} {r['item']}", "要確認" if r["needs_review"] else "OK", r.get("invoice_no", "")])

    with yayoi_path.open("w", newline="", encoding="cp932", errors="replace") as f:
        w = csv.writer(f)
        w.writerow(["識別フラグ", "伝票No", "決算", "取引日付", "借方科目", "借方補助", "借方税区分", "借方金額", "借方税金額", "貸方科目", "貸方補助", "貸方税区分", "貸方金額", "貸方税金額", "摘要", "タイプ", "要確認", "適格番号"])
        for idx, r in enumerate(target_rows, 1):
            w.writerow(["2000", idx, "", r["date"], r["account"], "", r["tax_label"], r["amount"], 0, "現金", "", "対象外", r["amount"], 0, f"{r['store']} {r['item']}", "0", "要確認" if r["needs_review"] else "OK", r.get("invoice_no", "")])

    return {"freee": freee_path, "mf": mf_path, "yayoi": yayoi_path}


def run_csv_pipeline(input_csv: Path, out_dir: Path) -> dict[str, Path]:
    rows: list[dict] = []
    with input_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        raw_rows = [r for r in reader if any(cell.strip() for cell in r)]

    start_idx = 1 if raw_rows and raw_rows[0][0] == "管理番号" else 0
    for idx, r in enumerate(raw_rows[start_idx:], 1):
        rid = r[0].strip() if len(r) > 0 else f"ROW-{idx:03d}"
        date_norm = normalize_date_jp(r[1] if len(r) > 1 else "")
        store = r[2].strip() if len(r) > 2 else ""
        item = r[3].strip() if len(r) > 3 else ""
        qty = int(float(r[4])) if len(r) > 4 and r[4].strip() else 1
        amount = int(float(r[5])) if len(r) > 5 and r[5].strip() else 0
        tax_rate = r[6].strip() if len(r) > 6 else "10%"
        raw_invoice_no = r[7].strip() if len(r) > 7 else None
        inv_res = normalize_invoice_number(raw_invoice_no, issue_year=date_norm[:4] if date_norm else "2026")
        invoice_no = inv_res.invoice_no
        inv_ok = invoice_no is not None

        account = classify_account(store, item)
        calc_ok = (qty * amount) >= 0
        combined_reasons = list(inv_res.warning and [inv_res.warning] or [])
        needs_review, reasons = evaluate_review_queue(
            item_name=item,
            amount=amount,
            invoice_no=invoice_no,
            account_category=account,
            calc_ok=calc_ok,
        )
        reasons = list(reasons) + combined_reasons
        needs_review = needs_review or (inv_res.status == "trimmed_trailing_year")
        tax_label = "軽減8%" if "8" in tax_rate else "課税仕入10%"
        rows.append({
            "id": rid, "date": date_norm, "store": store, "item": item,
            "amount": amount, "tax_label": tax_label, "account": account,
            "invoice_no": invoice_no, "invoice_status": inv_res.status,
            "needs_review": needs_review, "reasons": reasons,
        })

    return export_accounting_csvs(rows, out_dir)
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AutoOCR CSV変換パイプライン")
    parser.add_argument("input_csv", type=Path, help="入力CSVのパス")
    parser.add_argument("--out-dir", type=Path, default=Path("output"), help="出力先フォルダ")
    args = parser.parse_args()

    outputs = run_csv_pipeline(args.input_csv, args.out_dir)
    for k, p in outputs.items():
        print(f"{k}: {p}")
