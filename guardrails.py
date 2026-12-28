# --- OCR_TYPO_DICT_START ---
import json as _json
from pathlib import Path as _Path

DEFAULT_TYPO_DICT_PATH = _Path(__file__).resolve().parent / 'ocr_typo_dict.json'

def load_ocr_typo_dict(dict_path=None):
    path = _Path(dict_path) if dict_path else DEFAULT_TYPO_DICT_PATH
    suspects = {'ユーヨーニ'}
    patterns = [re.compile(r'ー{2,}')]
    if path.exists():
        try:
            data = _json.loads(path.read_text(encoding='utf-8'))
            items = data.get('known_suspects', [])
            if isinstance(items, list):
                suspects = {str(x).strip() for x in items if str(x).strip()}
            raw_patterns = data.get('regex_patterns', [])
            if isinstance(raw_patterns, list):
                compiled = []
                for pat in raw_patterns:
                    try:
                        compiled.append(re.compile(str(pat)))
                    except re.error:
                        continue
                if compiled:
                    patterns = compiled
        except Exception:
            pass
    return suspects, patterns
# --- OCR_TYPO_DICT_END ---

import re
from typing import Any

INVOICE_RE = re.compile(r"\bT\d{13}\b")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<!\d)(?:0\d{1,4}-\d{1,4}-\d{3,4}|0[789]0\d{8})(?!\d)")
POSTAL_RE = re.compile(r"〒?\s*\d{3}-\d{4}")
MYNUMBER_CANDIDATE_RE = re.compile(r"(?<!\d)\d{12}(?!\d)")
BANK_ACCT_RE = re.compile(r"(口座番号|普通|当座)\s*[:：]?\s*\d{6,8}")

KNOWN_OCR_SUSPECT_ITEMS = {
    "ユーヨーニ",
}
OCR_SUSPECT_RE = re.compile(r"(?:[ァ-ヶー]{2,}ー[ァ-ヶー]{1,}|[ァ-ヶ]{1,2}ー[ァ-ヶ]{1,2})")


def mask_pii_for_external_ai(text: str) -> dict[str, Any]:
    src = text or ""
    mynumber_risk = bool(MYNUMBER_CANDIDATE_RE.search(src))
    masked = MYNUMBER_CANDIDATE_RE.sub("[削除済_特定個人情報]", src)
    masked = EMAIL_RE.sub("[MAIL]", masked)
    masked = PHONE_RE.sub("[TEL]", masked)
    masked = POSTAL_RE.sub("[ZIP]", masked)
    masked = BANK_ACCT_RE.sub(r"\1 [ACCT]", masked)

    detected = []
    if mynumber_risk:
        detected.append("mynumber_risk")
    if EMAIL_RE.search(src):
        detected.append("email")
    if PHONE_RE.search(src):
        detected.append("phone")
    if POSTAL_RE.search(src):
        detected.append("postal")
    if BANK_ACCT_RE.search(src):
        detected.append("bank_account")

    return {
        "masked_text": masked,
        "has_pii": bool(detected),
        "mynumber_risk": mynumber_risk,
        "detected_types": detected,
    }


def validate_invoice_number(invoice_no: str | None) -> tuple[bool, str]:
    if not invoice_no:
        return False, "missing"
    cleaned = invoice_no.strip().upper()
    if INVOICE_RE.fullmatch(cleaned):
        return True, cleaned
    return False, "invalid_format"


def detect_ocr_suspect(item_name: str) -> tuple[bool, str | None]:
    name = (item_name or "").strip()
    if not name:
        return False, None
    if name in KNOWN_OCR_SUSPECT_ITEMS:
        return True, "known_ocr_suspect"
    if re.search(r"ー{2,}", name): return True, "katakana_typo_suspect"
    return False, None


def evaluate_review_queue(
    *,
    item_name: str,
    amount: int,
    invoice_no: str | None,
    account_category: str,
    calc_ok: bool = True,
    ocr_confidence: float = 1.0,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if "お預" in item_name or "お釣" in item_name:
        return False, ["settlement_row_excluded"]

    inv_ok, inv_status = validate_invoice_number(invoice_no)
    if not inv_ok:
        # インボイス未記載は承認キュー（要確認）の対象から外し、情報フラグのみ付与
        reasons.append(f"invoice_{inv_status}_info")

    needs_review = False
    if amount >= 10000:
        reasons.append("amount_ge_10000")
        needs_review = True
    if inv_status == "invalid_format":
        needs_review = True
    if not calc_ok:
        reasons.append("amount_mismatch")
        needs_review = True
    if account_category == "要確認":
        reasons.append("category_uncertain")
        needs_review = True
    if ocr_confidence < 0.75:
        reasons.append("low_ocr_confidence")
        needs_review = True

    suspect, suspect_reason = detect_ocr_suspect(item_name)
    if suspect and suspect_reason:
        reasons.append(suspect_reason)
        needs_review = True

    return needs_review, reasons

# --- INVOICE_NORMALIZER_START ---
from dataclasses import dataclass

_INVOICE_STRICT_RE = re.compile(r"\bT(\d{13})(?!\d)")
_INVOICE_LOOSE_RE = re.compile(r"T\s*([0-9０-９]{13,})")
_FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")

@dataclass
class InvoiceCheckResult:
    invoice_no: str | None
    digits_only: str | None
    raw_length: int
    status: str
    warning: str | None = None

def normalize_invoice_number(raw_value: str | None, issue_year: str | None = None) -> InvoiceCheckResult:
    if not raw_value:
        return InvoiceCheckResult(None, None, 0, "missing", "適格番号が未検出です")

    text = str(raw_value).translate(_FULLWIDTH_DIGITS).strip().upper()
    if not text.startswith("T") and re.fullmatch(r"\d{13,}", text):
        text = "T" + text

    m_strict = _INVOICE_STRICT_RE.search(text)
    if m_strict:
        digits = m_strict.group(1)
        return InvoiceCheckResult(f"T{digits}", digits, 14, "ok")

    m_loose = _INVOICE_LOOSE_RE.search(text)
    if m_loose:
        digits = re.sub(r"\D", "", m_loose.group(1))
        raw_len = len(digits) + 1
        if len(digits) > 13:
            trimmed = digits[:13]
            tail = digits[13:]
            reason = f"末尾に余分な数字({tail})が連結されていたため先頭13桁へ補正しました"
            if issue_year and tail.startswith(str(issue_year)[:4]):
                reason = f"末尾に発行年({tail})が連結されていたため先頭13桁へ補正しました"
            return InvoiceCheckResult(
                invoice_no=f"T{trimmed}",
                digits_only=trimmed,
                raw_length=raw_len,
                status="trimmed_trailing_year",
                warning=reason,
            )

    digits_only = re.sub(r"\D", "", text)
    return InvoiceCheckResult(
        invoice_no=None,
        digits_only=digits_only or None,
        raw_length=len(text),
        status="invalid_length",
        warning=f"適格登録番号の桁数が不正です（現在{len(digits_only)}桁 / 通常13桁）",
    )
# --- INVOICE_NORMALIZER_END ---
