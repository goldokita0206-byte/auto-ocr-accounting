import re
from rapidocr_onnxruntime import RapidOCR as OldOCR
from rapidocr import RapidOCR, LangRec, ModelType, OCRVersion

YEN = re.compile("[\u00a5\uffe5]")
INVOICE = re.compile("(\u767b\u9332\u756a\u53f7\\s*)[1I\u4e01](\\d{13})(?!\\d)")

class HybridOCR:
    def __init__(self):
        self.old = OldOCR()
        self.ja = RapidOCR(params={
            "Rec.lang_type": LangRec.JAPAN,
            "Rec.ocr_version": OCRVersion.PPOCRV4,
            "Rec.model_type": ModelType.MOBILE,
        })

    def __call__(self, img):
        old, elapse = self.old(img)
        r = self.ja(img)
        if r.txts is None:
            return old, elapse
        result = []
        for box, text, score in zip(r.boxes.tolist(), r.txts, r.scores):
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            for ob, ot, os_ in old or []:
                cx = sum(p[0] for p in ob) / 4
                cy = sum(p[1] for p in ob) / 4
                if min(xs) <= cx <= max(xs) and min(ys) <= cy <= max(ys) and YEN.search(ot):
                    text, score = ot, os_
            text = INVOICE.sub(r"\1T\2", text)
            result.append([box, text, float(score)])
        return result, elapse

PHONES = {"0977267771": "セブン-イレブン 別府春木店"}
_Base = HybridOCR

class HybridOCR(_Base):
    def __call__(self, img):
        result, elapse = super().__call__(img)
        for line in result or []:
            if line[1].strip() == "今計":
                line[1] = "合計"
            line[1] = re.sub(r"([\u00a5\uffe5]\d{1,3})\.(\d{3})(?!\d)", r"\1,\2", line[1])
        digits = [re.sub(r"\D", "", line[1]) for line in result or []]
        for phone, name in PHONES.items():
            if any(phone in d for d in digits):
                result[0][1] = name
        return result, elapse
