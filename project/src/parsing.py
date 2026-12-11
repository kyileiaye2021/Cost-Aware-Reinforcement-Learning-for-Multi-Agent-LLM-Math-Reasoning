import re

NUM_RE = re.compile(r"(?<![\w.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
FINAL_RE = re.compile(r"answer\s*:\**", re.I)
VERDICT_RE = re.compile(r"Verdict:\s*\**\s*(INCORRECT|CORRECT)", re.I)


def _clean(s):
    return s.replace(",", "")


def _final_line_number(text):
    marks = list(FINAL_RE.finditer(text))
    if not marks:
        return None
    tail = text[marks[-1].end():marks[-1].end() + 200].lstrip()
    m = NUM_RE.search(tail.split("\n")[0])
    return _clean(m.group(0)) if m else None


def parse_answer(text):
    if not text:
        return None
    n = _final_line_number(text)
    if n is not None:
        return n
    nums = NUM_RE.findall(text)
    return _clean(nums[-1]) if nums else None


def has_final_line(text):
    return bool(text) and _final_line_number(text) is not None


def parse_verdict(text):
    m = VERDICT_RE.search(text or "")
    return m.group(1).upper() if m else None


def same(x, y):
    try:
        return abs(float(x) - float(y)) < 1e-4
    except (TypeError, ValueError):
        return False
