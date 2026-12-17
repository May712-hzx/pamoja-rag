"""Text utilities shared by retrieval, calibration, search and evaluation."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher

TOKEN_RE = re.compile(r"[a-zà-ÿ0-9]+(?:['’][a-zà-ÿ0-9]+)?")
WORD_RE = re.compile(r"\S+")
WS_RE = re.compile(r"\s+")
SENT_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|\n+")
EDGE_PUNCT = " \t\r\n.,;:!?\"'“”‘’()[]{}<>—–-…/\\|"

# A compact Swahili stopword list. It is used only for candidate pruning and
# feature engineering; BM25 deliberately keeps every token.
SW_STOPWORDS = {
    "na", "ya", "wa", "kwa", "ni", "katika", "za", "la", "kuwa", "hii", "hiyo",
    "huo", "huu", "kama", "au", "pia", "lakini", "kwenye", "nini", "ipi", "kipi",
    "gani", "kuhusu", "baada", "zaidi", "yake", "wake", "yao", "kile", "hiki",
    "cha", "vya", "mwa", "mwaka", "miaka", "je", "ali", "ili", "hata", "kutoka",
    "toka", "ndani", "juu", "chini", "wapi", "lini", "nani", "vipi", "ngapi",
    "the", "of", "and", "in", "to", "a", "an", "is", "was", "were", "for", "on",
    "at", "by", "with", "from", "as", "that", "this", "it", "be", "are", "or",
    "which", "who", "what", "when", "where", "how", "did", "do", "does",
}

PERSON_WORDS = {
    "rais", "waziri", "mfalme", "malkia", "askofu", "kiongozi", "mwenyekiti",
    "katibu", "gavana", "mkuu", "jenerali", "kanali", "daktari", "profesa",
    "mwandishi", "msanii", "mchezaji", "kocha", "rais", "mzee", "baba", "mama",
    "shehe", "sultani", "kaiser", "king", "queen", "president", "minister",
    "doctor", "general", "coach", "captain", "sir", "saint", "st", "pope",
}

PLACE_WORDS = {
    "nchi", "mji", "kijiji", "jiji", "kisiwa", "mlima", "mto", "ziwa", "bahari",
    "eneo", "mkoa", "wilaya", "kaunti", "jimbo", "mji", "makao", "bandari",
    "shule", "chuo", "kanisa", "msikiti", "gereza", "country", "city", "town",
    "island", "river", "lake", "mount", "province", "state", "county",
}

TIME_WORDS = {
    "januari", "februari", "machi", "aprili", "mei", "juni", "julai", "agosti",
    "septemba", "oktoba", "novemba", "desemba", "mwaka", "karne", "tarehe",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "century", "bc", "ad",
}

NUMBER_WORDS = {
    "moja", "mbili", "tatu", "nne", "tano", "sita", "saba", "nane", "tisa",
    "kumi", "ishirini", "thelatini", "arobaini", "hamsini", "mia", "elfu",
    "milioni", "bilioni", "asilimia", "one", "two", "three", "four", "five",
    "ten", "hundred", "thousand", "million", "billion", "percent",
}

CAUSE_WORDS = {
    "kwa", "sababu", "ili", "kwamba", "kwasababu", "because", "due", "since",
    "so", "that", "to",
}


def normalize_unicode(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    text = text.replace("\ufffd", "")
    text = re.sub(r"[\u200b-\u200f\u202a-\u202e]", "", text)
    return WS_RE.sub(" ", text).strip()


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(normalize_unicode(text).lower())


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in SW_STOPWORDS and len(t) > 1]


def word_spans(text: str) -> list[tuple[str, int, int]]:
    """Whitespace tokens with character offsets; edge punctuation is trimmed."""
    spans: list[tuple[str, int, int]] = []
    for match in WORD_RE.finditer(text):
        raw = match.group(0)
        start = match.start()
        end = match.end()
        left = 0
        while left < len(raw) and raw[left] in EDGE_PUNCT:
            left += 1
        right = len(raw)
        while right > left and raw[right - 1] in EDGE_PUNCT:
            right -= 1
        if right > left:
            spans.append((raw[left:right], start + left, start + right))
    return spans


def split_sentences(text: str) -> list[dict]:
    """Return sentences with character offsets; never drops intra-sentence dots."""
    sentences: list[dict] = []
    cursor = 0
    for match in SENT_BOUNDARY_RE.finditer(text):
        piece = text[cursor:match.start()]
        if piece.strip():
            sentences.append({"text": piece.strip(), "start": cursor, "end": match.start()})
        cursor = match.end()
    if text[cursor:].strip():
        sentences.append({"text": text[cursor:].strip(), "start": cursor, "end": len(text)})
    if not sentences:
        sentences.append({"text": text, "start": 0, "end": len(text)})
    out = []
    for sent in sentences:
        lead = len(sent["text"]) - len(sent["text"].lstrip())
        s = sent["start"] + lead
        e = s + len(sent["text"].strip())
        out.append({"text": text[s:e], "start": s, "end": e})
    return out


def question_type(question: str) -> str:
    q = " " + normalize_unicode(question).lower() + " "
    if re.search(r"\b(kwa nini|kwa sababu gani|sababu gani|why)\b", q):
        return "why"
    if re.search(r"\b(nani|akina nani|ni nani|who|whom)\b", q):
        return "who"
    if re.search(r"\b(wapi|mahali gani|eneo gani|nchi gani|mji gani|where)\b", q):
        return "where"
    if re.search(r"\b(lini|mwaka gani|mwaka upi|mwaka wapi|tarehe gani|karne|kipindi gani|wakati gani|when)\b", q):
        return "when"
    if re.search(r"\b(ngapi|kiasi gani|idadi gani|how many|how much)\b", q):
        return "count"
    if re.search(r"\b(vipi|jinsi gani|namna gani|how)\b", q):
        return "how"
    return "what"


def answer_type_vector(qtype: str, span_text: str) -> dict[str, float]:
    """Cheap cross-lingual shape cues linking Swahili wh-words to span form."""
    tokens = tokenize(span_text)
    if not tokens:
        return {"who_cap": 0.0, "who_role": 0.0, "where_cap": 0.0, "where_word": 0.0,
                "when_time": 0.0, "count_num": 0.0, "what_content": 0.0, "why_cue": 0.0}
    words = span_text.split()
    caps = sum(1 for w in words if w[:1].isupper())
    cap_ratio = caps / len(words)
    has_cap = float(caps > 0)
    has_digit = float(any(any(c.isdigit() for c in t) for t in tokens))
    has_year = float(any(re.fullmatch(r"\d{4}", t) is not None for t in tokens))
    has_time = float(any(t in TIME_WORDS for t in tokens) or has_year or any(t.isdigit() and len(t) <= 3 and len(t) >= 1 for t in tokens))
    has_num = float(has_digit or any(t in NUMBER_WORDS for t in tokens))
    has_role = float(any(t in PERSON_WORDS for t in tokens) or cap_ratio >= 0.5)
    has_place = float(any(t in PLACE_WORDS for t in tokens))
    has_cause = float(any(t in CAUSE_WORDS for t in tokens))
    t = qtype
    return {
        "who_cap": float(t == "who") * has_cap,
        "who_role": float(t == "who") * has_role,
        "where_cap": float(t == "where") * (has_cap or has_place),
        "where_word": float(t == "where") * has_place,
        "when_time": float(t == "when") * has_time,
        "count_num": float(t == "count") * has_num,
        "what_content": float(t in {"what", "how"}) * (1.0 - float(len(tokens) <= 1 and tokens[0] in SW_STOPWORDS)),
        "why_cue": float(t == "why") * has_cause,
    }


def byte_to_char_offset(text: str, byte_offset: int) -> int:
    if byte_offset < 0:
        return -1
    return len(text.encode("utf-8")[:byte_offset].decode("utf-8"))


def normalize_answer(text: str) -> str:
    text = normalize_unicode(str(text)).lower()
    text = "".join(ch for ch in text if ch.isalnum() or ch.isspace() or ch in "'’-")
    text = re.sub(r"\b(a|an|the|je)\b", " ", text)
    text = text.replace("’", "'")
    return WS_RE.sub(" ", text).strip()


def exact_match(prediction: str, golds: list[str]) -> float:
    pred = normalize_answer(prediction)
    return float(any(pred == normalize_answer(g) for g in golds))


def token_f1(prediction: str, golds: list[str]) -> float:
    pred_tokens = tokenize(prediction)
    if not pred_tokens:
        return 0.0
    best = 0.0
    for gold in golds:
        gold_tokens = tokenize(gold)
        if not gold_tokens:
            continue
        common: dict[str, int] = {}
        for tok in gold_tokens:
            common[tok] = common.get(tok, 0) + 1
        overlap = 0
        for tok in pred_tokens:
            if common.get(tok, 0) > 0:
                overlap += 1
                common[tok] -= 1
        if overlap == 0:
            f1 = 0.0
        else:
            precision = overlap / len(pred_tokens)
            recall = overlap / len(gold_tokens)
            f1 = 2 * precision * recall / (precision + recall)
        best = max(best, f1)
    return best


def fuzzy_equal(a: str, b: str, threshold: float = 0.82) -> bool:
    na, nb = normalize_answer(a), normalize_answer(b)
    if na == nb:
        return True
    return SequenceMatcher(None, na, nb).ratio() >= threshold
