"""Data preparation for the two Swahili retrieval-augmented QA tracks."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .config import BENCHMARKS, PROCESSED_FILES, PROCESSED_STATS, RAW_FILES, SEED
from .text import normalize_unicode, question_type

HF_URLS = {
    "data/raw/tydiqa/swahili-train.jsonl": "https://huggingface.co/datasets/khalidalt/tydiqa-goldp/resolve/main/train/swahili-train.jsonl",
    "data/raw/tydiqa/swahili-dev.jsonl": "https://huggingface.co/datasets/khalidalt/tydiqa-goldp/resolve/main/dev/swahili-dev.jsonl",
    "data/raw/afriqa/gold_span_passages.afriqa.swa.en.test.json": "https://raw.githubusercontent.com/masakhane-io/afriqa/main/data/gold_passages/swa/gold_span_passages.afriqa.swa.en.test.json",
}


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _download_missing(urls: dict[str, str]) -> None:
    import requests

    for rel, url in urls.items():
        target = Path(__file__).resolve().parents[2] / rel
        if target.exists() and target.stat().st_size > 1000:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"[data] downloading {url}")
        resp = requests.get(url, timeout=120, headers={"User-Agent": "PamojaRAG/1.0"})
        resp.raise_for_status()
        target.write_bytes(resp.content)


def _passage_pid(prefix: str, index: int) -> str:
    return f"{prefix}-p{index:04d}"


def _question_qid(prefix: str, index: int) -> str:
    return f"{prefix}-q{index:04d}"


def _tydi_char_span(passage: str, start_byte: int, limit_byte: int) -> tuple[int, int] | None:
    """TyDiQA gold passage offsets are UTF-8 byte offsets into the raw passage_text."""
    raw = passage.encode("utf-8")
    if start_byte < 0 or limit_byte <= start_byte or limit_byte > len(raw):
        return None
    try:
        start = len(raw[:start_byte].decode("utf-8"))
        end = len(raw[:limit_byte].decode("utf-8"))
    except UnicodeDecodeError:
        return None
    return start, end


def _tydi_answers(row: dict, passage: str) -> list[dict]:
    out = []
    for ans in row.get("answers", []):
        text = str(ans.get("text", "")).strip()
        start_byte = int(ans.get("start_byte", -1))
        limit_byte = int(ans.get("limit_byte", -1))
        span = _tydi_char_span(passage, start_byte, limit_byte)
        if span is None:
            out.append({"text": text, "start": -1, "end": -1, "aligned": False})
            continue
        start, end = span
        raw_span = passage[start:end]
        valid = raw_span.strip() == text.strip()
        out.append({"text": text, "start": start if valid else -1, "end": end if valid else -1,
                    "aligned": bool(valid)})
    # de-duplicate while preserving order
    seen = set()
    uniq = []
    for a in out:
        key = (a["text"], a["start"], a["end"])
        if key not in seen:
            seen.add(key)
            uniq.append(a)
    return uniq


def prepare_tydi(seed: int = SEED) -> dict[str, Any]:
    train = read_jsonl(RAW_FILES["tydi_train"])
    dev = read_jsonl(RAW_FILES["tydi_dev"])
    rng = np.random.default_rng(seed)

    def norm_text(text: str) -> str:
        return normalize_unicode(text)

    # Unique test passages keyed by normalized passage text (removes duplicates).
    test_texts: dict[str, tuple[str, str]] = {}
    for row in dev:
        title = normalize_unicode(row["document_title"])
        raw = row["passage_text"]
        nt = norm_text(raw)
        if nt not in test_texts:
            test_texts[nt] = (title, raw)
    test_nts = set(test_texts)
    dev_titles = {normalize_unicode(r["document_title"]) for r in dev}

    # Calibration passages come from train titles that never occur in dev and
    # whose passage text is not shared with the test split.
    train_by_title: dict[str, list[dict]] = defaultdict(list)
    for row in train:
        title = normalize_unicode(row["document_title"])
        if title not in dev_titles:
            train_by_title[title].append(row)
    titles = sorted(train_by_title)
    rng.shuffle(titles)

    cal_texts: dict[str, tuple[str, str]] = {}
    cal_titles: list[str] = []
    for title in titles:
        if len(cal_texts) >= 240:
            break
        rows = [r for r in train_by_title[title] if norm_text(r["passage_text"]) not in test_nts]
        if not rows:
            continue
        cal_titles.append(title)
        for row in rows:
            nt = norm_text(row["passage_text"])
            if nt not in cal_texts:
                cal_texts[nt] = (title, row["passage_text"])
    cal_title_set = set(cal_titles)
    cal_nts = set(cal_texts)

    # 1,000 title-disjoint, passage-disjoint in-domain distractor passages.
    distractor_pool: dict[str, tuple[str, str]] = {}
    for row in train:
        title = normalize_unicode(row["document_title"])
        if title in dev_titles or title in cal_title_set:
            continue
        nt = norm_text(row["passage_text"])
        if nt in test_nts or nt in cal_nts or nt in distractor_pool:
            continue
        distractor_pool[nt] = (title, row["passage_text"])
    distractor_keys = sorted(distractor_pool)
    order = rng.permutation(len(distractor_keys))[:1000]
    distractors = [distractor_pool[distractor_keys[i]] for i in order]

    corpus: list[dict] = []
    nt_to_pid: dict[str, str] = {}
    for split_name, items, source in (
        ("test", list(test_texts.values()), "tydiqa_dev_gold"),
        ("calibration", list(cal_texts.values()), "tydiqa_train_cal"),
        ("distractor", distractors, "tydiqa_train_distractor"),
    ):
        for title, raw in items:
            pid = _passage_pid("ty", len(corpus))
            nt_to_pid[norm_text(raw)] = pid
            corpus.append({"pid": pid, "title": title, "text": raw, "split": split_name, "source": source})

    test_rows: list[dict] = []
    for row in dev:
        raw = row["passage_text"]
        pid = nt_to_pid[norm_text(raw)]
        title = normalize_unicode(row["document_title"])
        answers = _tydi_answers(row, raw)
        q = normalize_unicode(row["question_text"])
        test_rows.append({
            "qid": _question_qid("ty-test", len(test_rows)),
            "source_id": str(row.get("id", "")),
            "question": q,
            "qtype": question_type(q),
            "answers": [a["text"] for a in answers if a["text"]],
            "answer_spans": answers,
            "gold_pids": [pid],
            "gold_title": title,
            "span_eval": True,
            "language": "sw",
            "split": "test",
        })

    cal_rows: list[dict] = []
    for title in sorted(cal_title_set):
        for row in train_by_title[title]:
            raw = row["passage_text"]
            nt = norm_text(raw)
            pid = nt_to_pid.get(nt)
            if pid is None or nt not in cal_nts:
                continue
            answers = _tydi_answers(row, raw)
            q = normalize_unicode(row["question_text"])
            cal_rows.append({
                "qid": _question_qid("ty-cal", len(cal_rows)),
                "source_id": str(row.get("id", "")),
                "question": q,
                "qtype": question_type(q),
                "answers": [a["text"] for a in answers if a["text"]],
                "answer_spans": answers,
                "gold_pids": [pid],
                "gold_title": title,
                "span_eval": True,
                "language": "sw",
                "split": "calibration",
            })

    test_pids = {p["pid"] for p in corpus if p["split"] == "test"}
    cal_pids = {p["pid"] for p in corpus if p["split"] == "calibration"}
    stats = {
        "benchmark": "tydi_sw",
        "corpus_total": len(corpus),
        "corpus_by_split": dict(Counter(p["split"] for p in corpus)),
        "corpus_unique_titles": len({p["title"] for p in corpus}),
        "calibration_questions": len(cal_rows),
        "test_questions": len(test_rows),
        "calibration_test_title_overlap": len(
            {p["title"] for p in corpus if p["split"] == "calibration"}
            & {p["title"] for p in corpus if p["split"] == "test"}
        ),
        "calibration_test_passage_overlap": len(test_pids & cal_pids),
        "test_qtypes": dict(Counter(r["qtype"] for r in test_rows)),
    }
    return {"corpus": corpus, "calibration": cal_rows, "test": test_rows, "stats": stats}


def _afriqa_answers(row: dict) -> tuple[list[dict], list[str]]:
    pivot = row.get("answer_pivot", {}) or {}
    texts = pivot.get("text", [])
    starts = pivot.get("answer_start", [])
    if not isinstance(texts, list):
        texts = [texts]
    if not isinstance(starts, list):
        starts = [starts]
    context = row["context"]
    out = []
    for i, raw_text in enumerate(texts):
        text = normalize_unicode(raw_text)
        start = int(starts[i]) if i < len(starts) and starts[i] is not None else -1
        end = start + len(text) if start >= 0 else -1
        aligned = start >= 0 and context[start:start + len(text)].strip().lower() == text.strip().lower()
        out.append({
            "text": text,
            "start": start if aligned else -1,
            "end": end if aligned else -1,
            "aligned": bool(aligned),
        })
    lang_answers = row.get("answer_lang", "")
    if not isinstance(lang_answers, list):
        lang_answers = [lang_answers]
    lang_answers = [normalize_unicode(a) for a in lang_answers if str(a).strip()]
    seen, uniq = set(), []
    for a in out:
        if a["text"] not in seen:
            seen.add(a["text"])
            uniq.append(a)
    return uniq, lang_answers


def prepare_afriqa(seed: int = SEED) -> dict[str, Any]:
    raw_path = RAW_FILES["afriqa_gold"]
    rows = [json.loads(line) for line in raw_path.open("r", encoding="utf-8") if line.strip()]
    for row in rows:
        row["question_lang"] = normalize_unicode(row["question_lang"])
        row["context"] = str(row["context"]).strip()
        row["title"] = normalize_unicode(row["title"])

    rng = np.random.default_rng(seed)
    by_title: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        by_title[row["title"]].append(i)
    cal_titles: list[str] = []
    cal_indices: list[int] = []
    for title in rng.permutation(sorted(by_title)):
        cal_titles.append(title)
        cal_indices.extend(by_title[title])
        if len(cal_indices) >= 80:
            break
    cal_title_set = set(cal_titles)
    cal_index_set = set(cal_indices)
    test_indices = [i for i in range(len(rows)) if i not in cal_index_set]

    corpus: list[dict] = []
    context_to_pid: dict[str, str] = {}
    for row in rows:
        ctx = row["context"]
        if ctx in context_to_pid:
            continue
        pid = _passage_pid("af", len(corpus))
        context_to_pid[ctx] = pid
        corpus.append({
            "pid": pid,
            "title": row["title"],
            "text": ctx,
            "split": "gold",
            "source": "afriqa_gold_en_wikipedia",
        })

    distractors = json.loads(RAW_FILES["wiki_distractors"].read_text(encoding="utf-8"))
    for item in distractors:
        pid = _passage_pid("af", len(corpus))
        corpus.append({
            "pid": pid,
            "title": normalize_unicode(item.get("title", "")),
            "text": normalize_unicode(item["text"]),
            "split": "distractor",
            "source": "en_wikipedia_random_intro",
            "pageid": item.get("pageid"),
        })

    def make_row(index: int, split: str, prefix: str) -> dict:
        row = rows[index]
        answers, lang_answers = _afriqa_answers(row)
        span_eval = any(a["aligned"] for a in answers)
        q = row["question_lang"]
        return {
            "qid": _question_qid(prefix, 0),  # replaced by caller
            "source_id": str(row.get("id", index)),
            "question": q,
            "question_pivot": normalize_unicode(row.get("question_translated", "")),
            "qtype": question_type(q),
            "answers": [a["text"] for a in answers if a["text"]],
            "answers_lang": lang_answers,
            "answer_spans": answers,
            "gold_pids": [context_to_pid[row["context"]]],
            "span_eval": bool(span_eval),
            "title": row["title"],
            "gold_title": row["title"],
            "language": "sw",
            "split": split,
        }

    cal_rows = []
    for i in cal_indices:
        item = make_row(i, "calibration", "af-cal")
        item["qid"] = _question_qid("af-cal", len(cal_rows))
        cal_rows.append(item)
    test_rows = []
    for i in test_indices:
        item = make_row(i, "test", "af-test")
        item["qid"] = _question_qid("af-test", len(test_rows))
        test_rows.append(item)

    stats = {
        "benchmark": "afriqa_sw",
        "corpus_total": len(corpus),
        "corpus_by_split": dict(Counter(p["split"] for p in corpus)),
        "calibration_questions": len(cal_rows),
        "test_questions": len(test_rows),
        "test_span_eval_questions": sum(1 for r in test_rows if r["span_eval"]),
        "calibration_span_eval_questions": sum(1 for r in cal_rows if r["span_eval"]),
        "calibration_test_title_overlap": len(
            {r["title"] for r in cal_rows} & {r["title"] for r in test_rows}
        ),
        "calibration_test_passage_overlap": len(
            {p for r in cal_rows for p in r["gold_pids"]} & {p for r in test_rows for p in r["gold_pids"]}
        ),
        "test_qtypes": dict(Counter(r["qtype"] for r in test_rows)),
    }
    return {"corpus": corpus, "calibration": cal_rows, "test": test_rows, "stats": stats}


def prepare_all(seed: int = SEED, force: bool = False) -> dict[str, Any]:
    _download_missing(HF_URLS)
    if not RAW_FILES["wiki_distractors"].exists():
        raise FileNotFoundError(
            "Missing data/raw/wiki/en_random_distractors_1000.json. "
            "Run scripts/fetch_wiki_distractors.py to regenerate it."
        )
    all_stats: dict[str, Any] = {}
    builders = {"tydi_sw": prepare_tydi, "afriqa_sw": prepare_afriqa}
    for name in BENCHMARKS:
        out = builders[name](seed=seed)
        files = PROCESSED_FILES[name]
        write_jsonl(files["corpus"], out["corpus"])
        write_jsonl(files["calibration"], out["calibration"])
        write_jsonl(files["test"], out["test"])
        all_stats[name] = out["stats"]
    PROCESSED_STATS.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED_STATS.write_text(json.dumps(all_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return all_stats


def load_benchmark(name: str) -> dict[str, Any]:
    files = PROCESSED_FILES[name]
    if not files["corpus"].exists():
        prepare_all()
    return {
        "corpus": read_jsonl(files["corpus"]),
        "calibration": read_jsonl(files["calibration"]),
        "test": read_jsonl(files["test"]),
    }


def load_stats() -> dict[str, Any]:
    if not PROCESSED_STATS.exists():
        prepare_all()
    return json.loads(PROCESSED_STATS.read_text(encoding="utf-8"))


if __name__ == "__main__":
    stats = prepare_all(force=True)
    print(json.dumps(stats, ensure_ascii=False, indent=2))
