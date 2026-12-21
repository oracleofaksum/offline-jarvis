# -*- coding: utf-8 -*-
"""End-to-end Amharic pipeline test (the first end-to-end benchmark).

  1. Document in : a scanned image page (FreeSerif) with Amharic facts is read
                   with Tesseract (amh+eng); U+1361 U+1361 is normalized to U+1362.
  2. Store       : the OCR text is split into one chunk per line, each chunk is
                   translated to English (ethio-five-to-en) and stored in a fresh
                   LanceDB table data/lancedb "pipeline" (overwrite) with the
                   original Amharic, the English text and a simple deterministic
                   bag-of-words vector (feature hashing, stdlib only).
  3. Ask         : the Amharic question is translated to English, vectorized the
                   same way, and the top 2 chunks are retrieved.
  4. Answer      : Llama 3.2 3B (Ollama, 127.0.0.1:11434) answers in English from
                   the retrieved chunk(s) only, temperature 0.
  5. Reply       : Llama's answer is translated to Amharic (ethio-five-from-en,
                   >>amh<<).

Each step is timed and RAM (MemAvailable from /proc/meminfo) is printed.
The translator models come from the session fixture in test_translator.py, so
they are loaded only once per pytest run.

Run from the project folder with the venv active:
    pytest test/test_pipeline.py -v -s
"""
import hashlib
import json
import math
import re
import time
import urllib.error
import urllib.request
import warnings

import pytest

from conftest import DATA, SAMPLES
from test_ocr_image import normalize
from test_translator import script_shares, translate, translators  # noqa: F401

PAGE = SAMPLES / "pipeline_page.png"
DB_DIR = DATA / "lancedb"
TABLE = "pipeline"
OCR_LANGS = "amh+eng"
DIM = 512

# Amharic facts on the page, with their English meaning (comments only).
DOC_LINES = [
    "ትምህርት ቤቱ በ8:00 ይከፈታል።",   # The school opens at 8:00.
    "ዳይሬክተሩ አበበ ነው።",           # The director is Abebe.
    "ፈተናዎች ሰኞ ይጀምራሉ።",          # Exams start on Monday.
]
# Key words that must survive OCR, per line.
OCR_KEYWORDS = [
    ("opening time", ["ትምህርት", "8:00", "ይከፈታል"]),
    ("director", ["ዳይሬክተሩ", "አበበ"]),
    ("exams", ["ፈተናዎች", "ሰኞ", "ይጀምራሉ"]),
]
QUESTION_AM = "ትምህርት ቤቱ መቼ ይከፈታል?"  # When does the school open?

OLLAMA = "http://127.0.0.1:11434/api/generate"
LLAMA = "llama3.2:3b"

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "of", "to", "in", "on",
    "at", "and", "or", "it", "this", "that", "does", "do", "did", "what", "when",
    "which", "who", "will", "for", "by", "with", "as", "from",
}


def ram_available_mb():
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return float("nan")


def tokens(text: str):
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if w in STOPWORDS:
            continue
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]  # crude plural stripping: exams -> exam
        out.append(w)
    return out


def vectorize(text: str):
    """Deterministic bag-of-words vector via feature hashing, L2-normalized."""
    vec = [0.0] * DIM
    for w in tokens(text):
        h = int(hashlib.md5(w.encode("utf-8")).hexdigest(), 16)
        vec[h % DIM] += 1.0 if (h >> 16) % 2 == 0 else -1.0
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else vec


def llama_answer(context: str, question: str):
    prompt = (
        "Answer the question using only the context below. "
        "Reply with one short sentence. If the context does not contain the answer, say 'I don't know.'\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    body = json.dumps({
        "model": LLAMA,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "num_predict": 60},
    }).encode()
    req = urllib.request.Request(OLLAMA, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    return prompt, res


@pytest.fixture(scope="module")
def pipeline(translators, amharic_font, samples_dir):
    """Run all five steps once; individual tests assert on the recorded results."""
    p = {"steps": [], "errors": {}}
    ram0 = ram_available_mb()
    p["ram_start"] = ram0
    print(f"\nRAM available at start: {ram0:.0f} MB")

    def step(name):
        class _S:
            def __enter__(self):
                self.t0 = time.perf_counter()
                self.ram_before = ram_available_mb()
                return self

            def __exit__(self, *a):
                dt = time.perf_counter() - self.t0
                ram_after = ram_available_mb()
                p["steps"].append((name, dt, self.ram_before, ram_after))
                print(f"    [{name}] time {dt:.2f}s | RAM available {self.ram_before:.0f} -> "
                      f"{ram_after:.0f} MB")
                return False
        return _S()

    if "error" in translators:
        p["errors"]["models"] = translators["error"]
        return p
    to_en = translators["to_en"]
    from_en = translators["from_en"]

    # 1. Document in
    print("\n=== 1. Document in: scanned Amharic page -> OCR ===")
    with step("1 OCR"):
        try:
            import pytesseract
            from PIL import Image, ImageDraw, ImageFont
        except ImportError as exc:
            p["errors"]["ocr"] = f"missing Python package: {exc}"
            return p
        font = ImageFont.truetype(str(amharic_font), 48)
        width, line_h, margin = 1400, 100, 60
        img = Image.new("RGB", (width, margin * 2 + line_h * len(DOC_LINES)), "white")
        draw = ImageDraw.Draw(img)
        for i, line in enumerate(DOC_LINES):
            draw.text((margin, margin + i * line_h), line, font=font, fill="black")
        img.save(PAGE)
        try:
            raw = pytesseract.image_to_string(Image.open(PAGE), lang=OCR_LANGS)
        except Exception as exc:  # noqa: BLE001
            p["errors"]["ocr"] = f"tesseract error: {type(exc).__name__}: {exc}"
            return p
    ocr = normalize(raw)
    p["ocr"] = ocr
    print(f"Page image: {PAGE} (font: {amharic_font})")
    print("--- OCR text ---")
    print(ocr)
    print("--- End ---")

    # 2. Store
    print("\n=== 2. Store: chunks -> English -> LanceDB ===")
    chunks = [normalize(l) for l in raw.splitlines() if normalize(l)]
    rows = []
    with step("2 translate + store"):
        try:
            import lancedb
            for i, am in enumerate(chunks):
                en = translate(*to_en, am)
                rows.append({"chunk_id": f"p{i + 1}", "text_am": am, "text_en": en,
                             "vector": vectorize(en)})
            DB_DIR.mkdir(parents=True, exist_ok=True)
            table = lancedb.connect(str(DB_DIR)).create_table(TABLE, data=rows, mode="overwrite")
        except Exception as exc:  # noqa: BLE001
            p["errors"]["store"] = f"{type(exc).__name__}: {exc}"
            return p
    p["rows"] = rows
    for r in rows:
        print(f"  {r['chunk_id']}: {r['text_am']}")
        print(f"       EN: {r['text_en']}   (keywords: {', '.join(tokens(r['text_en']))})")
    print(f"Stored {table.count_rows()} chunks in {DB_DIR} table '{TABLE}'")

    # 3. Ask
    print("\n=== 3. Ask in Amharic -> English -> retrieve ===")
    with step("3 question + retrieval"):
        try:
            q_en = translate(*to_en, QUESTION_AM)
            hits = table.search(vectorize(q_en)).limit(2).to_list()
        except Exception as exc:  # noqa: BLE001
            p["errors"]["retrieve"] = f"{type(exc).__name__}: {exc}"
            return p
    p["q_en"], p["hits"] = q_en, hits
    print(f"Question (am): {QUESTION_AM}")
    print(f"Question (en): {q_en}   (keywords: {', '.join(tokens(q_en))})")
    for h in hits:
        print(f"  hit {h['chunk_id']}  distance={h.get('_distance', float('nan')):.4f}  {h['text_en']}")

    # 4. Answer with Llama
    print("\n=== 4. Answer: Llama 3.2 3B from retrieved context ===")
    context = "\n".join(h["text_en"] for h in hits[:1])
    with step("4 Llama answer"):
        try:
            prompt, res = llama_answer(context, q_en)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            p["errors"]["llama"] = (f"cannot get an answer from Ollama at {OLLAMA}: {exc}. "
                                    "Check: systemctl status ollama; ollama list")
            return p
    ans_en = (res.get("response") or "").strip()
    p["answer_en"] = ans_en
    print(f"Context given to Llama:\n{context}")
    print(f"Llama answer (en): {ans_en}")
    ec, ed = res.get("eval_count", 0), (res.get("eval_duration") or 0) / 1e9
    print(f"    load {(res.get('load_duration') or 0) / 1e9:.2f}s, generated {ec} tokens"
          + (f" ({ec / ed:.1f} tok/s)" if ed else ""))

    # 5. Reply in Amharic
    print("\n=== 5. Reply: English answer -> Amharic ===")
    with step("5 translate reply"):
        try:
            reply = translate(*from_en, ">>amh<< " + ans_en)
        except Exception as exc:  # noqa: BLE001
            p["errors"]["reply"] = f"{type(exc).__name__}: {exc}"
            return p
    p["reply_am"] = reply
    print(f"Reply (am): {reply}")
    return p


def need(p, *keys):
    for k in ("models", *keys):
        if k in p["errors"]:
            pytest.fail(p["errors"][k])


def compact(s: str) -> str:
    return re.sub(r"\s+", "", s)


@pytest.mark.slow
@pytest.mark.parametrize("label,keywords", OCR_KEYWORDS, ids=[k[0] for k in OCR_KEYWORDS])
def test_pipeline_ocr_contains_keywords(pipeline, label, keywords):
    need(pipeline, "ocr")
    text = compact(pipeline["ocr"])
    missing = [k for k in keywords if compact(k) not in text]
    print(f"\nOCR keywords for {label}: {keywords} -> missing: {missing or 'none'}")
    assert not missing, f"OCR text is missing {missing} for {label}: {pipeline['ocr']!r}"


@pytest.mark.slow
def test_pipeline_chunks_stored(pipeline):
    need(pipeline, "store")
    rows = pipeline["rows"]
    assert len(rows) == len(DOC_LINES), f"expected {len(DOC_LINES)} chunks, got {len(rows)}"
    assert all(r["text_en"].strip() for r in rows), "a chunk has an empty English translation"


@pytest.mark.slow
def test_pipeline_question_translated(pipeline):
    need(pipeline, "retrieve")
    assert pipeline["q_en"].strip(), "Amharic question translated to empty English"


@pytest.mark.slow
def test_pipeline_retrieval_top_hit_is_opening_time(pipeline):
    need(pipeline, "retrieve")
    hits = pipeline["hits"]
    assert hits, "retrieval returned nothing"
    top = hits[0]
    print(f"\nTop hit: {top['chunk_id']} {top['text_am']} | {top['text_en']}")
    assert "8" in top["text_en"] and ("school" in top["text_en"].lower()
                                      or "ትምህርት" in top["text_am"]), (
        f"top hit is not the opening-time chunk: {top['text_am']} | {top['text_en']}")


@pytest.mark.slow
def test_pipeline_llama_answer_contains_8(pipeline):
    need(pipeline, "retrieve", "llama")
    ans = pipeline["answer_en"]
    assert ans, "Llama returned an empty answer"
    assert "8" in ans, f"Llama answer does not contain '8': {ans!r}"


@pytest.mark.slow
def test_pipeline_amharic_reply(pipeline):
    need(pipeline, "retrieve", "llama", "reply")
    reply = pipeline["reply_am"]
    assert reply.strip(), "Amharic reply is empty"
    eth, lat, n = script_shares(reply)
    print(f"\nReply script: Ethiopic {eth * 100:.0f}%, Latin {lat * 100:.0f}%")
    assert n > 0 and eth >= 0.60, f"Amharic reply is not mostly Ethiopic script: {reply!r}"


@pytest.mark.slow
def test_pipeline_benchmark_summary(pipeline):
    need(pipeline)
    print("\n=== End-to-end benchmark (Amharic pipeline) ===")
    print(f"{'step':<24} {'time':>8}  {'RAM before':>11}  {'RAM after':>10}")
    total = 0.0
    for name, dt, rb, ra in pipeline["steps"]:
        total += dt
        print(f"{name:<24} {dt:>7.2f}s  {rb:>8.0f} MB  {ra:>7.0f} MB")
    print(f"{'total (steps)':<24} {total:>7.2f}s")
    print(f"RAM available at start: {pipeline['ram_start']:.0f} MB, "
          f"at end: {ram_available_mb():.0f} MB")
    print("(Translator load time is not included; models load once per session.)")
    if pipeline["errors"]:
        warnings.warn(f"pipeline step errors: {pipeline['errors']}", stacklevel=1)
    assert not pipeline["errors"], f"pipeline step errors: {pipeline['errors']}"
