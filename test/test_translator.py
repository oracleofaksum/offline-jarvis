# -*- coding: utf-8 -*-
"""Translator tests for the three translated languages (Amharic, Afaan Oromo,
Tigrinya) in both directions, plus English. 

Models (local only, nothing is downloaded):
  models/ethio-five-to-en    Helsinki-NLP/opus-mt-tc-bible-big-afa-en
                             Amharic, Afaan Oromo, Tigrinya -> English
  models/ethio-five-from-en  Helsinki-NLP/opus-mt-tc-bible-big-deu_eng_fra_por_spa-afa
                             English -> those languages, selected by a target prefix:
                             >>amh<<  >>orm<<  >>tir<<

For each of the three languages there are three test cases:
  - English -> language is non-empty
  - English -> language is written in the expected script (Ethiopic for
    Amharic and Tigrinya, Latin for Afaan Oromo).
  - that output translated back to English (round trip) is non-empty; the
    keyword overlap with the original English is printed as information only.
Plus: the known Amharic sentence -> English is non-empty.
No native sentences are invented for the other languages.

Run from the project folder with the venv active:
    pytest test/test_translator.py -v -s
"""
import re
import time
from pathlib import Path

import pytest

from conftest import MODELS

AFA_EN = MODELS / "ethio-five-to-en"
EN_AFA = MODELS / "ethio-five-from-en"

LANGUAGES = [
    ("amh", "Amharic", "Ethiopic"),
    ("orm", "Afaan Oromo", "Latin"),
    ("tir", "Tigrinya", "Ethiopic"),
]

ENGLISH_SOURCE = "Good morning. The meeting starts at nine o'clock."
AMHARIC_KNOWN = "ሰላም፣ እንደምን አደሩ? ዛሬ ስብሰባ አለ።"

SCRIPT_THRESHOLD = 0.60  # share of letters that must be in the expected script

WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
TOKENIZER_FILES = ("source.spm", "target.spm")

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "is", "are",
    "was", "be", "it", "that", "this", "for", "with", "will", "o", "clock",
}


def check_model_dir(path: Path, label: str) -> bool:
    if not path.is_dir():
        print(f"MISSING: {label} model folder not found: {path}")
        print("         Wait for the translator download to finish, then run this test again.")
        return False
    missing = []
    if not (path / "config.json").exists():
        missing.append("config.json")
    if not any((path / w).exists() and (path / w).stat().st_size > 0 for w in WEIGHT_FILES):
        missing.append("model.safetensors")
    for t in TOKENIZER_FILES:
        if not (path / t).exists():
            missing.append(t)
    if missing:
        print(f"INCOMPLETE: {label} model folder {path} is missing: {', '.join(missing)}")
        print("            The download may still be running. Wait for it to finish.")
        return False
    return True


def load(path: Path):
    from transformers import MarianMTModel, MarianTokenizer

    tokenizer = MarianTokenizer.from_pretrained(str(path), local_files_only=True)
    try:
        model = MarianMTModel.from_pretrained(str(path), local_files_only=True, use_kernels=False)
    except TypeError:
        # Older Transformers without the use_kernels argument.
        model = MarianMTModel.from_pretrained(str(path), local_files_only=True)
    model.eval()
    return tokenizer, model


def translate(tokenizer, model, text: str) -> str:
    import torch

    inputs = tokenizer([text], return_tensors="pt", padding=True, truncation=True, max_length=512)
    with torch.no_grad():
        output = model.generate(**inputs, max_length=512, num_beams=4)
    return tokenizer.batch_decode(output, skip_special_tokens=True)[0].strip()


def script_shares(text: str):
    """Return (ethiopic_share, latin_share, letter_count) over letters only."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0, 0.0, 0
    eth = sum(1 for c in letters if 0x1200 <= ord(c) <= 0x139F or 0x2D80 <= ord(c) <= 0x2DDF
              or 0xAB00 <= ord(c) <= 0xAB2F)
    lat = sum(1 for c in letters if ord(c) < 0x0250 and c.isascii() or
              (0x00C0 <= ord(c) <= 0x024F))
    n = len(letters)
    return eth / n, lat / n, n


def script_ok(text: str, expected: str):
    eth, lat, n = script_shares(text)
    share = eth if expected == "Ethiopic" else lat
    return (n > 0 and share >= SCRIPT_THRESHOLD), share


def words(text: str):
    return [w for w in re.findall(r"[a-z0-9']+", text.lower().replace("’", "'")) if w]


def keyword_overlap(source: str, candidate: str):
    src = {w for w in words(source) if w not in STOPWORDS}
    cand = set(words(candidate))
    if not src:
        return 0.0, []
    hit = sorted(src & cand)
    return len(hit) / len(src), hit


def short(text: str, n: int = 48) -> str:
    text = text.replace("\n", " ")
    return text if len(text) <= n else text[: n - 1] + "…"


def model_dir_problem(path, label: str):
    if not path.is_dir():
        return (f"MISSING: {label} model folder not found: {path}. "
                "Wait for the translator download to finish, then run this test again.")
    missing = []
    if not (path / "config.json").exists():
        missing.append("config.json")
    if not any((path / w).exists() and (path / w).stat().st_size > 0 for w in WEIGHT_FILES):
        missing.append("model.safetensors")
    for t in TOKENIZER_FILES:
        if not (path / t).exists():
            missing.append(t)
    if missing:
        return (f"INCOMPLETE: {label} model folder {path} is missing: {', '.join(missing)}. "
                "The download may still be running. Wait for it to finish.")
    return None


@pytest.fixture(scope="session")
def translators():
    """Load both Marian models once per pytest session.

    Returns {"to_en": (tok, model), "from_en": (tok, model)} or {"error": msg}.
    Tests fail (not skip) with the message if the models cannot be loaded.
    """
    problems = [p for p in (
        model_dir_problem(AFA_EN, "ethio-five-to-en (five languages -> English)"),
        model_dir_problem(EN_AFA, "ethio-five-from-en (English -> five languages)"),
    ) if p]
    if problems:
        return {"error": " ".join(problems)}
    try:
        t0 = time.perf_counter()
        from_en = load(EN_AFA)
        t1 = time.perf_counter()
        to_en = load(AFA_EN)
        t2 = time.perf_counter()
    except Exception as exc:  # noqa: BLE001
        return {"error": f"could not load translator models: {type(exc).__name__}: {exc}"}
    print(f"\nLoaded ethio-five-from-en in {t1 - t0:.2f}s, ethio-five-to-en in {t2 - t1:.2f}s")
    return {"to_en": to_en, "from_en": from_en}


def require(translators):
    if "error" in translators:
        pytest.fail(translators["error"])
    return translators


def run(pair, text: str):
    tok, model = pair
    t0 = time.perf_counter()
    out = translate(tok, model, text)
    return out, time.perf_counter() - t0


@pytest.fixture(scope="module")
def round_trips(translators):
    """Translate the English sentence into each language and back, once.

    Returns {code: {...}} or records an error string per language.
    """
    tr = require(translators)
    results = {}
    print(f"\nEnglish source: {ENGLISH_SOURCE}")
    for code, name, expected in LANGUAGES:
        r = {"name": name, "expected": expected}
        try:
            prompt = f">>{code}<< {ENGLISH_SOURCE}"
            r["native"], r["dt_fwd"] = run(tr["from_en"], prompt)
            r["back"], r["dt_back"] = ("", 0.0)
            if r["native"]:
                r["back"], r["dt_back"] = run(tr["to_en"], r["native"])
            print(f"\n[English -> {name} ({code})] ({r['dt_fwd']:.2f}s)")
            print(f"    in : {prompt}")
            print(f"    out: {r['native']}")
            print(f"[{name} ({code}) -> English] ({r['dt_back']:.2f}s)")
            print(f"    out: {r['back']}")
            if r["back"]:
                overlap, hits = keyword_overlap(ENGLISH_SOURCE, r["back"])
                r["overlap"] = overlap
                print(f"    round-trip keyword overlap (info only): {overlap * 100:.0f}%"
                      + (f"  matched: {', '.join(hits)}" if hits else ""))
            else:
                r["overlap"] = 0.0
        except Exception as exc:  # noqa: BLE001
            r["error"] = f"{type(exc).__name__}: {exc}"
            print(f"    ERROR for {name} ({code}): {r['error']}")
        results[code] = r
    return results


LANG_IDS = [f"{code}-{name.replace(' ', '')}" for code, name, _ in LANGUAGES]
LANG_CODES = [code for code, _, _ in LANGUAGES]


def lang_result(round_trips, code):
    r = round_trips[code]
    if "error" in r:
        pytest.fail(f"{r['name']} ({code}): {r['error']}")
    return r


@pytest.mark.slow
@pytest.mark.parametrize("code", LANG_CODES, ids=LANG_IDS)
def test_english_to_language_non_empty(round_trips, code):
    r = lang_result(round_trips, code)
    assert r["native"], f"English -> {r['name']} produced empty output"


@pytest.mark.slow
@pytest.mark.parametrize("code", LANG_CODES, ids=LANG_IDS)
def test_english_to_language_script(round_trips, code):
    r = lang_result(round_trips, code)
    assert r["native"], f"English -> {r['name']} produced empty output"
    good, share = script_ok(r["native"], r["expected"])
    print(f"\n{r['name']} ({code}): expected script {r['expected']}, "
          f"{share * 100:.0f}% of letters -> {'OK' if good else 'WRONG SCRIPT'}")
    assert good, (f"English -> {r['name']} output is not mostly {r['expected']} "
                  f"({share * 100:.0f}%): {r['native']!r}")


@pytest.mark.slow
@pytest.mark.parametrize("code", LANG_CODES, ids=LANG_IDS)
def test_language_to_english_round_trip_non_empty(round_trips, code):
    r = lang_result(round_trips, code)
    assert r["native"], f"English -> {r['name']} produced empty output, nothing to translate back"
    assert r["back"], f"{r['name']} -> English produced empty output"


@pytest.mark.slow
def test_known_amharic_sentence_to_english(translators):
    tr = require(translators)
    out, dt = run(tr["to_en"], AMHARIC_KNOWN)
    print(f"\n[Amharic (amh) -> English] ({dt:.2f}s)")
    print(f"    in : {AMHARIC_KNOWN}")
    print(f"    out: {out}")
    assert out, "known Amharic sentence -> English produced empty output"


@pytest.mark.slow
def test_translator_summary_table(round_trips, translators):
    """Print the per-language table. Fails only if a language errored."""
    tr = require(translators)
    known, known_dt = run(tr["to_en"], AMHARIC_KNOWN)
    print("\n=== Summary: Amharic, Afaan Oromo, Tigrinya, both directions ===")
    hdr = (f"{'Language':<13} {'English -> language':<50} {'script':<14} {'time':>6}  "
           f"{'-> English (round trip)':<50} {'overlap':>7} {'time':>6}  status")
    print(hdr)
    print("-" * len(hdr))
    errors = []
    for code, name, expected in LANGUAGES:
        r = round_trips[code]
        if "error" in r:
            errors.append(f"{name}: {r['error']}")
            print(f"{name + ' (' + code + ')':<13} ERROR: {r['error']}")
            continue
        good, share = script_ok(r["native"], expected)
        fwd_ok = bool(r["native"]) and good
        if fwd_ok and r["back"]:
            status = "OK"
        else:
            status = "FAIL"
        print(f"{name + ' (' + code + ')':<13} {short(r['native']):<50} "
              f"{expected[:3] + ' ' + format(share * 100, '.0f') + '%':<14} {r['dt_fwd']:>5.2f}s  "
              f"{short(r['back']):<50} {r['overlap'] * 100:>6.0f}% {r['dt_back']:>5.2f}s  {status}")
    print(f"{'Amharic known':<13} {short(AMHARIC_KNOWN):<50} {'(source)':<14} {'':>6}  "
          f"{short(known):<50} {'':>7} {known_dt:>5.2f}s  {'OK' if known else 'FAIL'}")
    print("\n'overlap' = share of the original English content words found in the round-trip "
          "English. Information only; low values do not fail the test.")
    assert not errors, "; ".join(errors)
