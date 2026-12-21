# -*- coding: utf-8 -*-
"""Llama 3.2 3B tests through the local Ollama service (127.0.0.1:11434 only).

Uses only the Python standard library and talks to localhost, so it works
fully offline. Checks:
  1. Ollama is reachable and llama3.2:3b is listed (/api/tags)
  2. Model details (/api/show): parameter count about 3.2B; quantization,
     family, context length and size on disk are printed
  3. A short English generation (/api/generate) is non-empty; load time and
     tokens/sec are printed
  4. A short factual check: 12 * 7 must give 84
  5. RAM available before and after (/proc/meminfo) is printed

If Ollama is not running or the model is missing, the tests FAIL with a clear
message (nothing is skipped).

Run from the project folder with the venv active:
    pytest test/test_llama.py -v -s
"""
import json
import re
import time
import urllib.error
import urllib.request

import pytest

BASE = "http://127.0.0.1:11434"
MODEL = "llama3.2:3b"
TIMEOUT = 600  # seconds; first load on CPU can be slow

GEN_PROMPT = "In two short sentences, explain what a language model is."
MATH_PROMPT = "What is 12 * 7? Reply with only the number."


def request(path: str, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"},
                                 method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def meminfo_mb(key: str):
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


def parse_params(text: str):
    """'3.2B' -> 3.2e9, '3212749888' -> 3212749888."""
    if not text:
        return None
    m = re.match(r"^\s*([0-9.]+)\s*([KMB]?)\s*$", str(text), re.I)
    if not m:
        return None
    mult = {"": 1, "K": 1e3, "M": 1e6, "B": 1e9}[m.group(2).upper()]
    return float(m.group(1)) * mult


def ns(v):
    return (v or 0) / 1e9


def print_gen_stats(res, wall):
    eval_count = res.get("eval_count", 0)
    eval_s = ns(res.get("eval_duration"))
    prompt_count = res.get("prompt_eval_count", 0)
    prompt_s = ns(res.get("prompt_eval_duration"))
    print(f"    wall time:        {wall:.2f}s")
    print(f"    load time:        {ns(res.get('load_duration')):.2f}s")
    print(f"    prompt tokens:    {prompt_count} in {prompt_s:.2f}s"
          + (f" ({prompt_count / prompt_s:.1f} tok/s)" if prompt_s > 0 else ""))
    print(f"    generated tokens: {eval_count} in {eval_s:.2f}s"
          + (f" ({eval_count / eval_s:.1f} tok/s)" if eval_s > 0 else ""))


def generate(prompt: str, num_predict: int):
    t0 = time.perf_counter()
    res = request("/api/generate", {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "num_predict": num_predict},
    })
    return res, time.perf_counter() - t0


@pytest.fixture(scope="session")
def ollama():
    """Check Ollama once per session. Returns info dict or {"error": msg}."""
    info = {"ram_total": meminfo_mb("MemTotal"), "ram_before": meminfo_mb("MemAvailable")}
    try:
        info["version"] = request("/api/version").get("version", "?")
        info["tags"] = request("/api/tags").get("models", [])
    except (urllib.error.URLError, OSError, ValueError) as exc:
        info["error"] = (f"cannot reach Ollama at {BASE}: {exc}. "
                         "Check it is running: systemctl status ollama")
        return info
    entry = next((m for m in info["tags"]
                  if m.get("name") == MODEL or m.get("model") == MODEL), None)
    if entry is None:
        info["error"] = f"MISSING: {MODEL} is not installed. Run: ollama pull {MODEL}"
        return info
    info["entry"] = entry
    try:
        info["show"] = request("/api/show", {"model": MODEL})
    except (urllib.error.URLError, OSError, ValueError) as exc:
        info["show_error"] = f"/api/show failed: {exc}"
    return info


def require_ollama(ollama):
    if "error" in ollama:
        pytest.fail(ollama["error"])
    return ollama


@pytest.mark.slow
def test_llama_model_listed(ollama):
    o = require_ollama(ollama)
    print(f"\nOllama {o['version']} at {BASE}")
    for m in o["tags"]:
        print(f"  {m.get('name')}  size={m.get('size', 0) / 1e9:.2f} GB")
    names = [m.get("name") or m.get("model") for m in o["tags"]]
    assert MODEL in names, f"{MODEL} not in Ollama model list: {names}"


@pytest.mark.slow
def test_llama_parameter_count_about_3b(ollama):
    o = require_ollama(ollama)
    if "show_error" in o:
        pytest.fail(o["show_error"])
    details = o["entry"].get("details", {})
    show = o["show"]
    d = show.get("details", {})
    param_text = d.get("parameter_size", details.get("parameter_size", ""))
    quant = d.get("quantization_level", details.get("quantization_level", ""))
    family = d.get("family", details.get("family", ""))
    info = show.get("model_info", {}) or {}
    exact = info.get("general.parameter_count")
    context = next((v for k, v in info.items() if k.endswith(".context_length")), None)
    if show.get("capabilities"):
        print(f"\ncapabilities:      {', '.join(show['capabilities'])}")
    print(f"model:             {MODEL}")
    print(f"parameter size:    {param_text}"
          + (f" (exact count {exact:,})" if isinstance(exact, int) else ""))
    print(f"quantization:      {quant}")
    print(f"family:            {family}")
    print(f"context length:    {context if context is not None else 'unknown'} tokens")
    print(f"size on disk:      {o['entry'].get('size', 0) / 1e9:.2f} GB")
    print(f"format:            {details.get('format', '')}")
    params = exact or parse_params(param_text)
    assert params is not None, f"could not read parameter count: {param_text!r}"
    assert 2.5e9 <= params <= 4.0e9, f"parameter count not about 3B: {params} ({param_text!r})"


@pytest.fixture(scope="module")
def generation(ollama):
    o = require_ollama(ollama)
    try:
        res, wall = generate(GEN_PROMPT, 80)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return {"error": f"generation failed: {exc}"}
    return {"res": res, "wall": wall, "answer": (res.get("response") or "").strip(),
            "ram_after": meminfo_mb("MemAvailable")}


@pytest.mark.slow
def test_llama_generation_non_empty(generation):
    if "error" in generation:
        pytest.fail(generation["error"])
    res, answer = generation["res"], generation["answer"]
    print(f"\nprompt: {GEN_PROMPT}")
    print(f"answer: {answer}")
    print_gen_stats(res, generation["wall"])
    assert answer, "Llama returned an empty answer"


@pytest.mark.slow
def test_llama_arithmetic_12_times_7(ollama):
    require_ollama(ollama)
    try:
        res, wall = generate(MATH_PROMPT, 16)
    except (urllib.error.URLError, OSError, ValueError) as exc:
        pytest.fail(f"arithmetic check failed: {exc}")
    answer = (res.get("response") or "").strip()
    print(f"\nprompt: {MATH_PROMPT}")
    print(f"answer: {answer}")
    print_gen_stats(res, wall)
    numbers = re.findall(r"\d+", answer.replace(",", ""))
    assert "84" in numbers, f"expected 84 in the answer, got {answer!r}"


@pytest.mark.slow
def test_llama_memory_report(ollama, generation):
    o = require_ollama(ollama)
    total, before = o.get("ram_total"), o.get("ram_before")
    after = generation.get("ram_after") or meminfo_mb("MemAvailable")
    if not (total and before and after):
        print("\nRAM: /proc/meminfo not readable")
        return
    print(f"\nRAM total:              {total:.0f} MB")
    print(f"available before:       {before:.0f} MB")
    print(f"available after tests:  {after:.0f} MB")
    print(f"difference:             {before - after:.0f} MB less available")
    print("(If the model was already loaded by an earlier run, the difference is near zero.)")
