"""Measure prefill (prompt-eval) + decode tok/s for the candidate chat models via the
already-built llama-cli, and compute TTFT for a RAG-sized context. Picks the interactive
model by TTFT (spec §9, Phase 0). NOTE: measured on THIS box as a proxy; re-run on the
VM (Zen4/AVX-512/4 vCPU) before go-live.

This build prints a compact perf line: "[ Prompt: X t/s | Generation: Y t/s ]".
Run: python -m spike.atlanty_latency [llama-cli-path]"""
import os
import re
import subprocess
import sys
import tempfile

LLAMA_CLI = sys.argv[1] if len(sys.argv) > 1 else "C:/Users/kandr/lc/build/bin/llama-cli.exe"
MODELS = {
    "7b": "models/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    "3b": "models/qwen2.5-3b-instruct-q4_k_m.gguf",
    "ruadapt-4b": "models/ruadapt-qwen3-4b/Q4_K_M.gguf",   # variant B: RU-dense tokenizer
}
PROMPT_TOKENS = 1024          # a realistic small RAG context

_PROMPT = ("Контекст: " + ("резиденты клуба обсуждают инвестиции, нетворкинг и цели. " * 90) +
           "\nВопрос: что обсуждают резиденты? Ответь кратко.")


def bench(model_path):
    fd, path = tempfile.mkstemp(suffix=".txt")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(_PROMPT)
    try:
        out = subprocess.run(
            [LLAMA_CLI, "-m", model_path, "-f", path, "-st", "--no-display-prompt",
             "-n", "48", "-t", "4", "-fa", "off", "--temp", "0.3"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=1200, stdin=subprocess.DEVNULL).stdout
    finally:
        os.remove(path)
    m = re.search(r"Prompt:\s*([\d.]+)\s*t/s\s*\|\s*Generation:\s*([\d.]+)\s*t/s", out)
    if not m:
        return 0.0, 0.0, float("inf")
    prefill, decode = float(m.group(1)), float(m.group(2))
    ttft = (PROMPT_TOKENS / prefill) if prefill else float("inf")
    return prefill, decode, ttft


def main():
    print(f"  {'model':6}{'prefill t/s':>12}{'decode t/s':>12}{'TTFT@1024 (s)':>15}{'~200-tok answer (s)':>20}")
    for key, path in MODELS.items():
        try:
            p, d, t = bench(path)
            gen200 = (200 / d) if d else float("inf")
            print(f"  {key:6}{p:>12.1f}{d:>12.1f}{t:>15.1f}{gen200:>20.1f}")
        except Exception as ex:
            print(f"  {key:6}  bench failed: {ex}")
    print("  TTFT = prefill of the RAG context (streaming can't hide it). Pick by TTFT +")
    print("  keep the RAG context SMALL. Re-measure on the VM (Zen4 AVX-512, 4 vCPU).")


if __name__ == "__main__":
    main()
