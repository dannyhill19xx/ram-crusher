"""Measure prefill (prompt-eval) + decode tok/s for the candidate chat models via the
already-built llama-cli, and compute TTFT for a RAG-sized context. Picks the interactive
model by TTFT (spec §9, Phase 0). NOTE: measured on THIS box as a proxy; re-run on the
VM (Zen4/AVX-512/4 vCPU) before go-live. Run: python -m spike.atlanty_latency [llama-cli]"""
import re
import subprocess
import sys

LLAMA_CLI = sys.argv[1] if len(sys.argv) > 1 else "/c/Users/kandr/lc/build/bin/llama-cli.exe"
MODELS = {
    "7b": "models/qwen2.5-7b-instruct-q4_k_m.gguf",
    "3b": "models/qwen2.5-3b-instruct-q4_k_m.gguf",
}
PROMPT_TOKENS = 1024          # a realistic small RAG context


def bench(model_path):
    prompt = ("Контекст: " + ("резиденты клуба обсуждают инвестиции и нетворкинг. " * 60))[:6000]
    out = subprocess.run(
        [LLAMA_CLI, "-m", model_path, "-p", prompt, "-n", "64", "-t", "4", "-fa", "off",
         "--no-display-prompt", "-st"],
        capture_output=True, text=True, timeout=1200).stderr
    pe = re.search(r"prompt eval time.*?([\d.]+) tokens per second", out)
    de = re.search(r"\beval time.*?([\d.]+) tokens per second", out)
    prefill = float(pe.group(1)) if pe else 0.0
    decode = float(de.group(1)) if de else 0.0
    ttft = (PROMPT_TOKENS / prefill) if prefill else float("inf")
    return prefill, decode, ttft


def main():
    print(f"  {'model':6}{'prefill tok/s':>14}{'decode tok/s':>14}{'TTFT@1024ctx (s)':>18}")
    for key, path in MODELS.items():
        try:
            p, d, t = bench(path)
            print(f"  {key:6}{p:>14.1f}{d:>14.1f}{t:>18.1f}")
        except Exception as ex:
            print(f"  {key:6}  bench failed: {ex}")
    print("  Pick the chat model by TTFT (target a few seconds). Re-measure on the VM.")


if __name__ == "__main__":
    main()
