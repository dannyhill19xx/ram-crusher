"""Variant B — measure the SPEED LEVER directly: tokens-per-Russian-word for a stock Qwen
tokenizer vs the Russian-dense-tokenizer candidates. Fertility ~= prefill+decode cost per RU
text, so a lower ratio is ~proportionally faster on CPU (and fits more RU text per context).
Only downloads the tokenizers (~few MB), not the multi-GB GGUFs.

Run: PYTHONIOENCODING=utf-8 python -m spike.ru_tokenizer_fertility"""
from transformers import AutoTokenizer

# Representative club-like Russian text (the RAG context + questions are Russian).
RU_TEXT = (
    "Клуб «Атланты» объединяет предпринимателей и топ-менеджеров для обмена опытом. "
    "В четверг в девятнадцать часов в Москве пройдёт митап по нетворкингу для резидентов, "
    "спикер — Анна Иванова, тема выступления: как выстраивать полезные деловые связи и "
    "расширять сеть контактов. Эксперт по венчурным инвестициям помогает участникам клуба "
    "готовить инвестиционные раунды, оценку компании и переговоры с фондами. "
    "Комьюнити-менеджер отвечает на вопросы о мероприятиях, сообществах и правилах клуба."
)
CANDIDATES = {
    "Qwen2.5-7B (stock, baseline)": "Qwen/Qwen2.5-7B-Instruct",
    "RuadaptQwen3-4B (+48k RU)":    "RefalMachine/RuadaptQwen3-4B-Instruct",
    "T-lite-it-2.1 (Qwen3-8B)":     "t-tech/T-lite-it-2.1",
}


def main():
    n_words = len(RU_TEXT.split())
    n_chars = len(RU_TEXT)
    print(f"RU sample: {n_words} words, {n_chars} chars\n")
    print(f"  {'tokenizer':32}{'tokens':>8}{'tok/word':>10}{'tok/char':>10}{'vs stock':>10}")
    base = None
    for label, repo in CANDIDATES.items():
        try:
            tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
            n = len(tok.encode(RU_TEXT, add_special_tokens=False))
            if base is None:
                base = n
            print(f"  {label:32}{n:>8}{n/n_words:>10.2f}{n/n_chars:>10.3f}{base/n:>9.2f}x")
        except Exception as ex:
            print(f"  {label:32}  download/load failed: {str(ex)[:60]}")
    print("\n  'vs stock' > 1 means fewer tokens per RU text => ~proportionally faster prefill+decode")
    print("  on CPU AND more Russian fits per context. Validate quality separately (adaptation can")
    print("  cause MERA/MMLU forgetting; Doklady 2025).")


if __name__ == "__main__":
    main()
