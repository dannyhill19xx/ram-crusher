"""Generation-quality gate: does the model ANSWER correctly, in Russian, from the context?

Retrieval quality (recall@3, MRR) is model-independent — it measures whether the right chunk
was found. It says nothing about whether the model then used it. Swapping the generation model
(the single biggest speed lever available on CPU) therefore cannot be judged by the existing
gate at all, which is why this module exists.

Three metrics, all gates:

- `answer_accuracy` — the expected fact appears in the answer. The point of a grounded RAG
  answer; if this falls, nothing else matters.
- `ru_ratio` — share of Cyrillic among letters. Small quantized models code-switch under
  pressure (this project observed a 7B drifting into Chinese, and hashtag spam from an
  over-strict prompt). A fluent answer in the wrong language is a failed answer, and a
  substring check alone would not catch it.
- `false_abstain_rate` — answered "нет информации" although the evidence was retrieved. The
  packing bug found on 2026-07-29 (an oversized chunk yielding an empty context) produced
  exactly this failure, and no metric in the harness would have noticed.

Grading is substring-based on purpose: an LLM judge would add a second model's failure modes
to a measurement whose whole job is to be trustworthy, and these questions have short,
checkable factual answers.
"""
import re

# (question, accepted answer variants, must-not-appear). Facts come from the club fixture in
# spike/atlanty_retrieval_eval.py, so the answers are actually present in the retrieved corpus.
RU_ANSWER_SET = [
    ("когда митап по нетворкингу", ["19:00", "19.00", "19 00", "1 августа", "01.08", "2026-08-01"], []),
    ("когда мастер-класс по венчурным раундам", ["18:00", "18.00", "10 августа", "2026-08-10"], []),
    ("про что сообщество КВК Финансы и инвестиции", ["деньг", "капитал", "инвестиц", "финанс"], []),
    ("про что сообщество КВК Маркетинг", ["маркетинг", "продаж"], []),
    ("какое сообщество развивает полезные связи", ["нетворкинг", "связ"], []),
    ("что обсуждали маркетологи на встрече", ["план", "итог", "встреч"], []),
]

_ABSTAIN = ("нет информации", "не найдено", "нет данных", "не могу найти",
            "информация отсутствует", "нет сведений")

_CYRILLIC = re.compile(r"[а-яёА-ЯЁ]")
_LETTERS = re.compile(r"[^\W\d_]", re.UNICODE)


def ru_ratio(text):
    """Cyrillic share of the letters in `text`. 1.0 = pure Russian, 0.0 = no Cyrillic at all.
    Returns None for text with no letters (a bare number is not evidence either way — counting
    it as 0.0 would penalise a correct numeric answer)."""
    letters = _LETTERS.findall(text or "")
    if not letters:
        return None
    return len(_CYRILLIC.findall(text)) / len(letters)


def is_abstain(text):
    low = (text or "").lower()
    return any(phrase in low for phrase in _ABSTAIN)


def grade(answer, accepted, forbidden=()):
    """{correct, abstained, ru_ratio, forbidden_hit} for one answer."""
    low = (answer or "").lower()
    return {
        "correct": any(v.lower() in low for v in accepted),
        "abstained": is_abstain(answer),
        "ru_ratio": ru_ratio(answer),
        "forbidden_hit": any(f.lower() in low for f in (forbidden or ())),
    }


def score(graded):
    """Aggregate per-question grades into the suite's metrics.

    `false_abstain_rate` counts abstentions among questions whose evidence IS in the corpus —
    every question in RU_ANSWER_SET is answerable, so any abstention here is a false one.
    `ru_ratio` averages only over answers that contained letters.
    """
    n = len(graded) or 1
    ratios = [g["ru_ratio"] for g in graded if g["ru_ratio"] is not None]
    return {
        "answer_accuracy": sum(1 for g in graded if g["correct"]) / n,
        "false_abstain_rate": sum(1 for g in graded if g["abstained"]) / n,
        "ru_ratio": (sum(ratios) / len(ratios)) if ratios else None,
        "forbidden_rate": sum(1 for g in graded if g["forbidden_hit"]) / n,
    }
