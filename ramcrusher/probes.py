"""Evaluation probes for quality-under-compression: multi-needle recall,
instruction-following, and aggregation — the realistic risks (cf. "The Pitfalls
of KV Cache Compression", arXiv:2510.00231) beyond single needle-in-haystack.

Pure + testable; the real-model runs live in spike/quality_eval.py.
"""
import re

NEEDLE_TMPL = "important fact : the access code for {k} is {v} ."

FILLER = ("the harbor town exported salt and dried fish to the northern provinces . "
          "coastal lighthouses once burned whale oil to warn passing ships . ")


def build_corpus(filler_sentence, inserts, target_words):
    """Build ~target_words of filler and splice each (text, depth_fraction) in.
    Spliced deepest-first so earlier insertion indices stay valid."""
    reps = max(1, target_words // len(filler_sentence.split()))
    words = (filler_sentence * reps).split()
    out = list(words)
    for text, depth in sorted(inserts, key=lambda x: -x[1]):
        pos = min(len(out), int(len(words) * depth))
        out[pos:pos] = text.split()
    return " ".join(out)


def multineedle_corpus(needles, filler, target_words, depths=None):
    """needles: dict key->value. Insert one 'access code for {k} is {v}' per needle."""
    items = list(needles.items())
    if depths is None:
        depths = [(i + 1) / (len(items) + 1) for i in range(len(items))]
    inserts = [(NEEDLE_TMPL.format(k=k, v=v), d) for (k, v), d in zip(items, depths)]
    return build_corpus(filler, inserts, target_words)


def grade_multineedle(output, needles):
    """Fraction of needle values that appear in the output."""
    o = output.replace(",", "").replace(" ", "")
    return sum(1 for v in needles.values() if str(v) in o) / len(needles)


def grade_number_only(output):
    """Instruction 'answer with only the number' obeyed iff output is bare digits."""
    return bool(re.fullmatch(r"\d+", output.strip().rstrip(".")))


def run_multineedle(engine, needles, target_words):
    """Ingest a corpus with one code per needle, ask for all of them, grade recall."""
    engine.store.chunks.clear()
    engine.store.ingest([multineedle_corpus(needles, FILLER, target_words)])
    q = "List every access code mentioned: " + ", ".join(needles) + "."
    return grade_multineedle(engine.answer(q).text, needles)
