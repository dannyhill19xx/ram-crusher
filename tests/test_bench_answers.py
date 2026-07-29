"""Tests for the generation-quality graders.

These decide whether a model swap ships, so the grader's own failure modes matter: it must
catch a fluent answer in the wrong language, must not punish a bare numeric answer for having
no Cyrillic, and must recognise an abstention as a distinct failure from a wrong answer.
"""
from bench import answers as A


# ------------------------------------------------------------------ ru_ratio

def test_pure_russian_is_one():
    assert A.ru_ratio("Митап состоится первого августа") == 1.0


def test_pure_english_is_zero():
    assert A.ru_ratio("The meetup is on August first") == 0.0


def test_code_switching_is_detected_as_partial():
    """The real failure this guards: a 7B drifting into Chinese mid-answer. Fluent, wrong."""
    ratio = A.ru_ratio("Митап состоится 会议将于八月一日举行")
    assert 0.0 < ratio < 0.6


def test_digits_and_punctuation_do_not_count_as_letters():
    assert A.ru_ratio("Митап: 19:00, 01.08.2026!") == 1.0


def test_letterless_answer_is_none_not_zero():
    """A bare numeric answer is correct for 'when'; scoring it 0.0 Russian would punish it."""
    assert A.ru_ratio("19:00") is None
    assert A.ru_ratio("") is None


# ------------------------------------------------------------------ abstain

def test_abstain_phrases_are_recognised():
    for text in ("Нет информации", "в контексте НЕТ ДАННЫХ", "К сожалению, нет сведений."):
        assert A.is_abstain(text), text


def test_a_real_answer_is_not_an_abstention():
    assert not A.is_abstain("Митап по нетворкингу состоится 1 августа в 19:00.")


def test_none_is_not_an_abstention_crash():
    assert A.is_abstain(None) is False


# ------------------------------------------------------------------ grade

def test_grade_accepts_any_variant():
    g = A.grade("Митап пройдёт 01.08 в 19.00", ["19:00", "19.00"], [])
    assert g["correct"] is True and g["abstained"] is False


def test_grade_is_case_insensitive():
    assert A.grade("ПРО ДЕНЬГИ И КАПИТАЛ", ["деньг"], [])["correct"] is True


def test_grade_marks_a_wrong_answer_incorrect():
    assert A.grade("Митап в 21:00", ["19:00"], [])["correct"] is False


def test_grade_flags_forbidden_content():
    g = A.grade("Ответ: #маркетинг #продажи", ["маркетинг"], ["#"])
    assert g["correct"] is True and g["forbidden_hit"] is True


def test_abstention_is_incorrect_and_flagged_separately():
    """Two distinct failures: a wrong answer and a refusal to answer at all. The packing bug
    on 2026-07-29 produced the second kind, so they must not be collapsed."""
    g = A.grade("нет информации", ["19:00"], [])
    assert g["correct"] is False and g["abstained"] is True


# ------------------------------------------------------------------ score

def _g(correct, abstained=False, ru=1.0, forbidden=False):
    return {"correct": correct, "abstained": abstained, "ru_ratio": ru,
            "forbidden_hit": forbidden}


def test_score_aggregates_all_four_metrics():
    s = A.score([_g(True), _g(True), _g(False, abstained=True), _g(False, forbidden=True)])
    assert s["answer_accuracy"] == 0.5
    assert s["false_abstain_rate"] == 0.25
    assert s["forbidden_rate"] == 0.25
    assert s["ru_ratio"] == 1.0


def test_score_ru_ratio_ignores_letterless_answers():
    s = A.score([_g(True, ru=None), _g(True, ru=0.5)])
    assert s["ru_ratio"] == 0.5          # averaged over the ONE answer that had letters


def test_score_ru_ratio_is_none_when_nothing_had_letters():
    assert A.score([_g(True, ru=None)])["ru_ratio"] is None


def test_score_on_empty_input_does_not_divide_by_zero():
    s = A.score([])
    assert s["answer_accuracy"] == 0.0 and s["ru_ratio"] is None


# ------------------------------------------------------------------ the golden set itself

def test_golden_set_is_answerable_and_well_formed():
    assert len(A.RU_ANSWER_SET) >= 5
    for question, accepted, forbidden in A.RU_ANSWER_SET:
        assert question and accepted, question
        assert isinstance(accepted, list) and all(v for v in accepted)
        assert isinstance(forbidden, list)


def test_golden_set_questions_are_russian():
    for question, _a, _f in A.RU_ANSWER_SET:
        assert A.ru_ratio(question) == 1.0, question


def test_no_accepted_variant_is_an_abstain_phrase():
    """A question whose 'correct' answer is an abstain phrase would make the two metrics
    contradict each other."""
    for _q, accepted, _f in A.RU_ANSWER_SET:
        for variant in accepted:
            assert not A.is_abstain(variant), variant


def test_answer_quality_metrics_are_gates_in_the_store():
    from bench import store
    for metric in ("answer_accuracy", "ru_ratio", "false_abstain_rate", "forbidden_rate"):
        assert store.meta_for(metric)["gate"] is True, metric
    assert store.meta_for("false_abstain_rate")["higher_is_better"] is False
    assert store.meta_for("answer_accuracy")["higher_is_better"] is True
