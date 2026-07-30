"""A HARD Russian retrieval evaluation — because the existing one is at its ceiling.

The 10-query club set (`spike/atlanty_retrieval_eval.py`) scores recall@3 0.90 BM25-only and
1.00 hybrid. That is a fine regression guard and a useless improvement detector: every
experiment reads "unchanged", so there is no way to tell a good idea from a bad one. This
module generates a corpus and query set with deliberate headroom.

What makes it hard, and why each choice matters:

- **Near-duplicate distractors.** Every fact appears in a document that is textually almost
  identical to ~9 others, differing only in the entity, date and amount. Lexical overlap
  therefore cannot discriminate; the retriever must match the *specific* token. This is the
  realistic failure mode for a legal/club corpus full of contracts from one template, and it is
  exactly what a tiny hand-written fixture cannot reproduce.
- **Query classes, scored separately.** An aggregate number hides which capability moved. A
  change that fixes paraphrase but breaks numeric lookup should be visible as such.
- **Unanswerable queries.** A retriever that returns its best guess for everything looks perfect
  on answerable queries. `abstain` queries have no supporting document, so precision has a cost.

Honest limitation, stated up front: this eval is SYNTHETIC and authored by the same agent that
optimizes against it, so a gain here is evidence about the mechanism, not about production. Its
job is to give experiments enough resolution to be distinguishable; the club set stays as the
real-data regression gate, and any adopted change must hold on both.
"""
import random
import re

# Deterministic by construction: one seed, no clock, no external state -- so a number measured
# today is comparable to the same number measured next month.
SEED = 20260730

_COMMUNITIES = [
    ("маркетинг", "маркетинга и продаж"),
    ("финансы", "финансов и инвестиций"),
    ("нетворкинг", "деловых связей"),
    ("производство", "промышленного производства"),
    ("технологии", "технологий и разработки"),
    ("логистика", "перевозок и складов"),
    ("ритейл", "розничной торговли"),
    ("медицина", "медицинских услуг"),
    ("образование", "образовательных программ"),
    ("строительство", "строительства и подряда"),
]

_SPEAKERS = ["Анна Иванова", "Пётр Смирнов", "Ольга Кузнецова", "Игорь Волков",
             "Мария Соколова", "Дмитрий Орлов", "Елена Морозова", "Сергей Лебедев",
             "Наталья Козлова", "Алексей Новиков"]

_CITIES = ["Москве", "Санкт-Петербурге", "Казани", "Екатеринбурге", "Новосибирске",
           "Нижнем Новгороде", "Самаре", "Ростове-на-Дону", "Уфе", "Красноярске"]


def build_corpus(n_per_kind=10):
    """Generate the corpus. Returns a list of docs in service/etl.py's shape.

    Three kinds, each a template instantiated `n_per_kind` times so that every document has
    near-twins: `event` (date/time/city/speaker), `contract` (parties/amount/penalty/term) and
    `community` (charter text). Only the entity-specific tokens differ between twins.
    """
    rng = random.Random(SEED)
    docs = []
    for i, (short, long) in enumerate(_COMMUNITIES[:n_per_kind]):
        docs.append({
            "kind": "community", "ref_id": f"C{i}", "domain_id": f"C{i}",
            "title": f"КВК {short.capitalize()}",
            "text": (f"Сообщество клуба по теме {long}. Резиденты обмениваются опытом, "
                     f"разбирают кейсы и помогают друг другу расти. Куратор направления "
                     f"проводит регулярные встречи участников."),
        })
    for i in range(n_per_kind):
        short, long = _COMMUNITIES[i % len(_COMMUNITIES)]
        hour = 9 + i
        day = 1 + i
        docs.append({
            "kind": "event", "ref_id": f"E{i}", "domain_id": f"C{i % len(_COMMUNITIES)}",
            "title": f"Встреча по теме {long}",
            "text": (f"Встреча резидентов по теме {long} пройдёт {day} сентября 2026 года "
                     f"в {hour}:00 в {_CITIES[i % len(_CITIES)]}. Спикер — "
                     f"{_SPEAKERS[i % len(_SPEAKERS)]}. Обсуждаем практику и разбираем кейсы."),
        })
    for i in range(n_per_kind):
        short, long = _COMMUNITIES[i % len(_COMMUNITIES)]
        amount = 100_000 * (i + 1)
        penalty = round(0.05 * (i + 1), 2)
        term = 10 + 5 * i
        docs.append({
            "kind": "contract", "ref_id": f"D{i}", "domain_id": f"C{i % len(_COMMUNITIES)}",
            "title": f"Договор оказания услуг в сфере {long}",
            "text": (f"Договор оказания услуг в сфере {long}. Стоимость работ составляет "
                     f"{amount} рублей. Срок выполнения — {term} рабочих дней с даты "
                     f"подписания. Неустойка за просрочку составляет {penalty} процента "
                     f"за каждый день просрочки. Оплата производится по факту приёмки."),
        })
    rng.shuffle(docs)
    return docs


def build_queries(n_per_kind=10):
    """[(query, gold_ref_ids, query_class)] over the corpus from build_corpus().

    Classes:
      lexical     — the answer shares surface words with the query (the easy case)
      paraphrase  — the answer shares almost NO surface words (dense retrieval's job)
      numeric     — discriminated only by a number/date/amount
      entity      — must pick one of ~10 near-identical twins by its entity
      multi       — several documents are acceptable/required
      abstain     — nothing in the corpus answers it; gold is EMPTY
    """
    q = []
    # entity disambiguation among near-twins
    for i in (0, 3, 7):
        short, long = _COMMUNITIES[i % len(_COMMUNITIES)]
        q.append((f"когда встреча по теме {long}", {f"E{i}"}, "entity"))
    # numeric / amount / penalty discrimination
    q.append(("договор со стоимостью 300000 рублей", {"D2"}, "numeric"))
    q.append(("договор с неустойкой 0.25 процента за день", {"D4"}, "numeric"))
    q.append(("какой договор выполняется 25 рабочих дней", {"D3"}, "numeric"))
    q.append(("встреча 5 сентября 2026", {"E4"}, "numeric"))
    q.append(("встреча в 12:00", {"E3"}, "numeric"))
    # paraphrase: no lexical overlap with the target text
    q.append(("где обсуждают деньги и капитал", {"C1", "E1", "D1"}, "paraphrase"))
    q.append(("сообщество про полезные знакомства", {"C2"}, "paraphrase"))
    q.append(("кто помогает с продвижением товара", {"C0"}, "paraphrase"))
    q.append(("объединение врачей", {"C7"}, "paraphrase"))
    q.append(("группа про стройку и подряды", {"C9"}, "paraphrase"))
    # lexical
    q.append(("договор оказания услуг в сфере логистики перевозок и складов",
              {"D5"}, "lexical"))
    q.append(("спикер Игорь Волков", {"E3"}, "lexical"))
    q.append(("встреча в Казани", {"E2"}, "lexical"))
    q.append(("КВК Технологии", {"C4"}, "lexical"))
    # multi: any contract mentioning a penalty clause
    q.append(("неустойка за просрочку", {f"D{i}" for i in range(n_per_kind)}, "multi"))
    q.append(("во сколько начинаются встречи резидентов",
              {f"E{i}" for i in range(n_per_kind)}, "multi"))
    # abstain: plausible-sounding, absent from the corpus. There are deliberately MANY of these
    # (10 of 29 queries): with only three, any threshold tuned to separate answerable from
    # unanswerable is fitting noise -- measured on 2026-07-30, three was not enough to conclude
    # anything, so the class was expanded to give the measurement some power.
    q.append(("когда состоится турнир по футболу", set(), "abstain"))
    q.append(("какой размер уставного капитала клуба", set(), "abstain"))
    q.append(("телефон службы поддержки", set(), "abstain"))
    q.append(("кто основал клуб и в каком году", set(), "abstain"))
    q.append(("сколько стоит годовое членство", set(), "abstain"))
    q.append(("правила возврата денежных средств", set(), "abstain"))
    q.append(("где посмотреть запись прошлого вебинара", set(), "abstain"))
    q.append(("какая парковка есть у офиса", set(), "abstain"))
    q.append(("политика обработки персональных данных", set(), "abstain"))
    q.append(("вакансии в команде клуба", set(), "abstain"))
    return q


# --------------------------------------------------------------------------- long documents
#
# A separate corpus, because the short one above CANNOT measure chunking: its documents are
# 22-37 words, so every chunk_tokens setting yields exactly one chunk per document (verified
# 2026-07-30 before running a sweep that would have been meaningless). Chunk granularity only
# matters when a document is long enough to split and the answer lives in ONE part of it --
# which is precisely the legal appliance's reality: multi-page contracts where the question is
# about a single clause.
#
# The metric also has to change. Document-level recall is nearly insensitive to chunk size (the
# right contract is found either way); what moves is whether the *answering clause* actually
# reaches the prompt, and how many tokens are spent getting it there. So each query carries an
# `answer_marker`: a distinctive string that must appear in the packed context for the model to
# have any chance of answering. That is the quantity that connects retrieval to correctness.

_CLAUSES = [
    ("предмет", "Предметом договора является оказание услуг {topic} силами исполнителя."),
    ("стоимость", "Стоимость работ по настоящему договору составляет {amount} рублей."),
    ("срок", "Срок выполнения работ составляет {term} рабочих дней с даты подписания."),
    ("оплата", "Оплата производится в течение {pay_days} банковских дней после приёмки."),
    ("неустойка", "Неустойка за просрочку составляет {penalty} процента за каждый день просрочки."),
    ("приёмка", "Приёмка результата оформляется актом в течение {accept_days} дней."),
    ("конфиденциальность",
     "Стороны обязуются сохранять конфиденциальность в течение {nda_years} лет после исполнения."),
    ("расторжение",
     "Договор может быть расторгнут при уведомлении за {notice} календарных дней."),
    ("форс-мажор",
     "Стороны освобождаются от ответственности при обстоятельствах непреодолимой силы."),
    ("споры", "Споры рассматриваются в арбитражном суде города {court}."),
]

# Answer markers are PHRASES anchored to their clause, never bare values. A bare number is
# hopeless as a marker in a document full of numbers: measured 2026-07-30, "21" matched the
# clause NUMBER 21 in every contract and "0.1" matched inside "0.15", so the first grounding
# measurement was badly inflated. `penalty` is formatted to two decimals for the same reason —
# "0.10" is not a substring of "0.15", while "0.1" is.
_MARKERS = {
    "неустойка": "{penalty} процента",
    "оплата": "{pay_days} банковских дней",
    "конфиденциальность": "в течение {nda_years} лет",
    "споры": "города {court}",
}

# 16 distinct courts, so a 12-document corpus never reuses one. Reuse would make an answer
# marker ambiguous: the value would appear in two contracts and a context retrieved from the
# WRONG one would score as correctly grounded. Measured on 2026-07-30 with a 10-court cycle,
# that inflated grounding_rate above doc_hit_rate — an impossible ordering that gave the bug away.
_COURTS = ["Москвы", "Санкт-Петербурга", "Казани", "Екатеринбурга", "Новосибирска",
           "Самары", "Уфы", "Перми", "Омска", "Тюмени", "Волгограда", "Воронежа",
           "Саратова", "Краснодара", "Челябинска", "Иркутска"]

# Boilerplate identical across every contract. Real agreements are mostly this, with the
# answering clause a single line inside it -- so without filler the task is unrealistically easy
# AND chunk granularity cannot bind (a 100-word document fits any budget whole). The filler is
# deliberately the SAME in all documents: it carries no discriminating signal, which is what
# forces retrieval to work on the few value-bearing lines.
_FILLER = [
    "Настоящий договор составлен в двух экземплярах, имеющих одинаковую юридическую силу.",
    "Все изменения и дополнения к договору действительны при оформлении в письменном виде.",
    "Стороны подтверждают, что обладают необходимой правоспособностью для заключения договора.",
    "Исполнитель самостоятельно определяет способы и методы выполнения работ.",
    "Заказчик обязуется предоставить исполнителю необходимую для работ информацию.",
    "Стороны назначают ответственных лиц для оперативного взаимодействия по договору.",
    "Переписка сторон по электронной почте признаётся юридически значимой.",
    "Уступка прав по договору третьим лицам допускается только с согласия другой стороны.",
    "Недействительность отдельного положения не влечёт недействительности договора в целом.",
    "Стороны не несут ответственности за упущенную выгоду друг друга.",
    "К договору применяется материальное право Российской Федерации.",
    "Договор вступает в силу с момента подписания уполномоченными представителями сторон.",
    "Стороны обязуются уведомлять об изменении реквизитов в течение пяти рабочих дней.",
    "Работы выполняются в объёме, согласованном сторонами в приложении к договору.",
]


def build_long_corpus(n_docs=12):
    """Multi-clause contracts (~10 clauses, ~180-220 words each) with per-document values, so a
    query must locate the right clause of the right contract. Returns docs + a lookup of the
    values used, so queries and their answer markers stay consistent with the text."""
    docs, facts = [], {}
    if n_docs > len(_COURTS):
        raise ValueError(f"n_docs must be <= {len(_COURTS)} so court names stay unique")
    for i in range(n_docs):
        _short, topic = _COMMUNITIES[i % len(_COMMUNITIES)]
        v = {
            "topic": topic,
            "amount": 100_000 * (i + 1),
            "term": 10 + 5 * i,
            "pay_days": 3 + i,
            "penalty": f"{0.05 * (i + 1):.2f}",      # 2 decimals: "0.10" is not a substring of "0.15"
            "accept_days": 5 + i,
            # every value must be UNIQUE across the corpus, or its answer marker matches text in
            # another contract and a wrong-document hit scores as correct grounding
            "nda_years": 21 + i,
            "notice": 15 + 5 * i,
            "court": _COURTS[i],
        }
        # Interleave value-bearing clauses with shared boilerplate so the answering line is a
        # small fraction of the document, as in a real agreement.
        parts, fi = [], 0
        for _name, tpl in _CLAUSES:
            parts.append(tpl.format(**v))
            for _ in range(2):
                parts.append(_FILLER[fi % len(_FILLER)])
                fi += 1
        body = " ".join(f"{n + 1}. {p}" for n, p in enumerate(parts))
        ref = f"L{i}"
        facts[ref] = v
        docs.append({"kind": "contract", "ref_id": ref, "domain_id": ref,
                     "title": f"Договор оказания услуг {topic}", "text": body})
    return docs, facts


def build_long_queries(facts):
    """[(query, gold_ref_ids, clause_name, answer_marker)] over build_long_corpus().

    Each query names its contract by an unambiguous attribute (the amount) and asks about ONE
    clause. `answer_marker` is the exact substring the packed context must contain — the clause
    value — so grounding is checked against the text the model would actually see, not against a
    document id it never sees.
    """
    qs = []
    refs = sorted(facts, key=lambda r: int(r[1:]))
    asks = {
        "неустойка": "какая неустойка в договоре на {amt} рублей",
        "оплата": "через сколько дней оплата по договору на {amt} рублей",
        "споры": "в каком суде рассматриваются споры по договору на {amt} рублей",
        "конфиденциальность": "сколько лет действует конфиденциальность в договоре на {amt} рублей",
    }
    for ref in refs[:8]:
        v = facts[ref]
        for clause, ask in asks.items():
            qs.append((ask.format(amt=v["amount"]), {ref}, clause,
                       _MARKERS[clause].format(**v)))
    return qs


def marker_found(marker, text):
    """Is `marker` present in `text` at WORD BOUNDARIES?

    Plain `in` is wrong for this and produced two rounds of inflated numbers on 2026-07-30:
    "3 банковских дней" is a substring of "13 банковских дней", so a wrong contract's clause
    scored as the right one. Anchoring both ends at word boundaries fixes the whole class rather
    than the instances (re-numbering the values would only have moved the collision)."""
    if not marker:
        return False
    pattern = re.escape(marker)
    if re.match(r"\w", marker):
        pattern = r"\b" + pattern
    if re.search(r"\w$", marker):
        pattern = pattern + r"\b"
    return re.search(pattern, text) is not None


def assert_markers_unambiguous(docs, queries):
    """Every answer marker must occur in EXACTLY ONE document, else grounding is unmeasurable.

    Without this, a marker present in two contracts lets a context retrieved from the wrong one
    count as correctly grounded. That happened on 2026-07-30 (`nda_years` cycled over four values,
    courts over ten) and produced `grounding_rate` ABOVE `doc_hit_rate` — an ordering that cannot
    occur if grounding requires the right document, which is what exposed the flaw. Called by the
    experiment so the instrument fails loudly instead of reporting inflated numbers.
    """
    problems = []
    for _q, gold, clause, marker in queries:
        owners = [d["ref_id"] for d in docs if marker_found(marker, d["text"])]
        if len(owners) != 1:
            problems.append(f"marker {marker!r} ({clause}) appears in {owners or 'NO'} documents, "
                            f"expected exactly one (gold {sorted(gold)})")
    if problems:
        raise AssertionError("ambiguous answer markers:\n  " + "\n  ".join(problems))
    return True


def score_grounding(contexts, queries, ranked_per_query=None, token_count_fn=None):
    """Did the ANSWER reach the prompt, and at what token cost?

    `contexts[i]` is the packed context string for `queries[i]`; `ranked_per_query[i]` the
    ordered ref_ids (optional). Returns:
      grounding_rate  — fraction of queries whose context contains the answer marker. This is the
                        CEILING on answer accuracy: a value the model never sees cannot be quoted.
      doc_hit_rate    — fraction whose top-3 documents included the right contract. Reported
                        separately because right-document/wrong-clause counts as success for a
                        document-level recall metric while being useless to the model — the gap
                        between the two rates is exactly what chunk granularity controls.
      context_tokens  — mean real token count of the packed context (the latency price).
      tokens_per_hit  — context_tokens / grounding_rate: tokens spent per successfully grounded
                        answer, the efficiency number a chunking change should improve.
    """
    grounded = doc_hits = 0
    toks = []
    for i, (ctx, (_q, gold, _clause, marker)) in enumerate(zip(contexts, queries)):
        if marker_found(marker, ctx):
            grounded += 1
        if ranked_per_query is not None and gold & set(ranked_per_query[i][:3]):
            doc_hits += 1
        toks.append(token_count_fn(ctx) if token_count_fn else len(ctx.split()))
    n = len(queries) or 1
    rate = grounded / n
    mean_toks = sum(toks) / len(toks) if toks else 0.0
    return {"grounding_rate": rate,
            "doc_hit_rate": (doc_hits / n) if ranked_per_query is not None else None,
            "context_tokens": mean_toks,
            "tokens_per_hit": (mean_toks / rate) if rate else float("inf")}


def score(ranked_per_query, queries, k=3):
    """Aggregate retrieval quality. `ranked_per_query[i]` is the ordered ref_id list for
    `queries[i]`.

    Answerable and unanswerable queries are scored on DIFFERENT axes on purpose:
    - answerable -> recall@k, MRR
    - abstain    -> `abstain_precision`: fraction of unanswerable queries that returned
      nothing. A retriever with no relevance floor scores 0 here while looking perfect on
      recall, which is the trap this eval exists to expose.
    """
    hits = mrr = n_ans = 0
    abstained = n_abs = 0
    per_class = {}
    for ranked, (_q, gold, klass) in zip(ranked_per_query, queries):
        bucket = per_class.setdefault(klass, {"hit": 0, "n": 0})
        bucket["n"] += 1
        if not gold:
            n_abs += 1
            ok = len(ranked) == 0
            abstained += 1 if ok else 0
            bucket["hit"] += 1 if ok else 0
            continue
        n_ans += 1
        top = ranked[:k]
        got = bool(gold & set(top))
        hits += 1 if got else 0
        bucket["hit"] += 1 if got else 0
        rank = next((i + 1 for i, r in enumerate(ranked) if r in gold), 0)
        mrr += (1.0 / rank) if rank else 0.0
    return {
        "recall_at_3": hits / n_ans if n_ans else None,
        "mrr": mrr / n_ans if n_ans else None,
        "abstain_precision": abstained / n_abs if n_abs else None,
        "per_class": {k2: v["hit"] / v["n"] for k2, v in sorted(per_class.items())},
    }
