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
