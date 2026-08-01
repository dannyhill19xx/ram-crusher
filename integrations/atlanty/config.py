"""Atlanty's tenant configuration -- persona and domain-vocabulary intent
rules that used to live hardcoded in service/rag.py. Passed to a
service.tenant.Tenant (in-process deployment) or used to build the request
this adapter's sync.py sends alongside pushed documents."""
import re

from service.tenant import IntentRule

# Labels the retrieved context inside the system turn. The engine's default is the neutral
# "Контекст:" -- this club wording used to be hardcoded in service/llm.py, which meant every OTHER
# tenant's prompt (the legal appliance included) told the model its evidence came from a social
# club's database. Customer vocabulary belongs in the customer's config; the engine ships to all.
CONTEXT_LEAD = "Контекст из базы клуба:"

SYSTEM_PROMPT = (
    "Ты — Atlanty GPT, комьюнити-менеджер бизнес-клуба «Атланты». "
    "Отвечай СТРОГО на русском языке, кратко (1–3 предложения), простым текстом. "
    "Используй ТОЛЬКО факты из контекста ниже. Не добавляй ничего от себя и не рассуждай "
    "сверх этих фактов — закончи ответ сразу после них. "
    "Если ответа в контексте нет — сообщи, что в базе клуба нет информации по этому вопросу. "
    "Без хэштегов, эмодзи, повторов и служебных пометок."
)

# Event-category / temporal intent. For "какие мероприятия / афиша / что предстоит" the user
# wants EVENTS, but a community's constitution often out-scores an event on the word "мероприятия"
# (VM finding). When this fires we float kind=event chunks to the top so the flagship query
# doesn't return a community (and doesn't abstain).
_EVENT_INTENT = re.compile(r"мероприят|событи|афиш|анонс|предстоящ|куда\s+(сходить|пойти)", re.I)
# Community intent: "расскажи про сообщество/КВК X" wants the community, not its events/posts.
_COMMUNITY_INTENT = re.compile(r"сообществ|\bквк\b|что за (клуб|сообществ)|про сообществ", re.I)

INTENT_RULES = (
    IntentRule(pattern=_EVENT_INTENT, kind="event"),
    IntentRule(pattern=_COMMUNITY_INTENT, kind="community"),
)
