"""The product boundary: a customer integrates by being registered as a
Tenant and pushing their own documents through service/app.py's generic
ingestion endpoint (POST /documents) with their own API key -- we never
reach into a customer's database with knowledge of their schema. Compare
integrations/atlanty/ (a customer-specific adapter that runs OUTSIDE this
package and calls the same public API a customer would).

Each tenant gets an isolated index, cache, and config (system prompt,
intent-boost rules, retrieval weights), so anything specific to one
customer's domain (vocabulary, persona, `kind` taxonomy) lives in their own
Tenant config -- never in service/rag.py, which stays domain-agnostic."""
from dataclasses import dataclass, field

DEFAULT_SYSTEM_PROMPT = (
    "Ты — ассистент, отвечающий на вопросы СТРОГО на основе предоставленного "
    "контекста. Отвечай кратко и по делу, на языке вопроса. Если ответа в "
    "контексте нет — прямо скажи, что информации по этому вопросу нет. "
    "Не добавляй ничего от себя."
)


@dataclass(frozen=True)
class IntentRule:
    """If `pattern` (a compiled `re.Pattern`) matches the query, float chunks
    of `kind` above equally/near-relevant chunks of other kinds -- see
    service/rag.py's retrieve_and_pack. Optional: a tenant with no
    domain-specific `kind` vocabulary just supplies none."""
    pattern: object   # re.Pattern
    kind: str


@dataclass
class Tenant:
    """One customer's isolated slice of the service. `store`/`cache` start
    `None` (an empty tenant) until documents are pushed via POST /documents
    or built via POST /reindex (if a doc_provider is configured for them)."""
    tenant_id: str
    store: object = None
    cache: object = None
    reranker: object = None
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    intent_rules: tuple = ()
    dense_weight: float = 0.7


class TenantRegistry:
    """api_key -> Tenant. In-memory only, matching this sidecar's
    single-instance scope (same caveat as service/metrics.py's counters) --
    a multi-instance deployment needs a shared store instead."""
    def __init__(self):
        self._by_key: dict[str, Tenant] = {}

    def register(self, api_key: str, tenant: Tenant) -> None:
        self._by_key[api_key] = tenant

    def resolve(self, api_key: str) -> Tenant | None:
        return self._by_key.get(api_key)

    def __len__(self):
        return len(self._by_key)
