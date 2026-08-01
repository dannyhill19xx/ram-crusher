"""RAM Crusher RAG engine — the tenant-agnostic core.

Retrieval, budgeting, the generation seam and multi-tenancy. Knows nothing about any
specific customer: their vocabulary, persona and schema live in their own adapter
(integrations/<customer>/), which calls this package's public API from the outside.
A string naming one customer inside this package is a bug — it ships to all of them.
"""
