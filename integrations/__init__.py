"""Customer-specific integration adapters. Each subpackage owns exactly one
customer's schema/domain knowledge and talks to the core `service/` product
ONLY through its public API (POST /documents, /chat) -- never the other way
around. Nothing under service/ imports from here."""
