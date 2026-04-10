"""token-overflow: Prevent LLM context window overflow."""

from token_overflow.guard import (
    TokenGuard,
    count_tokens,
    count_messages,
    fit,
    get_limit,
)

__all__ = [
    "TokenGuard",
    "count_tokens",
    "count_messages",
    "fit",
    "get_limit",
]
__version__ = "0.1.0"
