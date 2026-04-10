"""Core token counting and overflow prevention engine."""

import math
from typing import Any, Dict, List, Optional

# Context window limits for popular models
MODEL_LIMITS = {
    # OpenAI
    "gpt-4": 8192,
    "gpt-4-32k": 32768,
    "gpt-4-turbo": 128000,
    "gpt-4-turbo-preview": 128000,
    "gpt-4o": 128000,
    "gpt-4o-mini": 128000,
    "gpt-3.5-turbo": 16385,
    "gpt-3.5-turbo-16k": 16385,
    "o1": 200000,
    "o1-mini": 128000,
    "o1-preview": 128000,
    "o3": 200000,
    "o3-mini": 200000,
    # Anthropic
    "claude-3-opus": 200000,
    "claude-3-opus-20240229": 200000,
    "claude-3-sonnet": 200000,
    "claude-3-sonnet-20240229": 200000,
    "claude-3-haiku": 200000,
    "claude-3-haiku-20240307": 200000,
    "claude-3.5-sonnet": 200000,
    "claude-3.5-haiku": 200000,
    "claude-4-opus": 200000,
    "claude-4-sonnet": 200000,
    # Google
    "gemini-pro": 32768,
    "gemini-1.5-pro": 1048576,
    "gemini-1.5-flash": 1048576,
    "gemini-2.0-flash": 1048576,
    # Meta
    "llama-3-8b": 8192,
    "llama-3-70b": 8192,
    "llama-3.1-8b": 131072,
    "llama-3.1-70b": 131072,
    "llama-3.1-405b": 131072,
    # Mistral
    "mistral-7b": 32768,
    "mistral-large": 128000,
    "mixtral-8x7b": 32768,
}

# Per-message overhead tokens (approximate for chat format)
_MSG_OVERHEAD = 4  # <role> + \n + content + \n


def _get_tiktoken_encoder(model):
    """Try to get tiktoken encoder, return None if not available."""
    try:
        import tiktoken
        try:
            return tiktoken.encoding_for_model(model)
        except KeyError:
            return tiktoken.get_encoding("cl100k_base")
    except ImportError:
        return None


def count_tokens(text, model="gpt-4"):
    """Count tokens in a string.

    Uses tiktoken if available, otherwise approximates at 1 token per 4 chars.
    """
    if not text:
        return 0

    enc = _get_tiktoken_encoder(model)
    if enc:
        return len(enc.encode(text))

    # Approximation: ~4 chars per token for English
    return max(1, math.ceil(len(text) / 4))


def count_messages(messages, model="gpt-4"):
    """Count total tokens in a list of chat messages."""
    total = 3  # every reply is primed with <|start|>assistant<|message|>
    for msg in messages:
        total += _MSG_OVERHEAD
        for key, value in msg.items():
            total += count_tokens(str(value), model)
    return total


def get_limit(model):
    """Get context window limit for a model.

    Returns limit in tokens, or 8192 as safe default for unknown models.
    """
    if model in MODEL_LIMITS:
        return MODEL_LIMITS[model]

    # Try partial match
    model_lower = model.lower()
    for name, limit in MODEL_LIMITS.items():
        if name in model_lower or model_lower in name:
            return limit

    return 8192  # safe default


def fit(text, max_tokens=4000, model="gpt-4", strategy="tail"):
    """Truncate text to fit within a token budget.

    Args:
        text: Text to truncate
        max_tokens: Maximum tokens allowed
        model: Model for token counting
        strategy: 'head' keeps beginning, 'tail' keeps end, 'middle' keeps both

    Returns:
        Truncated text
    """
    if not text:
        return text

    current = count_tokens(text, model)
    if current <= max_tokens:
        return text

    enc = _get_tiktoken_encoder(model)

    if enc:
        tokens = enc.encode(text)
        if strategy == "head":
            return enc.decode(tokens[:max_tokens])
        elif strategy == "tail":
            return enc.decode(tokens[-max_tokens:])
        else:  # middle
            half = max_tokens // 2
            return enc.decode(tokens[:half]) + "\n...\n" + enc.decode(tokens[-half:])
    else:
        # Char-based approximation
        char_budget = max_tokens * 4
        if strategy == "head":
            return text[:char_budget]
        elif strategy == "tail":
            return text[-char_budget:]
        else:
            half = char_budget // 2
            return text[:half] + "\n...\n" + text[-half:]


class TokenGuard:
    """Guard against context window overflow for LLM API calls.

    Args:
        model: Model name (auto-detects limit)
        max_tokens: Override auto-detected limit
        reserve: Tokens to reserve for the response (default 1000)
    """

    def __init__(self, model="gpt-4", max_tokens=None, reserve=1000):
        self.model = model
        self.limit = max_tokens or get_limit(model)
        self.reserve = reserve
        self.budget = self.limit - self.reserve

    def count(self, messages):
        """Count tokens in messages."""
        return count_messages(messages, self.model)

    def would_overflow(self, messages):
        """Check if messages would exceed the context window."""
        return self.count(messages) > self.budget

    def remaining(self, messages):
        """How many tokens of budget remain."""
        return max(0, self.budget - self.count(messages))

    def truncate(self, messages, strategy="tail", reserve=None):
        """Truncate messages to fit within budget.

        Preserves system messages. Truncates content of the longest
        user/assistant message to fit.

        Args:
            messages: List of chat messages
            strategy: 'head', 'tail', or 'middle'
            reserve: Override reserve tokens

        Returns:
            Truncated messages list
        """
        budget = self.limit - (reserve if reserve is not None else self.reserve)

        if count_messages(messages, self.model) <= budget:
            return list(messages)

        result = [dict(m) for m in messages]

        # Calculate overhead (system messages + message formatting)
        system_tokens = 3  # base overhead
        content_msgs = []
        for i, msg in enumerate(result):
            tokens = _MSG_OVERHEAD + count_tokens(msg.get("role", ""), self.model)
            if msg.get("role") == "system":
                system_tokens += tokens + count_tokens(msg.get("content", ""), self.model)
            else:
                content_tokens = count_tokens(msg.get("content", ""), self.model)
                content_msgs.append((i, content_tokens))

        available = budget - system_tokens

        if not content_msgs:
            return result

        if strategy == "tail":
            # Keep messages from the end, trim earlier ones
            kept = 0
            keep_from = len(content_msgs)
            for idx in range(len(content_msgs) - 1, -1, -1):
                msg_idx, tokens = content_msgs[idx]
                overhead = _MSG_OVERHEAD + count_tokens(
                    result[msg_idx].get("role", ""), self.model)
                if kept + tokens + overhead <= available:
                    kept += tokens + overhead
                    keep_from = idx
                else:
                    # Partial fit
                    remaining = available - kept - overhead
                    if remaining > 0:
                        result[msg_idx]["content"] = fit(
                            result[msg_idx].get("content", ""),
                            max_tokens=remaining,
                            model=self.model,
                            strategy="tail",
                        )
                        keep_from = idx
                    break

            # Remove messages that don't fit
            remove_indices = set()
            for idx in range(0, keep_from):
                msg_idx, _ = content_msgs[idx]
                if result[msg_idx].get("role") != "system":
                    remove_indices.add(msg_idx)

            result = [m for i, m in enumerate(result) if i not in remove_indices]

        elif strategy == "head":
            # Keep messages from the beginning, trim later ones
            kept = 0
            for idx, (msg_idx, tokens) in enumerate(content_msgs):
                overhead = _MSG_OVERHEAD + count_tokens(
                    result[msg_idx].get("role", ""), self.model)
                if kept + tokens + overhead <= available:
                    kept += tokens + overhead
                else:
                    remaining = available - kept - overhead
                    if remaining > 0:
                        result[msg_idx]["content"] = fit(
                            result[msg_idx].get("content", ""),
                            max_tokens=remaining,
                            model=self.model,
                            strategy="head",
                        )
                        kept = available
                    # Remove all messages after this
                    remove_indices = set()
                    for later_idx in range(idx + 1, len(content_msgs)):
                        later_msg_idx, _ = content_msgs[later_idx]
                        remove_indices.add(later_msg_idx)
                    result = [m for i, m in enumerate(result) if i not in remove_indices]
                    break

        else:  # middle - truncate the longest message
            if content_msgs:
                longest_idx = max(content_msgs, key=lambda x: x[1])
                msg_idx = longest_idx[0]
                other_tokens = sum(
                    t + _MSG_OVERHEAD for i, t in content_msgs if i != msg_idx
                )
                overhead = _MSG_OVERHEAD + count_tokens(
                    result[msg_idx].get("role", ""), self.model)
                allowed = available - other_tokens - overhead
                if allowed > 0:
                    result[msg_idx]["content"] = fit(
                        result[msg_idx].get("content", ""),
                        max_tokens=allowed,
                        model=self.model,
                        strategy="middle",
                    )

        return result

    def safe(self, messages, strategy="tail", reserve=None):
        """Return messages guaranteed to fit in context window."""
        if not self.would_overflow(messages):
            return list(messages)
        return self.truncate(messages, strategy=strategy, reserve=reserve)
