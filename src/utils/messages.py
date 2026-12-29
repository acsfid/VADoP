"""Message formatting helpers shared by training and inference."""

from __future__ import annotations

from typing import Any


def flatten_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(part for part in parts if part)
    return str(content)


def flatten_messages_for_language_model(
    messages: list[dict[str, Any]],
) -> list[dict[str, str]]:
    return [
        {
            "role": str(message["role"]),
            "content": flatten_message_content(message.get("content", "")),
        }
        for message in messages
    ]
