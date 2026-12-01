"""
Prompt formatting helpers shared by the memory layer.

The therapist prompts themselves live in app/therapy/prompts.py.
"""


def format_context_for_llm(contexts: list[dict]) -> str:
    """Format context entries into readable text for LLM."""
    if not contexts:
        return "No previous context available."

    formatted = []
    for ctx in contexts:
        data = ctx.get('data') if isinstance(ctx.get('data'), dict) else ctx
        text = data.get('text', '')
        tags = ', '.join(data.get('tags', []))
        if text:
            formatted.append(f"- {text} (tags: {tags})")

    return "\n".join(formatted) if formatted else "No previous context available."


def format_joint_guidance_for_llm(guidance_contexts: list[dict]) -> str:
    """Format redacted internal guidance for the joint therapist prompt.

    Stored metadata such as sensitive topic labels and avoid terms is
    intentionally omitted here. The joint agent should receive therapeutic
    strategy, not the raw category of the private disclosure.
    """
    if not guidance_contexts:
        return ""

    formatted = []
    for ctx in guidance_contexts:
        data = ctx.get('data') if isinstance(ctx.get('data'), dict) else ctx
        guidance = (data or {}).get('guidance', '')
        if guidance:
            formatted.append(f"- Guidance: {guidance}")

    return "\n".join(formatted)


def format_messages_for_llm(messages: list[dict]) -> str:
    """Format messages into readable transcript for LLM."""
    formatted = []
    for msg in messages:
        sender = msg.get('sender_name', 'Unknown')
        content = msg.get('content', '')
        formatted.append(f"{sender}: {content}")

    return "\n".join(formatted)
