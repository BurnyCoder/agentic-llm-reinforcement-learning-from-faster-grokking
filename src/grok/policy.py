"""Convert OpenAI messages at the Qwen template boundary. Keep sampled IDs separately.
https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/chat_template.jinja
"""
import json
import re


def normalize(messages):
    """Preserve function argument order, indentation and observations on both paths."""
    out = []
    for msg in messages:
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = "".join(part["text"] for part in content)
        row = dict(role=msg["role"],content=content)
        if "tool_call_id" in msg:
            row["tool_call_id"] = msg["tool_call_id"]
        calls = []
        for tool in msg.get("tool_calls", []):
            fun = tool["function"]
            args = fun["arguments"]
            args = json.loads(args) if isinstance(args,str) else args
            calls.append(dict(type="function",id=tool["id"],function=dict(name=fun["name"], arguments=args)))
        if calls:
            row["tool_calls"] = calls
        out.append(row)
    return out


def parse(raw, turn):
    """Accept only complete Qwen XML tool calls. The pilot has string parameters."""
    result = dict(role="assistant",content=raw)
    calls = []
    for name, body in re.findall(
        r"<tool_call>\s*<function=(\w+)>(.*?)</function>\s*</tool_call>",raw,re.S
    ):
        args = {}
        for key,value in re.findall(r"<parameter=(\w+)>(.*?)</parameter>",body,re.S):
            args[key] = value.removeprefix("\n").removesuffix("\n")
        calls.append(dict(type="function",id=f"call_{turn}_{len(calls)}",
                          function=dict(name=name,arguments=json.dumps(args))))
    if calls:
        result.update(content=raw.split("<tool_call>",1)[0].strip(),tool_calls=calls)
    return result
