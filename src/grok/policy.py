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


def _argument(name, key, value):
    """Restore structured Pi arguments without parsing code strings as JSON."""
    # Native schemas at https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/src/core/tools/edit.ts#L18-L35
    # and https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/src/core/tools/read.ts#L12-L16
    try:
        if name == "edit" and key == "edits":
            edits = json.loads(value)
            if isinstance(edits, list) and all(
                isinstance(edit, dict) and all(isinstance(v, str) for v in edit.values())
                for edit in edits
            ):
                return edits
        if name == "read" and key in ("offset", "limit"):
            return int(value)
    except (ValueError, RecursionError):
        # Preserve malformed output for Pi's tool validation and agent feedback.
        pass
    return value


def parse(raw, turn):
    """Convert complete Qwen XML calls to the argument types expected by each tool."""
    result = dict(role="assistant",content=raw)
    calls = []
    for name, body in re.findall(
        r"<tool_call>\s*<function=(\w+)>(.*?)</function>\s*</tool_call>",raw,re.S
    ):
        args = {}
        for key,value in re.findall(r"<parameter=(\w+)>(.*?)</parameter>",body,re.S):
            args[key] = _argument(name, key, value.removeprefix("\n").removesuffix("\n"))
        calls.append(dict(type="function",id=f"call_{turn}_{len(calls)}",
                          function=dict(name=name,arguments=json.dumps(args))))
    if calls:
        result.update(content=raw.split("<tool_call>",1)[0].strip(),tool_calls=calls)
    return result
