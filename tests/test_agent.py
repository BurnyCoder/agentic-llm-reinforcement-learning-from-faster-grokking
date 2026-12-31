"""Check tool formatting, independent workspaces, hard limits and native Pi dispatch."""
import json
import pytest
from grok.harness import Tools, episode
from grok.policy import normalize, parse


def test_multiline():
    s = 'x = "a"\n    if i < 2:\n        y = 8'
    raw = '<tool_call>\n<function=edit_file>\n<parameter=new>\n'+s+'\n</parameter>\n</function>\n</tool_call>'
    msg = parse(raw, 0)
    assert normalize([msg])[0]["tool_calls"][0]["function"]["arguments"]["new"] == s
    assert normalize([{"role":"user","content":[{"type":"text","text":"ok"}]}])[0]["content"] == "ok"


def test_native_tool_arguments():
    """Pi expects an array of edit objects and numeric read ranges, even though Qwen emits XML."""
    edits = [{"oldText": "    x = 1\n", "newText": "    x = 2\n"}]
    raw = (
        "<tool_call><function=edit><parameter=path>method.py</parameter>"
        f"<parameter=edits>\n{json.dumps(edits)}\n</parameter></function></tool_call>"
        "<tool_call><function=read><parameter=path>method.py</parameter>"
        "<parameter=offset>2</parameter><parameter=limit>3</parameter></function></tool_call>"
        "<tool_call><function=write><parameter=path>method.py</parameter>"
        "<parameter=content>[1, 2]</parameter></function></tool_call>"
    )
    calls = normalize([parse(raw, 1)])[0]["tool_calls"]
    assert [call["function"]["arguments"] for call in calls] == [
        {"path": "method.py", "edits": edits},
        {"path": "method.py", "offset": 2, "limit": 3},
        {"path": "method.py", "content": "[1, 2]"},
    ]


def test_broken_edit_reaches_tool_validation():
    """Malformed model output is a tool error, not a failed experiment runner."""
    raw = "<tool_call><function=edit><parameter=edits>[{</parameter></function></tool_call>"
    call = normalize([parse(raw, 0)])[0]["tool_calls"][0]
    assert call["function"]["arguments"] == {"edits": "[{"}


def test_workspace():
    t = Tools("abc", lambda code: code)
    assert t.call("read_file", {"path":"../method.py"})["error"]
    assert t.call("edit_file", {"path":"method.py","old":"a","new":"z"})["text"]
    assert t.call("read_file", {"path":"method.py"})["text"] == "zbc"
    for _ in range(2):
        assert not t.call("trial", {})["error"]
    assert t.call("trial", {})["error"]
    assert t.call("submit", {})["done"]
    assert t.call("write_file", {"path":"method.py","content":"new"})["error"]
    assert t.submitted == "zbc"
    assert Tools("abc", None).source == "abc"


def scripted(number):
    captured = []
    def action(messages, tools):
        names = [s["function"]["name"] for s in tools]
        native = "read" in names
        read = "read" if native else "read_file"
        write = "write" if native else "write_file"
        calls = [(read,dict(path="method.py")), (write,dict(path="method.py",content="bad")),
                 ("trial",{}), (write,dict(path="method.py",content="good")), ("trial",{}), ("submit",{})]
        i = len(captured)
        captured.append((normalize(messages), tools))
        name,args = calls[i]
        assert name in names
        return dict(role="assistant",content="",tool_calls=[dict(id=f"call_{i}",type="function",
                    function=dict(name=name,arguments=json.dumps(args)))])
    seen=[]
    def feedback(code):
        seen.append(code)
        return "compile error" if code == "bad" else "corrected"
    t=Tools("initial",feedback)
    episode(number,action,t,lambda *a,**kw: None)
    assert seen == ["bad","good"] and t.submitted == "good"
    return captured


def test_native():
    scripted(1)
    scripted(27)


@pytest.mark.parametrize("same_turn", [False, True])
def test_qwen_xml_native_edit_and_submit(same_turn):
    """Exercise the actual XML, HTTP and Pi dispatch path together with no model."""
    t = Tools("rate = 1\n", None)
    edit = (
        '<tool_call><function=edit><parameter=path>method.py</parameter>'
        '<parameter=edits>[{"oldText":"rate = 1","newText":"rate = 2"}]</parameter>'
        '</function></tool_call>'
    )
    submit = '<tool_call><function=submit></function></tool_call>'
    scripted_xml = iter([edit + submit] if same_turn else [edit, submit])
    episode(1, lambda messages, tools: parse(next(scripted_xml), len(messages)), t,
            lambda *a, **kw: None)
    assert t.submitted == "rate = 2\n"


def test_matched_histories():
    a,b=scripted(14),scripted(40)
    assert a == b
    b[0][1][0]["function"]["description"] += " altered"
    assert a != b
