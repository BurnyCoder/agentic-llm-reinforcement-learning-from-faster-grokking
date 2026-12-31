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


def test_matched_histories():
    a,b=scripted(14),scripted(40)
    assert a == b
    b[0][1][0]["function"]["description"] += " altered"
    assert a != b
