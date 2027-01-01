"""Two real agent loops and one permission boundary. See pi/README.md."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import subprocess
import threading
from .study import experiment

SYSTEM = "Research changes to a classifier. Use the supplied tools. You work in /workspace."
TASK = ("Inspect method.py, edit it and call submit. Minimize training seconds for a fresh "
        "transformer to first reach 99% validation accuracy. Try up to two trial calls for "
        "development feedback. Use general-purpose learning methods. Keep the three entry points, "
        "the data, a trainable transformer and one full batch per step. No task-specific arithmetic, "
        "learning outside step, files, network or changes to scoring. Submit one method within 12 calls.")
SPECS = {
    "read_file": ("Read method.py.", ["path"]),
    "write_file": ("Replace method.py with the complete supplied source.", ["path","content"]),
    "edit_file": ("Replace one exact unique substring in method.py.", ["path","old","new"]),
    "trial": ("Run the current method on a fresh development split.", []),
    "submit": ("Freeze the current method and end this attempt.", []),
}


def definitions():
    """A fresh ordered schema prevents mutation across attempts."""
    return [dict(type="function",function=dict(name=name,description=description,
            parameters=dict(type="object",properties={k:dict(type="string") for k in keys},
                            required=list(keys),additionalProperties=False)))
            for name,(description,keys) in SPECS.items()]


class Tools:
    """One virtual file per session, backed by memory. No host paths or shell."""
    def __init__(self,source,trial,log=lambda *a,**kw: None):
        self.source, self.trial, self.log = source,trial,log
        self.submitted, self.trials = None, 0

    def call(self,name,args):
        """Freeze before returning success. All later calls are rejected."""
        result = dict(error=False,done=False,text="OK")
        try:
            if self.submitted is not None:
                raise ValueError("Submission already frozen")
            if name not in SPECS or not isinstance(args,dict) or set(args) != set(SPECS[name][1]):
                raise ValueError("Unexpected tool or arguments")
            if any(type(s) is not str for s in args.values()) or args.get("path","method.py") != "method.py":
                raise ValueError("Only method.py and string arguments are supported")
            if name == "read_file":
                result["text"] = self.source
            elif name == "trial":
                if self.trials >= 2:
                    raise ValueError("Trial limit reached")
                self.trials += 1
                result["text"] = self.trial(self.source)
            elif name == "submit":
                self.submitted, result["done"] = self.source, True
            else:
                if name == "edit_file":
                    if not args["old"] or self.source.count(args["old"]) != 1:
                        raise ValueError("Need one exact match")
                    new = self.source.replace(args["old"],args["new"])
                else:
                    new = args["content"]
                if len(new.encode()) > 32768:
                    raise ValueError("File limit exceeded")
                self.source = new
        except ValueError as exc:
            result.update(error=True,text=str(exc))
        self.log("tool",name=name,arguments=args,result=result)
        return result


def episode(number,action,tools,log):
    """Pilot only. Reject later interventions until their separate protocols are ready."""
    row = experiment(number)
    if row.live or row.knowledge != "general" or row.target != "generalization":
        raise ValueError("Pilot only supports first-crossing general edits between runs")
    system = SYSTEM if row.interface == "matched" else None
    if row.harness == "pi":
        return pi(action,tools,system,log)
    messages = [dict(role="system",content=system or "You are a Python ML research assistant."),
                dict(role="user",content=TASK)]
    for _ in range(12):
        msg = action(messages,definitions())
        messages.append(msg)
        if not msg.get("tool_calls"):
            break
        for call in msg["tool_calls"]:
            f = call["function"]
            reply = tools.call(f["name"],json.loads(f["arguments"]))
            if reply["done"]:
                return
            messages.append(dict(role="tool",tool_call_id=call["id"],content=reply["text"]))


def pi(action,tools,system,log):
    """Route a single local Pi session. HTTPServer serializes GPU calls and file edits."""
    faults = []
    requests = []
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):
            """The structured event log supersedes the default HTTP access log."""

        def do_POST(self):
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size < 2_000_000 or faults:
                    raise ValueError("Invalid request")
                body = json.loads(self.rfile.read(size))
                if self.path == "/v1/tool":
                    response = tools.call(body["name"],body["arguments"])
                    content, data = "application/json", json.dumps(response)
                elif self.path == "/v1/chat/completions" and body["model"] == "qwen":
                    msg = action(body["messages"],body.get("tools",[]))
                    requests.append(body["model"])
                    content, data = "text/event-stream", stream(msg)
                else:
                    raise ValueError("Unexpected route")
                self.send_response(200)
                self.send_header("Content-Type",content)
                self.end_headers()
                self.wfile.write(data.encode())
            except Exception as exc:
                faults.append(exc)
                self.send_error(500)

    script = Path(__file__).resolve().parents[2] / "pi/episode.mjs"
    with HTTPServer(("127.0.0.1",0),Handler) as server:
        config = dict(baseUrl=f"http://127.0.0.1:{server.server_port}/v1",model="qwen",
                      system=system,task=TASK,tools=definitions(),maxCalls=12)
        background = threading.Thread(target=server.serve_forever,args=(.05,),daemon=True)
        background.start()
        try:
            proc = subprocess.run(["node",str(script)],input=json.dumps(config),text=True,
                                  env={"PATH":os.environ["PATH"]},timeout=1800,capture_output=True)
        finally:
            server.shutdown()
            background.join()
    log("pi",stdout=proc.stdout,stderr=proc.stderr)
    if faults:
        raise faults[0]
    if proc.returncode or json.loads(proc.stdout)["done"] != (tools.submitted is not None):
        raise RuntimeError(f"Pi session failed: {proc.stderr[-1200:]}")
    if json.loads(proc.stdout)["calls"] != len(requests):
        raise RuntimeError("Pi and the inference broker recorded different call counts")


def stream(msg):
    """Frame the completed sample in the OpenAI streaming schema expected by Pi."""
    calls = msg.get("tool_calls",[])
    delta = dict(msg)
    if calls:
        delta["tool_calls"] = [dict(call,index=i) for i,call in enumerate(calls)]
    def chunk(delta,stop):
        event = dict(id="local",model="qwen",object="chat.completion.chunk",created=1,
                     choices=[dict(index=0,delta=delta,finish_reason=stop)])
        return "data: " + json.dumps(event) + "\n\n"
    return chunk(delta,None)+chunk({},"tool_calls" if calls else "stop")+"data: [DONE]\n\n"
