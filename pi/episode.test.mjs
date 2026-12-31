// End-to-end protocol tests use real Pi, a scripted local HTTP peer and no model.
// Node test API: https://nodejs.org/api/test.html
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { createServer } from "node:http";
import { fileURLToPath } from "node:url";
import { test } from "node:test";

// Keep schemas independent of the bridge to catch accidental provider rewrites.
function tool(name, fields) {
  const properties = Object.fromEntries(fields.map(key => [key, { type: "string" }]));
  return { type: "function", function: { name, description: name, parameters: {
    type: "object", properties, required: fields, additionalProperties: false,
  } } };
}
const tools = [tool("read_file", ["path"]), tool("write_file", ["path", "content"]),
  tool("edit_file", ["path", "before", "after"]), tool("trial", []), tool("submit", [])];
const file = { path: "method.py" };

// Exercise the streaming tool parser, including fragmented JSON across events.
// https://platform.openai.com/docs/api-reference/chat-streaming
function completion(response, step, [name, args]) {
  response.writeHead(200, { "Content-Type": "text/event-stream" });
  const send = (delta, finish_reason = null) => response.write("data: " + JSON.stringify({
    id: "chat-" + step, object: "chat.completion.chunk", created: 1, model: "qwen",
    choices: [{ index: 0, delta, finish_reason }],
  }) + "\n\n");
  const raw = JSON.stringify(args);
  send({ role: "assistant", tool_calls: [{ index: 0, id: "call_" + step,
    type: "function", function: { name, arguments: raw.slice(0, 1) } }] });
  send({ tool_calls: [{ index: 0, function: { arguments: raw.slice(1) } }] });
  send({}, "tool_calls");
  response.end("data: [DONE]\n\n");
}

// Model and tool calls are separate and only the mock runner can mutate the file.
async function play(t, script, options = {}) {
  const prompts = [], operations = [];
  let method = "pass\n";
  const server = createServer(async (req, res) => {
    let data = "";
    req.setEncoding("utf8");
    for await (const chunk of req) data += chunk;
    const body = JSON.parse(data);
    if (req.url === "/v1/chat/completions") {
      const step = prompts.push(body);
      if (!script[step - 1]) return res.writeHead(500).end("unexpected model request");
      return completion(res, step, script[step - 1]);
    }
    if (req.url !== "/v1/tool") return res.writeHead(404).end();
    operations.push(body);
    if (body.name === "write_file") method = body.arguments.content;
    const error = body.name === "trial" && method === "pass\n";
    const text = error ? "repair needed" : body.name === "read_file" ? method : "ok";
    res.setHeader("Content-Type", "application/json");
    res.end(JSON.stringify({ text, error, done: body.name === "submit" }));
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => server.close());
  const child = spawn(process.execPath, [fileURLToPath(new URL("./episode.mjs", import.meta.url))],
    { timeout: 45000 });
  t.after(() => { if (child.exitCode === null) child.kill(); });
  let stdout = "", stderr = "";
  child.stdout.setEncoding("utf8").on("data", chunk => { stdout += chunk; });
  child.stderr.setEncoding("utf8").on("data", chunk => { stderr += chunk; });
  child.stdin.end(JSON.stringify({
    baseUrl: "http://127.0.0.1:" + server.address().port + "/v1", model: "qwen",
    task: "Improve method.py", system: null, tools, maxCalls: 12, ...options,
  }));
  const [code] = await once(child, "close");
  return { code, stdout, stderr, prompts, operations, method };
}

test("native Pi reads, repairs, checks and submits the brokered file", async t => {
  const episode = await play(t, [
    ["read", file], ["trial", {}],
    ["edit", { ...file, edits: [{ oldText: "pass", newText: "rate = 3" }] }],
    ["trial", {}], ["submit", {}],
  ]);
  assert.equal(episode.code, 0, episode.stderr);
  assert.deepEqual(JSON.parse(episode.stdout), { done: true, error: null, calls: 5 });
  assert.equal(episode.prompts.length, 5);
  const first = episode.prompts[0];
  assert.equal(first.model, "qwen");
  assert.equal(first.stream, true);
  assert.match(first.messages[0].content, /coding assistant running inside pi/);
  assert.doesNotMatch(first.messages[0].content, /node_modules|faster-grokking|\.codex/);
  assert.deepEqual(first.tools.map(t => t.function.name).sort(), ["edit", "read", "submit", "trial", "write"]);
  assert.equal(episode.prompts[2].messages.at(-1).content, "repair needed");
  assert.equal(episode.method, "rate = 3\n");
});

test("matched Pi keeps exact prompt, ordered definitions, tool text and indentation", async t => {
  const system = "One shared prompt.";
  const change = { ...file, content: 'def f():\n    return "a"\n' };
  const result = await play(t, [["read_file", file], ["write_file", change], ["submit", {}]], { system });
  assert.equal(result.code, 0, result.stderr);
  assert.equal(JSON.parse(result.stdout).done, true);
  assert.equal(result.prompts.length, 3);
  for (const prompt of result.prompts) {
    assert.deepEqual(prompt.messages.filter(m => m.role === "system"), [{ role: "system", content: system }]);
    assert.deepEqual(prompt.tools, tools);
  }
  assert.equal(result.prompts[1].messages.at(-1).content, "pass\n");
  assert.deepEqual(result.operations[1], { name: "write_file", arguments: change });
  assert.equal(result.method, change.content);
});

test("native virtual paths cannot reach the host, with a hard model-call cap", async t => {
  const result = await play(t, [["read", { path: "../private" }],
    ["write", { path: "../other", content: "x" }]], { maxCalls: 2 });
  assert.equal(result.code, 0, result.stderr);
  assert.equal(result.prompts.length, 2);
  assert.equal(JSON.parse(result.stdout).done, false);
  assert.equal(result.operations.length, 0);
});

test("transport failure is distinct from a graded agent failure, without retries", async t => {
  const result = await play(t, []);
  assert.equal(result.code, 1, result.stderr);
  assert.equal(result.prompts.length, 1);
  assert.equal(JSON.parse(result.stdout).done, false);
});
