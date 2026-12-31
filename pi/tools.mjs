// Pi's native definitions supply the schemas, matching, diff and formatting.
// The broker supplies all bytes. No file operation here uses the host filesystem.
// https://github.com/earendil-works/pi/tree/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/src/core/tools
import { resolve } from "node:path";
import {
  createEditToolDefinition, createReadToolDefinition, createWriteToolDefinition,
} from "@earendil-works/pi-coding-agent";

// Pin the paths exposed to Pi and exclude the real project, agent home and logs.
export const cwd = resolve("/workspace");
const filename = "method.py";

// Every operation checks the resolved path, including Pi's alternate spellings.
function checkPath(path) {
  if (path !== resolve(cwd, filename)) throw new Error("Only method.py is editable");
}

// Supply the complete operations object, avoiding all SDK local I/O fallbacks.
function nativeFiles(request) {
  const operations = {
    async access(path) { checkPath(path); },
    async mkdir(dir) {
      if (dir !== cwd) throw new Error("Only the workspace root is available");
    },
    async readFile(path) {
      checkPath(path);
      const reply = await request("read_file", { path: filename });
      if (reply.error) throw new Error(reply.text);
      return Buffer.from(reply.text, "utf8");
    },
    async writeFile(path, content) {
      checkPath(path);
      const reply = await request("write_file", { path: filename, content });
      if (reply.error) throw new Error(reply.text);
    },
  };
  return [
    createReadToolDefinition(cwd, { operations }),
    createEditToolDefinition(cwd, { operations }),
    createWriteToolDefinition(cwd, { operations }),
  ];
}

// In matched mode every definition and every observation comes from Python.
// The native condition replaces only file tools. Both use the same evaluator.
export function definitions(config, request) {
  const native = config.system === null;
  const tools = native ? nativeFiles(request) : [];
  for (const spec of config.tools) {
    const { name, description, parameters } = spec.function;
    if (native && ["read_file", "edit_file", "write_file"].includes(name)) continue;
    if (!/^[a-zA-Z0-9_-]+$/.test(name) || tools.some(tool => tool.name === name)) {
      throw new Error("Tool names must be distinct literal identifiers");
    }
    tools.push({
      name, label: name, description, parameters,
      async execute(_id, args, signal) {
        const reply = await request(name, args, signal);
        return {
          content: [{ type: "text", text: reply.text }],
          details: {}, isError: reply.error, terminate: reply.done,
        };
      },
    });
  }
  return tools;
}
