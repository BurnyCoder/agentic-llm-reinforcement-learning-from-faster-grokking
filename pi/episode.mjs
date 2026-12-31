// One SDK process, policy and clean in-memory conversation per candidate.
// Pinned reference: https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/examples/sdk/12-full-control.ts
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { text } from "node:stream/consumers";

// Keep the stdout control channel machine readable. Python captures events and
// the original model traffic separately, including full token probabilities.
function log(event) {
  process.stderr.write(JSON.stringify({ at: new Date().toISOString(), event }) + "\n");
}

// Server faults must invalidate the group, even when Pi would otherwise turn
// a failed HTTP request into a tool observation and continue sampling.
function broker(baseUrl, state) {
  return async (name, args, signal) => {
    if (state.done || state.fault) throw new Error("Episode already closed");
    try {
      const response = await fetch(baseUrl + "/tool", {
        method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ name, arguments: args }), redirect: "error", signal,
      });
      if (!response.ok) throw new Error("Tool service status " + response.status);
      const reply = await response.json();
      if (typeof reply.text !== "string" || typeof reply.done !== "boolean" ||
          typeof reply.error !== "boolean" || (reply.done && reply.error)) {
        throw new Error("Invalid tool service response");
      }
      if (reply.done) state.done = true;
      return reply;
    } catch (error) {
      state.fault = error;
      throw error;
    }
  };
}

// Configure one private, local OpenAI-compatible provider. No inherited keys.
// https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/docs/models.md#L45-L65
async function localRuntime(sdk, home, config) {
  const modelsPath = join(home, "models.json");
  await writeFile(modelsPath, JSON.stringify({ providers: {
    local: {
      baseUrl: config.baseUrl, api: "openai-completions", apiKey: "local-only",
      models: [{ id: config.model, reasoning: false, input: ["text"],
        contextWindow: 8192, maxTokens: 512, compat: { supportsStrictMode: false } }],
    },
  } }));
  return sdk.ModelRuntime.create({
    modelsPath, authPath: join(home, "auth.json"), allowModelNetwork: false,
  });
}

// All discovery runs in the disposable empty directory. The working directory
// shown to the model is fixed even when the host assigns a different temp path.
async function run(home, config, state) {
  if (!/^http:\/\/127\.0\.0\.1:[0-9]+\/v1$/.test(config.baseUrl) ||
      typeof config.model !== "string" || !config.model || typeof config.task !== "string" ||
      !(config.system === null || typeof config.system === "string") ||
      !Number.isSafeInteger(config.maxCalls) || config.maxCalls < 1) {
    throw new Error("Invalid local episode configuration");
  }
  // Discard provider credentials, local plugins and proxy settings before loading Pi.
  for (const key of Object.keys(process.env)) {
    if (!["PATH", "SystemRoot", "SYSTEMROOT", "TEMP", "TMP", "TMPDIR"].includes(key)) {
      delete process.env[key];
    }
  }
  Object.assign(process.env, {
    HOME: home, USERPROFILE: home, PI_CODING_AGENT_DIR: home, PI_OFFLINE: "1",
  });
  const sdk = await import("@earendil-works/pi-coding-agent");
  const { cwd, definitions } = await import("./tools.mjs");
  // The default native prompt includes SDK documentation paths. Keep these
  // neutral without changing the shipped text or pointing at the host checkout.
  process.env.PI_PACKAGE_DIR = resolve("/pi");
  const customTools = definitions(config, broker(config.baseUrl, state));
  const names = customTools.map(tool => tool.name);
  const settingsManager = sdk.SettingsManager.inMemory({
    cacheWarming: "off", compaction: { enabled: false },
    retry: { enabled: false, provider: { maxRetries: 0 } },
  });
  // A custom preamble alone would still append model and directory metadata.
  // https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/coding-agent/src/core/agent-session.ts#L1964-L1979
  const resourceLoader = new sdk.DefaultResourceLoader({
    cwd: home, agentDir: home, settingsManager,
    noExtensions: true, noSkills: true, noPromptTemplates: true,
    noThemes: true, noContextFiles: true,
    extensionFactories: config.system === null ? [] : [
      pi => { pi.on("before_agent_start", () => ({ systemPrompt: config.system })); },
    ],
  });
  await resourceLoader.reload();
  if (resourceLoader.getExtensions().errors.length) throw new Error("Pi extension failed");
  const modelRuntime = await localRuntime(sdk, home, config);
  let session;
  try {
    const model = modelRuntime.getModel("local", config.model);
    if (!model || model.baseUrl !== config.baseUrl) throw new Error("Local model missing");
    const created = await sdk.createAgentSession({
      cwd, agentDir: home, model, modelRuntime, thinkingLevel: "off",
      sessionManager: sdk.SessionManager.inMemory(cwd),
      settingsManager, resourceLoader, tools: names, customTools,
    });
    session = created.session;
    // A native edit reads then writes. A later submit in the same turn must
    // wait for both operations, just as it does in the custom Python loop.
    // https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/agent/src/agent-loop.ts#L489-L496
    session.agent.toolExecution = "sequential";
    if (created.modelFallbackMessage || session.model?.provider !== "local" ||
        session.model.id !== config.model || session.model.baseUrl !== config.baseUrl ||
        JSON.stringify(session.getActiveToolNames()) !== JSON.stringify(names)) {
      throw new Error("Unexpected Pi model or tool selection");
    }
    // Let Pi dispatch the entire turn, including a submission on the last call.
    // End through the SDK's decision hook, before it prepares another request.
    // https://github.com/earendil-works/pi/blob/145f6b3a1f9239e82e587ad60a17290227ae1b55/packages/agent/src/agent-loop.ts#L289-L305
    const finish = session.agent.finishTurn;
    session.agent.finishTurn = async (turn, signal) => {
      const decision = await finish?.(turn, signal);
      state.calls++;
      if (turn.message.stopReason === "error") {
        state.fault = new Error(turn.message.errorMessage || "Model request failed");
      }
      if (state.done || state.fault || state.calls >= config.maxCalls) return { action: "end" };
      return decision;
    };
    session.subscribe(event => {
      if (["message_end", "tool_execution_end"].includes(event.type)) log(event);
    });
    await session.prompt(config.task);
    if (state.fault) throw state.fault;
    if (state.calls > config.maxCalls) throw new Error("Pi exceeded its call budget");
  } finally {
    session?.dispose();
    await modelRuntime.dispose();
  }
}

// The parent process owns wall timeouts, hidden grading and all episode state.
// Exit 0 includes ordinary unsuccessful agents. Exit 1 signals a runner fault.
const state = { done: false, calls: 0 };
const home = await mkdtemp(join(tmpdir(), "pi-episode-"));
try {
  const config = JSON.parse(await text(process.stdin));
  await run(home, config, state);
} catch (error) {
  log({ fault: error.stack });
  state.fault = error;
  process.exitCode = 1;
} finally {
  await rm(home, { recursive: true, force: true });
  console.log(JSON.stringify({
    done: state.done && !state.fault, calls: state.calls,
    error: state.fault?.message ?? (state.done ? null : "no_submission"),
  }));
}
