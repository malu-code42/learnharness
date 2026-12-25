/** Plugin agents and workers must keep one Claude Code process across tool rounds. */
import assert from "node:assert/strict";
import { spawn, type ChildProcess } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as sleep } from "node:timers/promises";
import { fileURLToPath } from "node:url";
import test, { type TestContext } from "node:test";
import { Type } from "typebox";
import { createPluginInference } from "../src/server/plugin-inference.ts";
import { createPluginAgentService } from "../src/agent/plugin-agents.ts";
import { runSubagent } from "../src/agent/subagents/pi-run.ts";
import { createClaudeCodeStreamFunction, type RunClaude } from "../src/agent/claude-code/stream.ts";
import { CLAUDE_CODE_MODELS } from "../src/agent/claude-code/provider.ts";

const FAKE = fileURLToPath(new URL("./fixtures/claude-code/fake-claude.mjs", import.meta.url));
const model = CLAUDE_CODE_MODELS[0]!;
const spec = { provider: model.provider, id: model.id, thinkingLevel: "medium" } as const;
const ev = (event: object) => JSON.stringify({ type: "stream_event", event });
const round = (id: string, name: string, args: object) => [
	ev({ type: "message_start", message: { usage: {} } }),
	ev({ type: "content_block_start", index: 0, content_block: { type: "tool_use", id, name: `mcp__learnharness__${name}`, input: {} } }),
	ev({ type: "content_block_delta", index: 0, delta: { type: "input_json_delta", partial_json: JSON.stringify(args) } }),
	ev({ type: "content_block_stop", index: 0 }),
	ev({ type: "message_delta", delta: { stop_reason: "tool_use" }, usage: {} }),
	ev({ type: "message_stop" }),
	JSON.stringify({ fake: "call", id, name, arguments: args }),
];
const REPLY = JSON.stringify({ fake: "reply" });
const HOLD = JSON.stringify({ fake: "hold" });

async function fixture(t: TestContext, scenario: string[]) {
	const dir = mkdtempSync(join(tmpdir(), "lh-plugin-claude-"));
	const children: ChildProcess[] = [];
	t.after(async () => { for (const c of children) c.kill("SIGKILL"); await sleep(50); rmSync(dir, { recursive: true, force: true, maxRetries: 5 }); });
	const file = join(dir, "scenario.jsonl");
	writeFileSync(file, `${scenario.join("\n")}\n`);
	const runClaude: RunClaude = (args, options) => {
		const child = spawn(process.execPath, [FAKE, ...args], { cwd: options.cwd, env: { ...options.env, FAKE_CLAUDE_SCENARIO: file }, stdio: ["pipe", "pipe", "pipe", "ipc"] });
		children.push(child);
		return child as never;
	};
	const streamFn = createClaudeCodeStreamFunction(runClaude);
	const activation = new AbortController();
	t.after(() => activation.abort());
	const adapter = createPluginInference({ signal: activation.signal, dataDirectory: dir }, {
		catalog: () => ({ models: [{ provider: model.provider, id: model.id }], providers: [{ id: model.provider }] }) as never,
		providerKeyPresent: () => true,
		engineForSpec: () => ({ model, level: "medium", streamFn }),
	});
	const records = new Map<string, any>();
	const agents = createPluginAgentService({ engineFor: adapter.engineFor, onUsage: adapter.onUsage, signal: activation.signal, store: {
		list: () => [], get: (id: string) => records.get(id), save: (r: any) => { records.set(r.id, structuredClone(r)); }, resumeNamespace: "test",
	} as never });
	const settled = async (id: string) => { while (agents.get(id).status === "running") await sleep(10); return agents.get(id); };
	return { adapter, agents, children, activation, settled, dir };
}
const exited = async (c: ChildProcess) => { const end = Date.now() + 2000; while (c.exitCode === null && c.signalCode === null) { assert.ok(Date.now() < end, "child still alive"); await sleep(10); } };
const readTool = { name: "read", description: "Read", parameters: Type.Object({ path: Type.String() }) };
const two = [...round("toolu_a", "read", { path: "a" }), ...round("toolu_b", "read", { path: "b" }), REPLY];
const lastText = (s: any) => s.messages.at(-1).content.map((b: any) => b.text ?? "").join("");

test("a plugin agent with two tool calls uses one Claude process", { timeout: 15000 }, async t => {
	const f = await fixture(t, two);
	f.agents.register({ id: "d", instructions: "x", model: spec, maxTurns: 3, tools: [{ ...readTool, execute: async (_id: string, a: any) => ({ content: [{ type: "text", text: `R-${a.path}` }], details: null }) }] } as never);
	const s = f.agents.create("d");
	await f.agents.send(s.id, "go", { requestId: "r1" });
	const done = await f.settled(s.id);
	assert.equal(f.children.length, 1);
	assert.equal(lastText(done), "R-a | R-b");
	assert.equal(readFileSync(join(f.dir, "usage.jsonl"), "utf8").trim().split("\n").length, 3);
});

test("a plugin worker with two tool calls uses one Claude process", { timeout: 15000 }, async t => {
	const f = await fixture(t, two);
	const engine = await f.adapter.engineFor(spec, "background");
	const result = await runSubagent([{ ...readTool, label: "Read", execute: async (_id: string, a: any) => ({ content: [{ type: "text", text: `R-${a.path}` }], details: null }) } as never], { engine, systemPrompt: "x", prompt: "go", maxTurns: 3 });
	assert.equal(f.children.length, 1);
	assert.equal(result.text, "R-a | R-b");
});

test("an answered plugin question continues the same Claude process", { timeout: 15000 }, async t => {
	const f = await fixture(t, [...round("toolu_q", "ask", { path: "q" }), REPLY]);
	f.agents.register({ id: "d", instructions: "x", model: spec, maxTurns: 3, tools: [{ ...readTool, name: "ask", kind: "input" }] } as never);
	const s = f.agents.create("d");
	await f.agents.send(s.id, "go", { requestId: "r1" });
	assert.equal((await f.settled(s.id)).status, "waiting");
	await f.agents.answer(s.id, "toolu_q", "yes", { requestId: "r2" });
	const done = await f.settled(s.id);
	assert.equal(f.children.length, 1);
	assert.equal(lastText(done), "\"yes\"");
});

test("two sessions of one plugin agent never share a process or a result", { timeout: 15000 }, async t => {
	const f = await fixture(t, [...round("toolu_same", "read", { path: "a" }), REPLY]);
	let n = 0;
	f.agents.register({ id: "d", instructions: "x", model: spec, maxTurns: 3, tools: [{ ...readTool, execute: async () => { const turn = ++n, own = `own-${turn}`; await sleep(turn === 1 ? 900 : 300); // The later parked session answers first.
		 return { content: [{ type: "text", text: own }], details: null }; } }] } as never);
	const a = f.agents.create("d"), b = f.agents.create("d");
	await Promise.all([f.agents.send(a.id, "go", { requestId: "r1" }), f.agents.send(b.id, "go", { requestId: "r2" })]);
	const [x, y] = await Promise.all([f.settled(a.id), f.settled(b.id)]);
	assert.equal(f.children.length, 2);
	for (const s of [x, y] as any[]) assert.equal(lastText(s), s.messages.find((m: any) => m.role === "toolResult").content[0].text);
	assert.notEqual(lastText(x), lastText(y));
});

for (const how of ["maxTurns", "cancel", "disable"] as const) test(`a parked plugin process is retired on ${how}`, { timeout: 15000 }, async t => {
	const f = await fixture(t, [...round("toolu_a", "read", { path: "a" }), HOLD]);
	let started!: () => void; const running = new Promise<void>(r => { started = r; });
	f.agents.register({ id: "d", instructions: "x", model: spec, maxTurns: 1, tools: [{ ...readTool, execute: async () => { started(); if (how !== "maxTurns") await sleep(500); return { content: [{ type: "text", text: "R" }], details: null }; } }] } as never);
	const s = f.agents.create("d");
	await f.agents.send(s.id, "go", { requestId: "r1" });
	await running;
	assert.equal(f.children.length, 1);
	if (how !== "maxTurns") assert.equal(f.children[0]!.signalCode, null, "alive while the tool runs");
	if (how === "cancel") f.agents.abort(s.id);
	if (how === "disable") f.activation.abort();
	await exited(f.children[0]!);
});

test("disable while a plugin question is pending closes the process", { timeout: 15000 }, async t => {
	const f = await fixture(t, [...round("toolu_q", "ask", { path: "q" }), HOLD]);
	f.agents.register({ id: "d", instructions: "x", model: spec, maxTurns: 3, tools: [{ ...readTool, name: "ask", kind: "input" }] } as never);
	const s = f.agents.create("d");
	await f.agents.send(s.id, "go", { requestId: "r1" });
	assert.equal((await f.settled(s.id)).status, "waiting");
	await sleep(300);
	assert.ok(f.children[0]!.exitCode === null && f.children[0]!.signalCode === null, "alive while pending");
	f.activation.abort();
	await exited(f.children[0]!);
});
