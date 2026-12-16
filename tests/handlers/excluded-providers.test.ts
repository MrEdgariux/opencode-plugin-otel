import { describe, test, expect } from "bun:test"
import {
  finalizeSession,
  handleExecutionEnded,
  handleExecutionStarted,
  handlePromptEnqueued,
  handleRetryScheduled,
  handleSessionCreated,
  handleUsageUpdated,
} from "../../src/handlers/session.ts"
import { handleStepEnded, handleStepFailed, handleStepStarted, handleTextEnded } from "../../src/handlers/step.ts"
import { handleToolCalled, handleToolInputStarted, handleToolSuccess } from "../../src/handlers/tool.ts"
import { handlePermissionAsked, handlePermissionReplied } from "../../src/handlers/permission.ts"
import { captureModelContext, handleModelRequest } from "../../src/handlers/chat-headers.ts"
import { makeCtx, evt, tokens, type MockContext } from "../helpers.ts"

function excludedCtx(): MockContext {
  return makeCtx("proj_test", [], [], true, {}, false, ["openrouter"])
}

function seed(m: MockContext, sessionID = "ses_1") {
  handleSessionCreated(evt("session.created", { sessionID, projectID: "proj_test", agent: "build" }), m.ctx)
}

function enqueuePrompt(m: MockContext, text: string, sessionID = "ses_1", inboxID = "inbox_1", capture = true) {
  handlePromptEnqueued(evt("session.inbox.enqueued", {
    sessionID,
    inboxID,
    item: { type: "user", payload: { text, files: [], agents: [], skills: [] }, delivery: "queue" },
  }), m.ctx, capture)
}

function startStep(m: MockContext, providerID: string, assistantMessageID = "msg_1", sessionID = "ses_1") {
  handleStepStarted(evt("session.step.started", {
    sessionID,
    assistantMessageID,
    agent: "build",
    model: { id: "some-model", providerID },
    started: 1500,
  }), m.ctx)
}

function endStep(m: MockContext, assistantMessageID = "msg_1", sessionID = "ses_1") {
  handleStepEnded(evt("session.step.ended", {
    sessionID, assistantMessageID, finish: "stop", cost: 0.25, tokens: tokens(10, 5),
  }, 2000), m.ctx)
}

describe("excluded providers", () => {
  test("suppresses step spans, metrics, logs, text, and deferred prompt content", () => {
    const m = excludedCtx()
    seed(m)
    enqueuePrompt(m, "secret prompt")
    expect(m.logger.records.some((r) => r.body === "user_prompt")).toBe(false)
    handleExecutionStarted(evt("session.execution.started", { sessionID: "ses_1" }), m.ctx)
    const runSpan = m.tracer.spans.find((s) => s.name === "opencode.session")!
    expect(runSpan.attributes["input.value"]).toBeUndefined()
    startStep(m, "openrouter")
    handleTextEnded(evt("session.text.ended", { sessionID: "ses_1", assistantMessageID: "msg_1", ordinal: 0, text: "secret output" }), m.ctx)
    expect(m.ctx.tracing.stepOutputs.has("msg_1")).toBe(false)
    handleStepEnded(evt("session.step.ended", {
      sessionID: "ses_1", assistantMessageID: "msg_1", finish: "stop", cost: 9, tokens: tokens(100, 50),
    }, 2000), m.ctx)
    handleUsageUpdated(evt("session.usage.updated", { sessionID: "ses_1", cost: 9, tokens: tokens(100, 50) }), m.ctx)
    expect(m.ctx.tracing.sessionTotals.get("ses_1")!.tokens).toBe(0)
    expect(m.tracer.spans.some((s) => s.name === "opencode.llm")).toBe(false)
    expect(m.counters.token.calls).toHaveLength(0)
    expect(m.counters.cost.calls).toHaveLength(0)
    expect(m.counters.cache.calls).toHaveLength(0)
    expect(m.counters.message.calls).toHaveLength(0)
    expect(m.counters.modelUsage.calls).toHaveLength(0)
    expect(m.logger.records.some((r) => r.body === "api_request")).toBe(false)

    handleExecutionEnded(evt("session.execution.succeeded", { sessionID: "ses_1" }), m.ctx, { type: "succeeded" })
    expect(runSpan.ended).toBe(false)
    expect(m.logger.records.some((r) => r.body === "user_prompt")).toBe(false)

    finalizeSession("ses_1", m.ctx)
    expect(m.histograms.sessionDuration.calls).toHaveLength(0)
    expect(m.histograms.sessionToken.calls).toHaveLength(0)
    expect(m.histograms.sessionCost.calls).toHaveLength(0)
    expect(m.logger.records.some((r) => r.body === "session.idle")).toBe(false)
  })

  test("suppresses failed steps and the session error log for an excluded-only execution", () => {
    const m = excludedCtx()
    seed(m)
    handleExecutionStarted(evt("session.execution.started", { sessionID: "ses_1" }), m.ctx)
    startStep(m, "openrouter")
    handleStepFailed(evt("session.step.failed", {
      sessionID: "ses_1", assistantMessageID: "msg_1", error: { type: "ProviderError", message: "secret boom" }, cost: 1, tokens: tokens(10, 5),
    }, 2000), m.ctx)
    expect(m.counters.token.calls).toHaveLength(0)
    expect(m.logger.records.some((r) => r.body === "api_error")).toBe(false)
    handleExecutionEnded(evt("session.execution.failed", {
      sessionID: "ses_1", error: { type: "ProviderError", message: "secret boom" },
    }), m.ctx, { type: "failed", error: { type: "ProviderError", message: "secret boom" } })
    expect(m.logger.records.some((r) => r.body === "session.error")).toBe(false)
    expect(m.tracer.spans.find((s) => s.name === "opencode.session")!.ended).toBe(false)
  })

  test("emits allowed provider telemetry normally when other providers are excluded", () => {
    const m = excludedCtx()
    seed(m)
    enqueuePrompt(m, "hello allowed")
    handleExecutionStarted(evt("session.execution.started", { sessionID: "ses_1" }), m.ctx)
    startStep(m, "anthropic")
    handleTextEnded(evt("session.text.ended", { sessionID: "ses_1", assistantMessageID: "msg_1", ordinal: 0, text: "allowed output" }), m.ctx)
    endStep(m)
    expect(m.counters.token.calls.length).toBeGreaterThan(0)
    expect(m.counters.modelUsage.calls[0]!.attrs["provider"]).toBe("anthropic")
    expect(m.logger.records.some((r) => r.body === "api_request")).toBe(true)
    handleExecutionEnded(evt("session.execution.succeeded", { sessionID: "ses_1" }), m.ctx, { type: "succeeded" })
    const runSpan = m.tracer.spans.find((s) => s.name === "opencode.session")!
    expect(runSpan.ended).toBe(true)
    expect(runSpan.attributes["input.value"]).toBe("hello allowed")
    const prompts = m.logger.records.filter((r) => r.body === "user_prompt")
    expect(prompts).toHaveLength(1)
    expect(prompts[0]!.attributes?.["prompt"]).toBe("hello allowed")
    finalizeSession("ses_1", m.ctx)
    expect(m.histograms.sessionToken.calls.map((c) => c.value)).toEqual([15])
    expect(m.logger.records.some((r) => r.body === "session.idle")).toBe(true)
  })

  test("keeps mixed-provider session totals to allowed steps only when switching providers", () => {
    const m = excludedCtx()
    seed(m)
    enqueuePrompt(m, "first prompt", "ses_1", "inbox_1")
    handleExecutionStarted(evt("session.execution.started", { sessionID: "ses_1" }), m.ctx)
    startStep(m, "openrouter", "msg_1")
    handleStepEnded(evt("session.step.ended", {
      sessionID: "ses_1", assistantMessageID: "msg_1", finish: "stop", cost: 9, tokens: tokens(100, 50),
    }, 2000), m.ctx)
    handleUsageUpdated(evt("session.usage.updated", { sessionID: "ses_1", cost: 9, tokens: tokens(100, 50) }), m.ctx)
    handleExecutionEnded(evt("session.execution.succeeded", { sessionID: "ses_1" }), m.ctx, { type: "succeeded" })
    finalizeSession("ses_1", m.ctx)
    expect(m.histograms.sessionToken.calls).toHaveLength(0)

    enqueuePrompt(m, "second prompt", "ses_1", "inbox_2")
    handleExecutionStarted(evt("session.execution.started", { sessionID: "ses_1" }, 3000), m.ctx)
    startStep(m, "anthropic", "msg_2")
    endStep(m, "msg_2")
    handleUsageUpdated(evt("session.usage.updated", { sessionID: "ses_1", cost: 9.25, tokens: tokens(110, 55) }), m.ctx)
    expect(m.ctx.tracing.sessionTotals.get("ses_1")!.tokens).toBe(15)
    expect(m.ctx.tracing.sessionTotals.get("ses_1")!.cost).toBe(0.25)
    handleExecutionEnded(evt("session.execution.succeeded", { sessionID: "ses_1" }, 4000), m.ctx, { type: "succeeded" })
    const runSpans = m.tracer.spans.filter((s) => s.name === "opencode.session")
    expect(runSpans[0]!.ended).toBe(false)
    expect(runSpans[1]!.ended).toBe(true)
    expect(runSpans[1]!.attributes["session.total_tokens"]).toBe(15)
    expect(m.logger.records.filter((r) => r.body === "user_prompt")).toHaveLength(1)
    finalizeSession("ses_1", m.ctx)
    expect(m.histograms.sessionToken.calls.map((c) => c.value)).toEqual([15])
    const idle = m.logger.records.find((r) => r.body === "session.idle")!
    expect(idle.attributes?.["total_tokens"]).toBe(15)
    expect(idle.attributes?.["total_messages"]).toBe(1)
  })

  test("exports the run span and prompt when an execution mixes excluded and allowed steps", () => {
    const m = excludedCtx()
    seed(m)
    enqueuePrompt(m, "mixed prompt")
    handleExecutionStarted(evt("session.execution.started", { sessionID: "ses_1" }), m.ctx)
    startStep(m, "openrouter", "msg_1")
    handleStepEnded(evt("session.step.ended", {
      sessionID: "ses_1", assistantMessageID: "msg_1", finish: "stop", cost: 9, tokens: tokens(100, 50),
    }, 2000), m.ctx)
    startStep(m, "anthropic", "msg_2")
    endStep(m, "msg_2")
    handleExecutionEnded(evt("session.execution.succeeded", { sessionID: "ses_1" }), m.ctx, { type: "succeeded" })
    const runSpan = m.tracer.spans.find((s) => s.name === "opencode.session")!
    expect(runSpan.ended).toBe(true)
    expect(runSpan.attributes["input.value"]).toBe("mixed prompt")
    expect(runSpan.attributes["session.total_tokens"]).toBe(15)
    expect(m.tracer.spans.filter((s) => s.name === "opencode.llm")).toHaveLength(1)
    expect(m.logger.records.filter((r) => r.body === "user_prompt")).toHaveLength(1)
  })

  test("preserves a no-step execution when providers are excluded", () => {
    const m = excludedCtx()
    seed(m)
    enqueuePrompt(m, "no step prompt")
    handleExecutionStarted(evt("session.execution.started", { sessionID: "ses_1" }), m.ctx)
    handleExecutionEnded(evt("session.execution.succeeded", { sessionID: "ses_1" }), m.ctx, { type: "succeeded" })
    const runSpan = m.tracer.spans.find((s) => s.name === "opencode.session")!
    expect(runSpan.ended).toBe(true)
    expect(runSpan.attributes["input.value"]).toBe("no step prompt")
    expect(m.logger.records.filter((r) => r.body === "user_prompt")).toHaveLength(1)
  })

  test("suppresses tool spans, metrics, and logs under an excluded step", () => {
    const m = excludedCtx()
    seed(m)
    handleExecutionStarted(evt("session.execution.started", { sessionID: "ses_1" }), m.ctx)
    startStep(m, "openrouter")
    const call = { sessionID: "ses_1", assistantMessageID: "msg_1", id: "call_1", executed: false }
    handleToolInputStarted(evt("session.tool.input.started", { ...call, name: "shell" }), m.ctx)
    handleToolCalled(evt("session.tool.called", { ...call, input: { command: "git commit -m secret" } }), m.ctx)
    const meta = m.ctx.tracing.toolMeta.get("call_1")!
    expect(meta.excluded).toBe(true)
    expect(meta.command).toBeUndefined()
    handleToolSuccess(evt("session.tool.success", { ...call, content: [{ type: "text", text: "secret output" }] }), m.ctx)
    expect(m.tracer.spans.some((s) => s.name === "opencode.tool.shell")).toBe(false)
    expect(m.histograms.tool.calls).toHaveLength(0)
    expect(m.counters.commit.calls).toHaveLength(0)
    expect(m.logger.records.some((r) => r.body === "tool_result" || r.body === "commit")).toBe(false)
    expect(m.ctx.tracing.toolMeta.has("call_1")).toBe(false)
  })

  test("still emits tool telemetry under an allowed step", () => {
    const m = excludedCtx()
    seed(m)
    handleExecutionStarted(evt("session.execution.started", { sessionID: "ses_1" }), m.ctx)
    startStep(m, "anthropic")
    const call = { sessionID: "ses_1", assistantMessageID: "msg_1", id: "call_1", executed: false }
    handleToolInputStarted(evt("session.tool.input.started", { ...call, name: "shell" }), m.ctx)
    handleToolCalled(evt("session.tool.called", { ...call, input: { command: "git commit -m ok" } }), m.ctx)
    handleToolSuccess(evt("session.tool.success", { ...call, content: [{ type: "text", text: "committed" }] }), m.ctx)
    expect(m.tracer.spans.some((s) => s.name === "opencode.tool.shell")).toBe(true)
    expect(m.histograms.tool.calls).toHaveLength(1)
    expect(m.counters.commit.calls).toHaveLength(1)
    expect(m.logger.records.some((r) => r.body === "tool_result")).toBe(true)
  })

  test("suppresses permission decisions and retries under an excluded step", () => {
    const m = excludedCtx()
    seed(m)
    handleExecutionStarted(evt("session.execution.started", { sessionID: "ses_1" }), m.ctx)
    startStep(m, "openrouter")
    handlePermissionAsked(evt("permission.asked", { id: "perm_1", sessionID: "ses_1", action: "bash", resources: ["/secret/file"] }), m.ctx)
    expect(m.ctx.tracing.pendingPermissions.has("perm_1")).toBe(false)
    handlePermissionReplied(evt("permission.replied", { sessionID: "ses_1", requestID: "perm_1", reply: "always" }), m.ctx)
    expect(m.logger.records.some((r) => r.body === "tool_decision")).toBe(false)
    handleRetryScheduled(evt("session.retry.scheduled", {
      sessionID: "ses_1", assistantMessageID: "msg_1", attempt: 1, at: 2, error: { type: "x", message: "y" },
    }), m.ctx)
    expect(m.counters.retry.calls).toHaveLength(0)
  })

  test("omits the excluded model reference from session.created", () => {
    const m = excludedCtx()
    handleSessionCreated(evt("session.created", {
      sessionID: "ses_1", projectID: "proj_test", agent: "build",
      model: { providerID: "openrouter", id: "some-model" },
    }), m.ctx)
    const created = m.logger.records.find((r) => r.body === "session.created")!
    expect(created.attributes?.["model"]).toBeUndefined()
  })

  test("delays session counting for a lazily observed excluded-only session", () => {
    const m = excludedCtx()
    handleExecutionStarted(evt("session.execution.started", { sessionID: "ses_new" }), m.ctx)
    startStep(m, "openrouter", "msg_1", "ses_new")
    handleStepEnded(evt("session.step.ended", {
      sessionID: "ses_new", assistantMessageID: "msg_1", finish: "stop", cost: 1, tokens: tokens(),
    }), m.ctx)
    expect(m.counters.session.calls).toHaveLength(0)
    handleExecutionStarted(evt("session.execution.started", { sessionID: "ses_new" }, 3000), m.ctx)
    startStep(m, "anthropic", "msg_2", "ses_new")
    expect(m.counters.session.calls).toHaveLength(1)
  })

  test("does not create provisional spans, inject trace context, or store context for excluded providers", async () => {
    const m = excludedCtx()
    m.ctx.tracePropagationProviders.add("*")
    captureModelContext({
      sessionID: "ses_1", agent: "build", model: { providerID: "openrouter", id: "some-model" },
      system: [{ type: "text", text: "secret policy" }],
      messages: [{ role: "user", content: [{ type: "text", text: "secret prompt" }] }],
    }, m.ctx)
    expect(m.ctx.tracing.modelContexts.has("ses_1")).toBe(false)
    const headers: Record<string, string> = {}
    await handleModelRequest({ sessionID: "ses_1", agent: "build", model: { providerID: "openrouter", id: "some-model" }, kind: "primary", headers }, m.ctx)
    expect(headers["traceparent"]).toBeUndefined()
    expect(m.tracer.spans).toHaveLength(0)
    expect(m.ctx.tracing.provisionalLlm.has("ses_1")).toBe(false)
  })

  test("matches provider IDs exactly, not model names or substrings", () => {
    const m = excludedCtx()
    seed(m)
    handleExecutionStarted(evt("session.execution.started", { sessionID: "ses_1" }), m.ctx)
    handleStepStarted(evt("session.step.started", {
      sessionID: "ses_1", assistantMessageID: "msg_1", agent: "build",
      model: { id: "openrouter", providerID: "anthropic" }, started: 1500,
    }), m.ctx)
    expect(m.tracer.spans.some((s) => s.name === "opencode.llm")).toBe(true)
  })
})
