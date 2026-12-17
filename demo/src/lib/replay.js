const CONTEXT_LIMIT = 4_000_000;
const FORBIDDEN_KEYS = new Set([
  "api_key",
  "apikey",
  "secret",
  "password",
  "authorization",
  "chain_of_thought",
  "reasoning_content",
]);

export function validateReplay(replay) {
  const errors = [];
  if (!replay || typeof replay !== "object") return { ok: false, errors: ["replay is not an object"] };
  for (const path of ["case", "run", "usage", "prompt", "telemetry", "samples", "evaluation"]) {
    if (!(path in replay)) errors.push(`missing ${path}`);
  }
  if (errors.length) return { ok: false, errors };

  if (!/^[0-9a-f]{64}$/.test(replay.prompt.sha256)) errors.push("prompt sha256 is not 64 hex characters");
  if (replay.prompt.bytes <= 0) errors.push("prompt bytes must be positive");
  if (replay.prompt.local_full_prompt_tokens <= 0) errors.push("local token estimate must be positive");
  const usage = replay.usage;
  if (usage.input_tokens + usage.output_tokens !== usage.total_tokens) {
    errors.push("usage total does not equal input + output");
  }
  if (usage.reasoning_tokens > usage.output_tokens) errors.push("reasoning tokens exceed output tokens");
  for (const value of [replay.case.score, replay.evaluation.strict_exact, replay.evaluation.mean_fractional, replay.evaluation.at_least_one]) {
    if (typeof value !== "number" || value < 0 || value > 1) errors.push(`score out of range: ${value}`);
  }
  if (replay.evaluation.matched_elements > replay.evaluation.required_elements.length) {
    errors.push("matched elements exceed required elements");
  }
  if (!replay.run.response_id || !replay.run.response_status) errors.push("missing response identity/status");
  if (replay.telemetry.log_records <= 0 || replay.telemetry.metric_records <= 0) errors.push("telemetry counts must be positive");

  const walk = (value, path) => {
    if (Array.isArray(value)) {
      value.forEach((item, index) => walk(item, `${path}[${index}]`));
    } else if (value && typeof value === "object") {
      for (const [key, child] of Object.entries(value)) {
        if (FORBIDDEN_KEYS.has(key.toLowerCase())) errors.push(`forbidden field ${path}.${key}`);
        walk(child, `${path}.${key}`);
      }
    }
  };
  walk(replay, "replay");
  return { ok: errors.length === 0, errors };
}

export function deriveMetrics(replay) {
  const usage = replay.usage;
  const provider = usage.input_tokens;
  const local = replay.prompt.local_full_prompt_tokens;
  const required = replay.evaluation.required_elements.length;
  const matched = replay.evaluation.matched_elements;
  return {
    contextLimit: CONTEXT_LIMIT,
    contextUsedPct: provider / CONTEXT_LIMIT,
    contextRemaining: CONTEXT_LIMIT - provider,
    finalContextRemaining: CONTEXT_LIMIT - usage.total_tokens,
    providerLocalDelta: provider - local,
    providerLocalRatio: provider / local,
    usageTotalMatches: usage.input_tokens + usage.output_tokens === usage.total_tokens,
    reasoningShareOfOutput: usage.reasoning_tokens / usage.output_tokens,
    answerTokens: usage.output_tokens - usage.reasoning_tokens,
    requiredElements: required,
    matchedElements: matched,
    fractional: required ? matched / required : 0,
    durationSeconds: replay.run.duration_seconds,
  };
}

export function spanTree(spans) {
  const ids = new Set(spans.map((span) => span.span_id));
  const children = new Map();
  for (const span of spans) {
    const parent = ids.has(span.parent_id) && span.parent_id !== span.span_id
      ? span.parent_id
      : "__root__";
    if (!children.has(parent)) children.set(parent, []);
    children.get(parent).push(span);
  }
  const ordered = [];
  const seen = new Set();
  const walk = (parent, depth) => {
    for (const span of children.get(parent) || []) {
      if (seen.has(span.span_id)) continue;
      seen.add(span.span_id);
      ordered.push({ ...span, depth });
      walk(span.span_id, depth + 1);
    }
  };
  walk("__root__", 0);
  for (const span of spans) {
    if (!seen.has(span.span_id)) {
      ordered.push({ ...span, depth: 0 });
      walk(span.span_id, 1);
    }
  }
  return ordered;
}
