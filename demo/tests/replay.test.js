import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { deriveMetrics, spanTree, validateReplay } from "../src/lib/replay.js";

const replay = JSON.parse(
  readFileSync(new URL("../src/data/mg02_replay.json", import.meta.url), "utf8"),
);

test("replay bundle validates", () => {
  const result = validateReplay(replay);
  assert.equal(result.ok, true, result.errors.join("; "));
});

test("derived context and usage values match the saved run", () => {
  const metrics = deriveMetrics(replay);
  assert.equal(metrics.providerLocalDelta, 118691);
  assert.equal(metrics.contextRemaining, 104583);
  assert.equal(metrics.finalContextRemaining, 90889);
  assert.equal(metrics.answerTokens, 21);
  assert.equal(metrics.requiredElements, 2);
  assert.equal(metrics.matchedElements, 2);
  assert.equal(metrics.fractional, 1);
  assert.equal(metrics.usageTotalMatches, true);
  assert.ok(Math.abs(metrics.contextUsedPct - 0.97385425) < 1e-8);
  assert.ok(Math.abs(metrics.providerLocalRatio - 3895417 / 3776726) < 1e-12);
  assert.ok(Math.abs(metrics.reasoningShareOfOutput - 13673 / 13694) < 1e-12);
});

test("provider usage is internally consistent", () => {
  assert.equal(replay.usage.input_tokens + replay.usage.output_tokens, replay.usage.total_tokens);
  assert.equal(replay.usage.reasoning_tokens <= replay.usage.output_tokens, true);
});

test("trace spans form a parent-child tree", () => {
  const tree = spanTree(replay.samples.trace.spans);
  assert.equal(tree.length, replay.samples.trace.spans.length);
  assert.ok(tree.some((span) => span.depth === 0));
  assert.ok(tree.some((span) => span.depth > 0));
  const ids = new Set(tree.map((span) => span.span_id));
  for (const span of tree) {
    if (ids.has(span.parent_id) && span.parent_id !== span.span_id) {
      assert.ok(span.depth >= 1);
    }
  }
});

test("replay bundle contains no credentials or hidden reasoning", () => {
  const serialized = JSON.stringify(replay).toLowerCase();
  for (const forbidden of ["api_key", "apikey", "sk-", "password", "authorization", "chain_of_thought", "reasoning_content"]) {
    assert.equal(serialized.includes(forbidden), false, `found ${forbidden}`);
  }
});

test("invalid bundles are rejected", () => {
  const broken = structuredClone(replay);
  broken.usage.total_tokens += 1;
  broken.prompt.sha256 = "not-a-hash";
  const result = validateReplay(broken);
  assert.equal(result.ok, false);
  assert.ok(result.errors.some((error) => error.includes("total")));
  assert.ok(result.errors.some((error) => error.includes("sha256")));
});
