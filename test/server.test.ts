import assert from "node:assert/strict";
import type { AddressInfo } from "node:net";
import { after, before, test } from "node:test";
import { createApp } from "../src/server";
import { Database } from "../src/store";

const server = createApp(new Database(), { apiKey: "secret" });
let base = "";

before(async () => {
  await new Promise<void>((resolve) => server.listen(0, resolve));
  base = `http://localhost:${(server.address() as AddressInfo).port}`;
});
after(() => server.close());

async function call(method: string, path: string, body?: unknown, key = "secret") {
  const response = await fetch(base + path, {
    method,
    headers: { authorization: `Bearer ${key}`, "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  return { status: response.status, data: (await response.json()) as Record<string, any> };
}

test("a full round trip: create, upsert, query with a filter, fetch, delete", async () => {
  assert.equal((await call("PUT", "/collections/docs", { dim: 4 })).status, 201);
  const points = [
    { id: "a", vector: [1, 0, 0, 0], metadata: { lang: "en" } },
    { id: "b", vector: [0.9, 0.1, 0, 0], metadata: { lang: "fr" } },
    { id: "c", vector: [0, 0, 1, 0], metadata: { lang: "en" } },
  ];
  assert.deepEqual((await call("POST", "/collections/docs/points", { points })).data, { upserted: 3, count: 3 });

  const all = await call("POST", "/collections/docs/query", { vector: [1, 0, 0, 0], k: 2 });
  assert.deepEqual(all.data.matches.map((m: { id: string }) => m.id), ["a", "b"]);
  assert.equal(typeof all.data.tookMs, "number");

  const french = await call("POST", "/collections/docs/query", { vector: [1, 0, 0, 0], k: 2, filter: { lang: "fr" } });
  assert.deepEqual(french.data.matches.map((m: { id: string }) => m.id), ["b"]);

  assert.deepEqual((await call("GET", "/collections/docs/points/c")).data.metadata, { lang: "en" });
  assert.equal((await call("DELETE", "/collections/docs/points/c")).status, 200);
  assert.equal((await call("GET", "/collections/docs/points/c")).status, 404);
  assert.equal((await call("GET", "/collections")).data.collections[0].count, 2);
});

test("every request needs the API key, except the health check", async () => {
  assert.equal((await call("GET", "/collections", undefined, "wrong")).status, 401);
  assert.equal((await fetch(`${base}/health`)).status, 200);
});

test("bad input gets a clear 4xx, never a 500", async () => {
  await call("PUT", "/collections/strict", { dim: 2 });
  const cases: [string, string, unknown, number, RegExp][] = [
    ["PUT", "/collections/strict", { dim: 2 }, 409, /already exists/],
    ["PUT", "/collections/x", { dim: 0 }, 400, /dim/],
    ["PUT", "/collections/y", { dim: 2, metric: "manhattan" }, 400, /metric/],
    ["POST", "/collections/strict/points", { points: [] }, 400, /points/],
    ["POST", "/collections/strict/points", { points: [{ id: "p", vector: [1, 2, 3] }] }, 400, /dimensions/],
    ["POST", "/collections/strict/points", { points: [{ id: 7, vector: [1, 2] }] }, 400, /id/],
    ["POST", "/collections/strict/query", { vector: [1] }, 400, /dimensions/],
    ["POST", "/collections/strict/query", { vector: [1, 1], filter: { a: { $bad: 1 } } }, 400, /unknown operator/],
    ["POST", "/collections/strict/query", { vector: [1, 1], k: 0 }, 400, /k must/],
    ["POST", "/collections/missing/query", { vector: [1, 1] }, 404, /no collection/],
    ["PATCH", "/collections/strict", {}, 405, /not allowed/],
  ];
  for (const [method, path, body, status, message] of cases) {
    const reply = await call(method, path, body);
    assert.equal(reply.status, status, `${method} ${path}`);
    assert.match(reply.data.error, message);
  }
  const raw = await fetch(`${base}/collections/strict/query`, { method: "POST", headers: { authorization: "Bearer secret" }, body: "{" });
  assert.equal(raw.status, 400);
});
