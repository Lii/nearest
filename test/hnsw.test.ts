import assert from "node:assert/strict";
import { test } from "node:test";
import { dot, normalize, score } from "../src/distance";
import { Heap } from "../src/heap";
import { Hnsw } from "../src/hnsw";

// Deterministic data: a few Gaussian clusters, which is closer to real
// embeddings than uniform noise and harder for a graph index.
function dataset(n: number, dim: number, seed = 1): number[][] {
  let s = seed;
  const rand = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
  const centres = Array.from({ length: 12 }, () => Array.from({ length: dim }, gauss));
  return Array.from({ length: n }, (_, i) => centres[i % centres.length].map((c) => c + gauss() * 0.6));
}

function recall(index: Hnsw, queries: number[][], k: number, ef: number): number {
  let found = 0;
  for (const q of queries) {
    const truth = new Set(index.scan(q, k).map((h) => h.index));
    found += index.search(q, k, { ef }).filter((h) => truth.has(h.index)).length;
  }
  return found / (queries.length * k);
}

test("the heap pops in order", () => {
  const min = new Heap("min", 2);
  const max = new Heap("max", 2);
  for (const [i, d] of [[1, 5], [2, 1], [3, 9], [4, 3], [5, 7]]) {
    min.push(i, d);
    max.push(i, d);
  }
  assert.deepEqual([min.pop(), min.pop(), min.pop()], [2, 4, 1]);
  assert.deepEqual([max.pop(), max.pop()], [3, 5]);
});

test("distances and scores", () => {
  const v = normalize(Float32Array.from([3, 4]));
  assert.ok(Math.abs(dot(v, v) - 1) < 1e-6);
  assert.equal(score("euclidean", 25), 5);
  assert.equal(score("cosine", 0.25), 0.75);
  assert.throws(() => normalize(new Float32Array(3)), /zero vector/);
});

test("finds the true nearest neighbours almost every time", () => {
  const data = dataset(3000, 32);
  const index = new Hnsw({ dim: 32, metric: "cosine", M: 16, efConstruction: 200 });
  for (const v of data) index.add(v);
  const queries = dataset(50, 32, 99);
  const r = recall(index, queries, 10, 128);
  assert.ok(r >= 0.95, `recall@10 was ${r}`);
  assert.ok(index.stats().levels > 1, "a real hierarchy is built");
});

test("an exact match comes back first, for every metric", () => {
  for (const metric of ["cosine", "dot", "euclidean"] as const) {
    const data = dataset(500, 8, 3);
    const index = new Hnsw({ dim: 8, metric });
    for (const v of data) index.add(v);
    const [best] = index.search(data[123], 1, { ef: 100 });
    if (metric === "dot") assert.deepEqual(best.index, index.scan(data[123], 1)[0].index);
    else assert.equal(best.index, 123);
  }
});

test("deleted nodes are never returned but still route searches", () => {
  const data = dataset(800, 16, 5);
  const index = new Hnsw({ dim: 16 });
  for (const v of data) index.add(v);
  for (let i = 0; i < 800; i += 2) index.remove(i);
  assert.equal(index.size, 400);
  const hits = index.search(data[10], 20);
  assert.equal(hits.length, 20);
  assert.ok(hits.every((h) => h.index % 2 === 1));
  assert.equal(index.remove(10), false, "already deleted");
});

test("filters return only matching nodes, even when very selective", () => {
  const data = dataset(1000, 16, 6);
  const index = new Hnsw({ dim: 16 });
  for (const v of data) index.add(v);
  const rare = (i: number) => i % 97 === 0; // 11 of 1000
  const hits = index.search(data[0], 5, { filter: rare });
  assert.equal(hits.length, 5);
  assert.ok(hits.every((h) => rare(h.index)));
  assert.deepEqual(hits.map((h) => h.index), index.scan(data[0], 5, rare).map((h) => h.index));
});

test("rejects vectors of the wrong size or with bad values", () => {
  const index = new Hnsw({ dim: 3 });
  assert.throws(() => index.add([1, 2]), /expected 3 dimensions/);
  assert.throws(() => index.add([1, NaN, 2]), /finite/);
  assert.deepEqual(index.search([1, 2, 3], 5), []);
});

test("a serialised index answers exactly like the original", () => {
  const data = dataset(600, 12, 8);
  const index = new Hnsw({ dim: 12, metric: "euclidean", M: 8 });
  for (const v of data) index.add(v);
  index.remove(42);
  const copy = Hnsw.fromJSON(index.toJSON());
  for (const q of dataset(10, 12, 9)) assert.deepEqual(copy.search(q, 5), index.search(q, 5));
  // And it keeps growing the same way.
  assert.equal(copy.add(data[0]), index.add(data[0]));
});
