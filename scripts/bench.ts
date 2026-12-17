// Measures recall and speed against exact brute-force search.
//
//   npm run bench -- --n 20000 --dim 128

import { parseArgs } from "node:util";
import { Hnsw } from "../src/hnsw";

const { values } = parseArgs({
  options: {
    n: { type: "string", default: "20000" },
    dim: { type: "string", default: "128" },
    queries: { type: "string", default: "500" },
    M: { type: "string", default: "16" },
    "ef-construction": { type: "string", default: "200" },
  },
});
const n = Number(values.n), dim = Number(values.dim), queryCount = Number(values.queries);

// Clustered Gaussian data: embeddings cluster by topic, and clusters are what
// make graph search hard, so uniform noise would flatter the numbers.
let seed = 12345;
const rand = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
const gauss = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
const centres = Array.from({ length: 50 }, () => Array.from({ length: dim }, gauss));
const point = () => centres[Math.floor(rand() * centres.length)].map((c) => c + gauss() * 0.5);
const data = Array.from({ length: n }, point);
const queries = Array.from({ length: queryCount }, point);

const index = new Hnsw({ dim, metric: "cosine", M: Number(values.M), efConstruction: Number(values["ef-construction"]) });
let started = performance.now();
for (const v of data) index.add(v);
const buildSeconds = (performance.now() - started) / 1000;
const stats = index.stats();
console.log(`${n.toLocaleString()} vectors of ${dim} dimensions, built in ${buildSeconds.toFixed(1)}s ` +
  `(${Math.round(n / buildSeconds).toLocaleString()} inserts/s), ${stats.levels} levels, average degree ${stats.averageDegree.toFixed(1)}\n`);

const k = 10;
// Warm up the JIT so the first row is not penalised.
for (const q of queries.slice(0, 50)) index.search(q, k, { ef: 64 });
started = performance.now();
const truth = queries.map((q) => new Set(index.scan(q, k).map((h) => h.index)));
const scanMs = (performance.now() - started) / queryCount;

const rows = [`| Search | Recall@${k} | Latency (mean) | Queries/s |`, "| --- | --- | --- | --- |"];
rows.push(`| Brute force | 1.000 | ${scanMs.toFixed(2)} ms | ${Math.round(1000 / scanMs).toLocaleString()} |`);
for (const ef of [16, 32, 64, 128, 256]) {
  let found = 0;
  started = performance.now();
  const results = queries.map((q) => index.search(q, k, { ef }));
  const ms = (performance.now() - started) / queryCount;
  results.forEach((hits, i) => (found += hits.filter((h) => truth[i].has(h.index)).length));
  const recall = found / (queryCount * k);
  rows.push(`| HNSW, ef ${ef} | ${recall.toFixed(3)} | ${ms.toFixed(2)} ms | ${Math.round(1000 / ms).toLocaleString()} (${(scanMs / ms).toFixed(0)}x) |`);
}
console.log(rows.join("\n"));
