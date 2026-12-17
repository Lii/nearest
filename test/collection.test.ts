import assert from "node:assert/strict";
import { mkdtempSync, readdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { Collection, compileFilter } from "../src/collection";
import { Database, decode, encode } from "../src/store";

const books = () => {
  const c = new Collection("books", { dim: 3, metric: "cosine" });
  c.upsert([
    { id: "dune", vector: [1, 0, 0], metadata: { genre: "sci-fi", year: 1965 } },
    { id: "neuromancer", vector: [0.9, 0.1, 0], metadata: { genre: "sci-fi", year: 1984 } },
    { id: "emma", vector: [0, 1, 0], metadata: { genre: "classic", year: 1815 } },
    { id: "hobbit", vector: [0.2, 0.2, 1], metadata: { genre: "fantasy", year: 1937 } },
  ]);
  return c;
};

test("filters support equality, ranges and sets", () => {
  const m = { genre: "sci-fi", year: 1984, tags: "x" };
  assert.equal(compileFilter({ genre: "sci-fi" })(m), true);
  assert.equal(compileFilter({ year: { $gte: 1980, $lt: 1990 } })(m), true);
  assert.equal(compileFilter({ year: { $gt: 1984 } })(m), false);
  assert.equal(compileFilter({ genre: { $in: ["fantasy", "sci-fi"] } })(m), true);
  assert.equal(compileFilter({ genre: { $nin: ["sci-fi"] } })(m), false);
  assert.equal(compileFilter({ year: { $gt: "1900" } })(m), false, "no comparing numbers with strings");
  assert.equal(compileFilter({ missing: { $ne: 1 } })(null), true);
  assert.throws(() => compileFilter({ year: { $regex: "x" } }), /unknown operator/);
  assert.throws(() => compileFilter({ year: { $in: 3 } }), /needs an array/);
});

test("queries rank by similarity and respect filters", () => {
  const c = books();
  assert.deepEqual(c.query([1, 0, 0], 2).map((m) => m.id), ["dune", "neuromancer"]);
  const old = c.query([1, 0, 0], 2, { filter: { year: { $lt: 1950 } } });
  assert.deepEqual(old.map((m) => m.id), ["hobbit", "emma"]);
  assert.ok(Math.abs(c.query([1, 0, 0], 1)[0].score - 1) < 1e-6);
});

test("upsert replaces a point, delete removes it", () => {
  const c = books();
  c.upsert([{ id: "emma", vector: [1, 0, 0.01], metadata: { genre: "classic", year: 1815 } }]);
  assert.equal(c.count, 4);
  assert.equal(c.query([1, 0, 0], 4).filter((m) => m.id === "emma").length, 1, "no duplicate of the old version");
  assert.equal(c.delete("dune"), true);
  assert.equal(c.delete("dune"), false);
  assert.equal(c.get("dune"), null);
  assert.equal(c.count, 3);
});

test("a bad point rejects the whole batch", () => {
  const c = books();
  assert.throws(() => c.upsert([{ id: "ok", vector: [1, 1, 1] }, { id: "bad", vector: [1, 1] }]), /expected 3 dimensions/);
  assert.equal(c.get("ok"), null);
  assert.throws(() => c.upsert([{ id: "zero", vector: [0, 0, 0] }]), /zero vector/);
});

test("compaction drops tombstones and keeps every live point", () => {
  const c = new Collection("churn", { dim: 4 });
  for (let round = 0; round < 5; round++) {
    c.upsert(Array.from({ length: 60 }, (_, i) => ({ id: `p${i}`, vector: [i + 1, round + 1, 1, i % 3], metadata: { round } })));
  }
  assert.equal(c.count, 60);
  assert.ok(c.stats().index.nodes < 300, "rebuilt instead of growing forever");
  assert.ok(c.query([10, 5, 1, 0], 60).every((m) => (m.metadata as { round: number }).round === 4));
});

test("collections survive encoding byte for byte", () => {
  const c = books();
  c.delete("emma");
  const copy = decode(encode(c));
  assert.deepEqual(copy.stats(), c.stats());
  assert.deepEqual(copy.query([0, 1, 0], 3), c.query([0, 1, 0], 3));
  assert.throws(() => decode(encode(c).subarray(0, 40)), /truncated/);
});

test("the database persists collections and reloads them", () => {
  const dir = mkdtempSync(join(tmpdir(), "nearest-"));
  try {
    const db = new Database(dir);
    db.create("books", { dim: 3 }).upsert([{ id: "a", vector: [1, 2, 3] }]);
    db.touch("books");
    assert.equal(db.flush(), 1);
    assert.deepEqual(readdirSync(dir), ["books.nrst"], "no temporary files left behind");
    const reopened = new Database(dir);
    assert.deepEqual(reopened.get("books").get("a")?.metadata, null);
    assert.throws(() => reopened.create("books", { dim: 3 }), /already exists/);
    assert.throws(() => reopened.create("../escape", { dim: 3 }), /collection names/);
    reopened.drop("books");
    assert.deepEqual(readdirSync(dir), []);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
