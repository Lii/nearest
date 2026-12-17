# nearest

[![CI](https://github.com/Lii/nearest/actions/workflows/ci.yml/badge.svg)](https://github.com/Lii/nearest/actions/workflows/ci.yml)

A vector database written from scratch in TypeScript: an HNSW index for fast approximate nearest-neighbour search, metadata filters, crash-safe persistence and an HTTP API. It is the piece of infrastructure behind semantic search, recommendations and retrieval-augmented generation (RAG), small enough to read in an evening, with no runtime dependencies.

```sh
curl -X PUT localhost:8484/collections/docs -d '{ "dim": 384, "metric": "cosine" }'

curl -X POST localhost:8484/collections/docs/points -d '{ "points": [
  { "id": "refund-policy", "vector": [0.12, -0.03, ...], "metadata": { "team": "support", "year": 2026 } }
] }'

curl -X POST localhost:8484/collections/docs/query -d '{
  "vector": [0.10, -0.01, ...], "k": 5, "filter": { "team": "support", "year": { "$gte": 2025 } }
}'
# { "matches": [{ "id": "refund-policy", "score": 0.93, "metadata": { ... } }], "tookMs": 0.21 }
```

Bring vectors from any embedding model; nearest stores and searches them.

## Performance

20,000 clustered vectors of 128 dimensions, 500 queries, cosine distance, `M = 16`, `efConstruction = 200`, on one 2.3 GHz Xeon core (`npm run bench`):

| Search | Recall@10 | Latency (mean) | Queries/s |
| --- | --- | --- | --- |
| Brute force | 1.000 | 4.18 ms | 239 |
| HNSW, ef 16 | 0.936 | 0.13 ms | 7,588 (32x) |
| HNSW, ef 32 | 0.990 | 0.16 ms | 6,376 (27x) |
| HNSW, ef 64 | 0.999 | 0.25 ms | 4,018 (17x) |
| HNSW, ef 128 | 1.000 | 0.41 ms | 2,454 (10x) |
| HNSW, ef 256 | 1.000 | 0.58 ms | 1,720 (7x) |

The index builds at about 1,300 inserts a second. `ef` is the dial between speed and recall, and can be set per query. The gap over brute force grows with the collection: brute force is linear in its size, a graph search roughly logarithmic.

## How it works

**HNSW** ([Malkov & Yashunin](https://arxiv.org/abs/1603.09320)) stores every vector as a node in a layered graph. Each node draws a random top layer, with higher layers exponentially rarer, and links to its nearest neighbours on each layer up to its top. A search enters at the top, walks greedily toward the query, drops a layer and repeats; on the bottom layer it keeps a beam of the `ef` best candidates. The sparse upper layers work like an express lane, so a query touches a few hundred nodes rather than all of them.

- **Neighbour selection uses the paper's heuristic.** A candidate is skipped if it is closer to an already chosen neighbour than to the new node, which spreads each node's links in different directions and keeps clusters connected to each other.
- **Deletes are tombstones.** A deleted node stays in the graph as a stepping stone, so the paths through it keep working, but it is never returned. When tombstones reach half the index, the collection rebuilds itself without them.
- **Filters never lose results.** The search walks through nodes that fail the filter but only returns ones that pass. If a selective filter leaves fewer than `k` matches, the beam widens and, as a last resort, falls back to an exact scan, so a filtered query never silently returns too few results.
- **The visited set is O(1) to reset.** Each search bumps a stamp instead of clearing an array, which matters when a query takes a quarter of a millisecond.
- **Cosine becomes a dot product.** Vectors are normalised once on the way in, so the hot loop is a plain multiply-add with four accumulators.

## Storage

Each collection is one binary file: a JSON header (ids, metadata, graph shape) followed by the raw float32 vectors and int32 links. Writes go to a temporary file, are flushed to disk with `fsync`, and then renamed over the old file, which the filesystem does atomically: a crash leaves either the old version or the new one, never a torn file. Changes are flushed at most once a second and on shutdown.

## API

| Method | Path | Body | Result |
| --- | --- | --- | --- |
| `PUT` | `/collections/:name` | `{ dim, metric?, M?, efConstruction? }` | Create a collection |
| `GET` | `/collections` | | Every collection with its stats |
| `GET` `DELETE` | `/collections/:name` | | Stats, or drop it |
| `POST` | `/collections/:name/points` | `{ points: [{ id, vector, metadata? }] }` | Insert or replace up to 1,000 points |
| `GET` `DELETE` | `/collections/:name/points/:id` | | Fetch or delete one point |
| `POST` | `/collections/:name/query` | `{ vector, k?, ef?, filter? }` | The `k` nearest matches |

Metrics are `cosine`, `dot` and `euclidean`. Filters combine conditions on metadata fields with `$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$in` and `$nin`; a plain value means `$eq`. Range operators only compare numbers with numbers and strings with strings.

Set `NEAREST_API_KEY` and every request except `/health` needs `Authorization: Bearer <key>`, checked in constant time. A whole batch of points is validated before any of it is written, so one bad vector cannot leave half an upsert behind, and every bad request gets a specific 4xx rather than a 500.

## Run it

```sh
npm install
npm start                 # http://localhost:8484, data in ./data
npm test
npm run bench -- --n 50000 --dim 256
```

| Variable | Default | Purpose |
| --- | --- | --- |
| `PORT` | `8484` | Port to listen on |
| `NEAREST_DATA` | `data` | Directory for collection files |
| `NEAREST_API_KEY` | unset | Require this bearer token |

## Layout

```
src/distance.ts    cosine, dot and euclidean distances
src/heap.ts        a binary heap on typed arrays
src/hnsw.ts        the index: insert, search, delete, filters, serialisation
src/collection.ts  ids, metadata, filters, upserts and compaction
src/store.ts       the file format and crash-safe writes
src/server.ts      the HTTP API
scripts/bench.ts   recall and speed against brute force
```

## Limits

One process holds every collection in memory, so the dataset has to fit in RAM, and writes are serialised. There is no replication or sharding. Those are the next problems a production system would solve; the index itself is the part this project is about.
