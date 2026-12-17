import { createApp } from "./server";
import { Database } from "./store";

const port = Number(process.env.PORT ?? 8484);
const db = new Database(process.env.NEAREST_DATA ?? "data");
const server = createApp(db, { apiKey: process.env.NEAREST_API_KEY || undefined });

// Changes are written in the background at most once a second, and on shutdown.
const timer = setInterval(() => {
  if (db.pending) db.flush();
}, 1000);

function shutdown(): void {
  clearInterval(timer);
  server.close();
  db.flush();
  process.exit(0);
}
process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);

server.listen(port, () => {
  console.log(`nearest is listening on http://localhost:${port} with ${db.list().length} collection(s)`);
});
