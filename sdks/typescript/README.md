# `@openie/jouledb` (`v0.33.0`)

Official zero-dependency TypeScript / JavaScript / Deno / Bun / Edge SDK for **[JouleDB v0.33.0](https://jouledb.org)**.

```js
import { connect } from "@openie/jouledb";

const db = connect("http://127.0.0.1:8080");
const res = await db.query("SELECT region, SUM(revenue) FROM sales GROUP BY region");
console.log(res.rows, res.energy_joules);

await db.ingestScholarTvSeam({ film_id: "tv-wai1", cut: "90s", quote: "Accessible science TV." });
const dist = await db.distinguishScholar("ambient superconductivity flux pinning");
const verified = await db.verifyDistinctionReceipt(dist.cose_envelope.cose_sign1_hex);
const status = await db.scholarStatus();
await db.checkpointScholar();
```
