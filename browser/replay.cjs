"use strict";
// node >=20. Compare every decision starting with raw reordered scores.
// Wire format from streams.py. The current implementation expects a little-endian platform.
const study = require("./study.js"),
  fs = require("node:fs");
if (require("node:os").endianness() !== "LE")
  throw Error("little-endian system required");
function read(n) {
  const data = Buffer.alloc(n);
  let done = 0;
  while (done < n) {
    const c = fs.readSync(0, data, done, n - done);
    if (c === 0) {
      if (done) throw Error("truncated");
      return null;
    }
    done += c;
  }
  return data;
}
const totals = {
  streams: 0,
  reports: 0,
  decisions: 0,
  abstentions: 0,
  errors: 0,
  shortcut_errors: 0,
  additional: 0,
};
const tags = new Set();
console.log(
  "tag,items,models,reports,decisions,abstentions,errors,shortcut_errors,additional,nodes",
);
for (;;) {
  const h = read(64);
  if (!h) break;
  const sz = h.readUInt32LE(0),
    n = h.readUInt32LE(4),
    m = h.readUInt32LE(8),
    reports = h.readUInt32LE(12);
  const tag = h.toString("ascii", 16).replace(/\0/g, "");
  if (
    !/^[a-z0-9_]+$/.test(tag) ||
    tags.has(tag) ||
    m !== 20 ||
    n > 50000 ||
    reports > 5000
  )
    throw Error("unexpected input header");
  tags.add(tag);
  const offset = 4 * reports,
    size = n * m * 8,
    N = m * m;
  if (sz !== offset + size + 2 * N * reports)
    throw Error("inconsistent dimensions");
  const b = read(sz);
  if (!b) throw Error("truncated");
  const times = new Int32Array(b.buffer, b.byteOffset, reports);
  const data = new Float64Array(
    b.buffer.slice(b.byteOffset + offset, b.byteOffset + offset + size),
  );
  const ref = b.subarray(offset + size, offset + size + N * reports),
    short = b.subarray(offset + size + N * reports);
  let abstentions = 0,
    additional = 0,
    errors = 0,
    shortcut_errors = 0;
  const run = study.apply({ names: Array(m) }, (cb) =>
    study.fixed(data, m, times, null, cb),
  );
  if (run.history.length !== reports) throw Error("report count " + tag);
  for (const [ix, r] of run.history.entries()) {
    for (let j = 0; j < N; j++) {
      const idx = ix * N + j;
      abstentions += r.uncertain[j];
      if (r.shortcut[j] !== short[idx]) shortcut_errors++;
      if (r.dominance[j] && !r.shortcut[j]) additional++;
      if (r.dominance[j] !== ref[idx]) errors++;
    }
  }
  const fields = {
    reports,
    decisions: m * (m - 1) * reports,
    abstentions,
    errors,
    shortcut_errors,
    additional,
  };
  totals.streams++;
  for (const [k, v] of Object.entries(fields)) totals[k] += v;
  console.log([tag, n, m, ...Object.values(fields), run.nodes].join(","));
}
console.error(JSON.stringify(totals));
if (
  totals.streams !== 600 ||
  totals.decisions !== 24016000 ||
  totals.reports !== 63200 ||
  totals.errors ||
  totals.abstentions ||
  totals.shortcut_errors
)
  process.exitCode = 1;
