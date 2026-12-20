/* RankCS Accel | Matrices in this file are flat and row-major. */
function createStudy(api) {
  "use strict";
  const F64 = Float64Array,
    U8 = Uint8Array;
  const grid = [0.03, 0.06, 0.12, 0.25, 0.5],
    fine = [1 / 64, 1 / 128, 1 / 256, 1 / 512, 1 / 1024, 1 / 2048, 1 / 4096];
  const all = (k) => Array.from({ length: k }, (_, i) => i);
  function timePoints(n, count = 50) {
    const k = Math.min(n, count);
    return all(k).map((i) => Math.ceil(((i + 1) * n) / k));
  }
  function shuffled(n) {
    // Rejection sampling avoids bias when the number of choices does not divide 2^32.
    let words = new Uint32Array(4096),
      pos = words.length;
    function random(k) {
      const limit = Math.floor(0x100000000 / k) * k;
      for (;;) {
        if (pos === words.length) {
          crypto.getRandomValues(words);
          pos = 0;
        }
        const r = words[pos++];
        if (r < limit) return r % k;
      }
    }
    const ids = Uint32Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i >= 1; i--) {
      const j = random(i + 1),
        tmp = ids[i];
      ids[i] = ids[j];
      ids[j] = tmp;
    }
    return ids;
  }
  // Fixed population sampled uniformly without replacement. This stores the
  // five log accounts separately. The real-valued mixture equals the reference
  // wealth. The floating point order differs from its online update.
  function fixed(x, m, times, order, consume, alpha = 0.05) {
    const n = x.length / m;
    if (
      !Number.isInteger(n) ||
      n < 1 ||
      !Number.isInteger(m) ||
      m < 2 ||
      m > 40 ||
      !times.length ||
      times[times.length - 1] > n ||
      times.some(
        (t, i) => !Number.isInteger(t) || t < 1 || (i && t <= times[i - 1]),
      )
    )
      throw new Error("Invalid fixed score table or schedule.");
    if (
      order &&
      (order.length !== n ||
        new Set(order).size !== n ||
        order.some((i) => !Number.isInteger(i) || i < 0 || i >= n))
    )
      throw new Error("Invalid item permutation.");
    const cap = Math.exp(Math.log((m * (m - 1)) / alpha) + 1e-9),
      limit = Math.log(cap * 5);
    const sums = new F64(m * m),
      totals = new F64(m);
    const logs = new F64(5 * m * m);
    let at = 0;
    for (let t = 0; t < times[times.length - 1]; t++) {
      const off = (order ? order[t] : t) * m,
        left = n - t;
      for (let j = 0; j < m; j++) {
        const a = x[off + j];
        if (!Number.isFinite(a) || a < 0 || a > 1)
          throw new RangeError(
            "Expected a complete table of scores in [0, 1].",
          );
        totals[j] += a;
        for (let k = 0; k < m; k++)
          if (j !== k) {
            const q = j * m + k,
              l = 5 * q;
            const z = a - x[off + k],
              b = Math.min(1, Math.max(-0.99, -sums[q] / left));
            const y = (z - b) / (1 + b);
            sums[q] += z;
            logs[l] += Math.log1p(0.03 * y);
            logs[l + 1] += Math.log1p(0.06 * y);
            logs[l + 2] += Math.log1p(0.12 * y);
            logs[l + 3] += Math.log1p(0.25 * y);
            logs[l + 4] += Math.log1p(0.5 * y);
          }
      }
      if (t + 1 !== times[at]) continue;
      const values = new F64(m * m);
      for (let j = 0; j < m; j++)
        for (let k = 0; k < m; k++)
          if (j !== k) {
            const q = j * m + k;
            let total = 0;
            for (let u = 0; u < 5; u++) {
              const log = logs[5 * q + u];
              if (log >= limit) {
                total = 5 * cap;
                break;
              }
              total += Math.exp(log);
            }
            values[q] = Math.min(total / 5, cap);
          }
      if (
        consume(
          values,
          totals.map((v) => v / (t + 1)),
          t + 1,
          at++,
        ) === false
      )
        return;
    }
  }
  function pairedCounts(preset, reserve, consume, alpha = 0.05) {
    const m = preset.names.length;
    const cap = Math.exp(Math.log((m * (m - 1)) / alpha) + 1e-9);
    const bets = reserve ? [...grid, ...fine] : grid;
    const gain = bets.map((x) => Math.log1p(x)),
      loss = bets.map((x) => Math.log1p(-x));
    function update(a, b) {
      let total = 0;
      for (let j = 0; j < bets.length; j++) {
        const w = reserve ? (j < 5 ? 1 / 10 : 1 / 14) : 0.2;
        total += w * Math.exp(Math.min(40, a * gain[j] + b * loss[j]));
      }
      return Math.min(total, cap);
    }
    for (let r = 0; r < preset.counts.length; r++) {
      const row = preset.counts[r],
        t = row[0],
        values = new F64(m * m);
      const scores = F64.from(row.slice(1, m + 1), (v) => v / t);
      let p = 1 + m;
      for (let j = 0; j < m; j++)
        for (let k = j + 1; k < m; k++) {
          const a = row[p++],
            b = a + row[k + 1] - row[j + 1];
          if (a < 0 || b < 0 || a + b > t)
            throw new Error("Invalid archived counts.");
          values[j * m + k] = update(a, b);
          values[k * m + j] = update(b, a);
        }
      if (consume(values, scores, t, r) === false) return;
    }
  }
  function close(d, m) {
    for (let k = 0; k < m; k++)
      for (let j = 0; j < m; j++)
        if (d[j * m + k])
          for (let b = 0; b < m; b++) d[j * m + b] |= d[k * m + b];
    return d;
  }
  function pool(d, v, m, alpha) {
    const target = (m * (m - 1)) / alpha;
    for (let a = 0; a < m; a++)
      for (let b = 0; b < m; b++) {
        if (a === b || d[a * m + b]) continue;
        let cost = v[a * m + b];
        for (let j = 0; j < m; j++)
          cost += Math.min(v[a * m + j], v[j * m + b]);
        if (cost >= target) d[a * m + b] = 1;
      }
    return close(d, m).slice();
  }
  function ranges(d, m) {
    const lo = new Int16Array(m).fill(1),
      hi = new Int16Array(m).fill(m);
    let pairs = 0;
    for (let i = 0; i < m; i++)
      for (let j = 0; j < m; j++)
        if (d[i * m + j]) {
          if (i === j)
            throw new Error(
              "No consistent order remains. Discard this ranking.",
            );
          lo[j]++;
          hi[i]--;
          pairs++;
        }
    return { lo, hi, pairs };
  }
  function apply(params, feed, report = () => {}) {
    const m = params.names.length,
      alpha = 0.05,
      engine = new api.Screen(m, alpha, params.budget);
    const history = [],
      pooled = new U8(m * m);
    function consume(wealth, scores, t, step) {
      const { dominance, uncertain, failed } = engine.update(wealth);
      if (failed)
        throw new Error("No consistent order remains. Discard this ranking.");
      const shortcut = pool(pooled, wealth, m, alpha);
      const result = ranges(dominance, m),
        control = ranges(shortcut, m);
      const open = uncertain.reduce((s, v) => s + v, 0);
      history.push({
        t,
        scores,
        result,
        control,
        open,
        dominance,
        shortcut,
        uncertain,
      });
      if (step % 5 === 0) report(step, t);
    }
    feed(consume);
    return { history, queries: engine.searched, nodes: engine.totalNodes };
  }
  return { timePoints, shuffled, fixed, pairedCounts, pool, ranges, apply };
}
if (typeof module !== "undefined" && module.exports)
  module.exports = createStudy(require("./engine.js"));
