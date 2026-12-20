"use strict";
// Independent exhaustive weak-order reference, no numerical optimizer needed.
const assert = require("node:assert/strict");
const { Screen } = require("./engine.js");
const { test } = require("node:test");
function orders(m) {
  const masks = [];
  function insert(v, levels) {
    const j = v.length;
    if (j === m) {
      const y = [];
      for (let a = 0; a < m; a++)
        for (let b = 0; b < m; b++)
          if (a !== b && v[a] <= v[b]) y.push(a * m + b);
      masks.push(Int16Array.from(y));
      return;
    }
    for (let level = 0; level < levels; level++) insert([...v, level], levels);
    for (let level = 0; level <= levels; level++)
      insert([...v.map((s) => s + (s >= level)), level], levels + 1);
  }
  insert([0], 1);
  return masks;
}
function rng(seed) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
}
let seen = 0,
  abstain = 0,
  total = 0;
function compare(engine, m, rounds, seed, typ, alpha, wantAll = false) {
  const a = 1 / alpha,
    rand = rng(seed);
  let alive = engine;
  const z = new Screen(
    m,
    alpha,
    typ === 6 ? { nodes: 0 } : { nodes: 180, perLook: 1000 },
  );
  for (let i = 0; i < rounds; i++) {
    const e = Float64Array.from({ length: m * m }, (_, p) => {
      const j = Math.floor(p / m),
        k = p % m;
      if (j === k) return 0;
      const x = rand();
      switch (typ) {
        case 0:
          return Math.exp(8 * (x - 0.5) + (j - k) * 0.8) * a * 0.1;
        case 1:
          return x > 0.94 ? 10 * a : (rand() * a) / 2;
        case 2:
          return a * (x > 0.5 ? 1 + x : 1 - x) * (0.83 + (0.6 * i) / rounds);
        case 3:
          return x < 0.5 ? 0.00001 * a : Math.exp(3 * rand() - 1.9) * a;
        case 4:
          return j > k ? 0 : a * (0.3 + 6 * x);
        case 5:
          return x < 0.75 ? 0 : x < 0.9 ? a : 2 * a;
        default:
          return Math.exp(7 * x - 4) * a;
      }
    });
    alive = alive.filter((ys) => {
      let cost = -ys.length * a;
      for (const q of ys) cost += e[q];
      return cost < 0;
    });
    const ref = new Uint8Array(m * m).fill(1);
    for (const ys of alive) for (const q of ys) ref[q] = 0;
    for (let j = 0; j < m; j++) ref[m * j + j] = 0;
    const r = z.update(e);
    total++;
    if (r.failed) {
      assert.equal(alive.length, 0, JSON.stringify({ m, seed, typ, i }));
      break;
    }
    if (!alive.length) assert.ok(r.uncertain.some(Boolean));
    for (let q = 0; q < m * m; q++)
      if (q % (m + 1)) {
        seen++;
        if (r.uncertain[q]) {
          abstain++;
          assert.equal(r.dominance[q], 0);
          if (wantAll) throw Error("unexpected abstention");
        } else if (r.dominance[q] !== ref[q])
          assert.fail(
            JSON.stringify({
              m,
              seed,
              typ,
              i,
              q,
              truth: ref[q],
              ours: r.dominance[q],
            }),
          );
      }
  }
}
for (let m = 2; m <= 7; m++)
  test("exhaustive comparison against every weak ordering for M=" + m, () => {
    const order = orders(m);
    assert.equal(order.length, [0, 1, 3, 13, 75, 541, 4683, 47293][m]);
    const count = [0, 0, 310, 300, 280, 190, 52, 6][m];
    for (let kind = 0; kind < 7; kind++) {
      for (let k = 0; k < count; k++) {
        compare(
          order,
          m,
          5,
          1 + 1701 * k + 41 * kind,
          kind,
          [0.05, 0.1, 0.025, 0.0125, 0.2][k % 5],
          kind <= 4 && m < 6,
        );
      }
    }
  });
test("reject a bad input without adding history", () => {
  for (const m of [-1, 1, 41, NaN]) assert.throws(() => new Screen(m));
  const engine = new Screen(4);
  for (const x of [-5, NaN, Infinity]) {
    const v = new Float64Array(16);
    v[3] = x;
    assert.throws(() => engine.update(v));
  }
  assert.equal(engine.history.length, 0);
});
test("count checked with adversarial inputs", () => {
  console.log({ total, seen, abstain });
  assert.ok(seen > 50000);
});
