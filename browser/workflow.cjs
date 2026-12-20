"use strict";
const assert = require("node:assert/strict");
const { test } = require("node:test");
const input = require("./table.js"),
  study = require("./study.js"),
  samples = require("./presets.json");

test("quoted CSV, CRLF, scientific notation, optional ID, and plain-text labels", () => {
  const row = input.parse(
    '\uFEFFItem_ID,"col, one","<two>"""\r\n"x,y",5.0e-1,1\r\nz,0,.3',
  );
  assert.equal(row.n, 2);
  assert.deepEqual(row.names, ["col, one", '<two>"']);
  assert.deepEqual(Array.from(row.x), [0.5, 1, 0, 0.3]);
  assert.equal(input.parse("m1,m2\n.2,.1").names.length, 2);
});

test("reject incomplete, ambiguous, out-of-bounds, and oversized panels", () => {
  const cases = [
    "",
    "id,a,b",
    "a,b\n1,",
    "a,b\n,0",
    "a,b\n0",
    "a,a\n1,1",
    "id,a,b\n,1,0",
    "id,a,b\nkey,0,1\nkey,0,0",
    "a,b\n.1,2",
    "a,b\n.1,-.1",
    "a,b\n0,.1 0",
    "a,b\n1,NaN",
    "a,b\n0,Infinity",
    'a,"b\n0,1',
    'a,"b"oops\n0,1',
    "a,b\n0,0x1",
    "id,a\nonly,1",
    Array.from({ length: 41 }, (_, j) => "x" + j).join(",") + "\n1,1",
  ];
  for (const s of cases) assert.throws(() => input.parse(s), Error, s);
});

test("shuffled indices are a permutation, including across random-buffer refills", () => {
  for (const n of [1, 2, 997, 32769]) {
    const a = study.shuffled(n);
    assert.deepEqual(
      [...a.sort()],
      Array.from({ length: n }, (_, j) => j),
    );
  }
});

test("all ties stay open and one-row schedules work", () => {
  const x = input.parse("a,b,c\n0,0,0");
  const run = study.apply(x, (cb) =>
    study.fixed(x.x, 3, study.timePoints(1), null, cb),
  );
  assert.equal(run.history.length, 1);
  const r = run.history[0];
  assert.equal(r.open, 0);
  assert.equal(r.result.pairs + r.control.pairs, 0);
  assert.deepEqual([...r.result.hi], [3, 3, 3]);
  assert.deepEqual([...r.result.lo], [1, 1, 1]);
});

test("invalid schedules and rows do not generate reports", () => {
  const x = new Float64Array([0, 1, 1, 0]);
  for (const t of [[], [0], [1, 1], [2, 1], [3], [1.5]])
    assert.throws(() => study.fixed(x, 2, t, null, () => {}));
  for (const order of [[0], [2, 1], [0, 0], [0.5, 1]])
    assert.throws(() => study.fixed(x, 2, [1], order, () => {}));
  for (const value of [NaN, -1, Infinity, 1.1])
    assert.throws(() => study.fixed([1, value], 2, [1], null, () => {}));
});

test("replay order and physically reordered input give identical histories", () => {
  const x = input.parse(input.example()),
    m = x.names.length;
  const order = Array.from({ length: x.n }, (_, j) => x.n - j - 1);
  const other = Float64Array.from(
    x.x,
    (_, i) => x.x[order[Math.floor(i / m)] * m + (i % m)],
  );
  const run = (s, v) =>
    study.apply(x, (cb) =>
      study.fixed(s, m, study.timePoints(x.n, 100), v, cb),
    );
  assert.deepEqual(run(x.x, order), run(other, null));
});

for (const [key, preset] of Object.entries(samples))
  for (const reserve of [false, true]) {
    test(
      key + " " + (reserve ? "half reserve" : "default") + " top five",
      () => {
        const result = study.apply(preset, (cb) =>
          study.pairedCounts(preset, reserve, cb),
        );
        const { history } = result;
        const first = (name) =>
          history.find(
            (r) => [...r[name].hi].filter((x) => x <= 5).length === 5,
          )?.t ?? null;
        const expected =
          key === "mmlu" ? [4936473, 5973134] : [1730201, 1730201];
        assert.deepEqual(
          [first("result"), first("control")],
          reserve ? expected : [null, null],
        );
        assert.equal(history.length, 122);
        for (const [i, r] of history.entries()) {
          assert.equal(r.open, 0);
          assert.ok(r.shortcut.every((v, j) => v <= r.dominance[j]));
          if (i)
            assert.ok(
              history[i - 1].dominance.every((v, j) => v <= r.dominance[j]),
            );
        }
      },
    );
  }
