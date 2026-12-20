/*
 * Browser screening for the uniform RankCS test. MIT, see LICENSE and NOTICE.
 * Original statistical method: H. Khosravi and X. Huo, arXiv:2609.32211.
 * Project direction: Jitendra Prajapati. Algorithm implementation: OpenAI Codex.
 * Arrays are row-major. Decisions compare the supplied binary64 wealths.
 */
function createRankCS() {
  "use strict";
  const U8 = Uint8Array,
    F64 = Float64Array;
  const all = (n) => Array.from({ length: n }, (_, i) => i);
  const unknown = Symbol("incomplete");
  function close(d, m) {
    for (let k = 0; k < m; k++) {
      const at = k * m;
      for (let i = 0; i < m; i++) {
        const row = i * m;
        if (!d[row + k]) continue;
        for (let j = 0; j < m; j++) d[row + j] |= d[at + j];
      }
    }
    for (let i = 0; i < m; i++) if (d[i * m + i]) return false;
    return true;
  }
  function subtract(d, m) {
    const out = new F64(m);
    for (let a = 0; a < m; a++)
      for (let b = 0; b < m; b++) out[a] += d[a * m + b] - d[b * m + a];
    return out;
  }

  // For each candidate j <= k, lower-bound the cost of all compatible orders,
  // simultaneously accounting for forced strict comparisons and possible ties.
  function screen(c, d, covered, m, h, tol) {
    const delta = new F64(m * m),
      rows = new F64(m * m),
      cols = new F64(m * m);
    const lower = all(m).map((j) => [j]),
      upper = all(m).map((j) => [j]);
    let base = 0;
    for (let a = 0; a < m; a++) {
      for (let b = 0; b < a; b++) {
        const i = a * m + b,
          r = b * m + a;
        if (d[i] || d[r]) {
          base += d[i] ? c[r] : c[i];
          const big = d[i] ? a : b,
            small = d[i] ? b : a;
          lower[big].push(small);
          upper[small].push(big);
        } else {
          const v = Math.min(c[i], c[r], c[i] + c[r]);
          base += v;
          delta[i] = c[i] - v;
          delta[r] = c[r] - v;
        }
      }
    }
    for (let j = 0; j < m; j++)
      for (let b = 0; b < m; b++) {
        for (const a of lower[j]) rows[j * m + b] += delta[a * m + b];
        for (const a of upper[j]) cols[b * m + j] += delta[b * m + a];
      }
    // Defer all updates to the end of the pass. The cones use the old closure.
    const add = [];
    const cap = (m * (m - 1) - 1) * h;
    for (let j = 0; j < m; j++)
      for (let k = 0; k < m; k++) {
        const q = j * m + k;
        if (j === k || d[q] || covered[q]) continue;
        if (c[q] >= cap) {
          add.push(q);
          continue;
        }
        let common = base;
        for (const b of upper[k]) common += rows[j * m + b];
        let strict = common,
          tied = common + c[k * m + j];
        for (let r = 0; r < m; r++) {
          if (r === j || r === k || d[j * m + r] || d[r * m + k]) continue;
          const x = rows[j * m + r],
            y = cols[r * m + k];
          const apart = Math.min(x, y);
          strict += apart;
          tied +=
            d[r * m + j] || d[k * m + r]
              ? apart
              : Math.min(apart, x + y + c[r * m + j] + c[k * m + r]);
        }
        if (strict > tol && (d[k * m + j] || tied > tol)) add.push(q);
      }
    for (const i of add) d[i] = 1;
    return add.length;
  }

  // Each relation domain is a subset of { <, =, > } in the bits 1, 2, 4.
  const reverse = Uint8Array.from(
    all(8),
    (v) => ((v & 1) << 2) | (v & 2) | ((v & 4) >> 2),
  );
  const product = new U8(64);
  for (let a = 1; a < 8; a++)
    for (let b = 1; b < 8; b++) {
      let r = 0;
      for (const x of [1, 2, 4])
        for (const y of [1, 2, 4]) {
          if (a & x && b & y) r |= x === 2 ? y : y === 2 || x === y ? x : 7;
        }
      product[(a << 3) | b] = r;
    }
  function constrain(domain, i, r, m) {
    const v = domain[i] & r;
    domain[i] = v;
    domain[(i % m) * m + Math.floor(i / m)] = reverse[v];
    return v;
  }
  function propagate(domain, m) {
    let changed = true;
    while (changed) {
      changed = false;
      for (let k = 0; k < m; k++)
        for (let i = 0; i < m; i++) {
          const l1 = domain[i * m + k];
          if (i === k || l1 === 7) continue;
          for (let j = 0; j < m; j++) {
            const q = i * m + j,
              old = domain[q];
            const v = old & product[(l1 << 3) | domain[k * m + j]];
            if (!v) return false;
            if (v !== old) {
              domain[q] = v;
              domain[j * m + i] = reverse[v];
              changed = true;
            }
          }
        }
    }
    return true;
  }

  // Every compatible triple pays at least the minimum of its thirteen
  // orientation sums. Debit no more than that minimum from each local state.
  const states = [];
  for (let a = 0; a < 3; a++)
    for (let b = 0; b < 3; b++)
      for (let c = 0; c < 3; c++) {
        if (product[((1 << a) << 3) | (1 << b)] & (1 << c))
          states.push([a, b, c]);
      }
  function triangleBudget(m, pairs, domain, c, tol, mode = 0) {
    const v = new F64(m * m * 3);
    let paid = 0;
    for (const [i, j] of pairs) {
      const a = c[i],
        b = c[j],
        p = domain[i];
      const left = p & 1 ? a : Infinity,
        right = p & 4 ? b : Infinity,
        tie = p & 2 ? a + b : Infinity;
      const cost = Math.min(left, right, tie);
      paid += cost;
      v[3 * i] = left - cost;
      v[3 * i + 1] = tie - cost;
      v[3 * i + 2] = right - cost;
    }
    for (let x = 0; x < m - 2; x++) {
      const i = mode ? m - x - 3 : x;
      for (let y = i + 1; y < m - 1; y++)
        for (let k = y + 1; k < m; k++) {
          const a = 3 * (i * m + y),
            b = 3 * (y * m + k),
            d = 3 * (i * m + k);
          let penalty = Infinity;
          for (const [f, g, h] of states) {
            penalty = Math.min(penalty, v[a + f] + v[b + g] + v[d + h]);
            if (!penalty) break;
          }
          if (!penalty) continue;
          paid += penalty;
          if (paid > tol) return true;
          for (let r = 0; r < 3; r++) {
            v[a + r] = Math.max(0, v[a + r] - penalty);
            v[b + r] = Math.max(0, v[b + r] - penalty);
            v[d + r] = Math.max(0, v[d + r] - penalty);
          }
        }
    }
    return false;
  }

  class Screen {
    constructor(m, alpha = 0.05, { nodes = 25000, perLook = 35000 } = {}) {
      if (
        !Number.isInteger(m) ||
        m < 2 ||
        m > 40 ||
        !Number.isFinite(alpha) ||
        !(alpha >= 1e-6 && alpha < 1) ||
        !Number.isSafeInteger(nodes) ||
        nodes < 0 ||
        !Number.isSafeInteger(perLook) ||
        perLook < 0
      )
        throw new Error(
          "Choose 2 to 40 models, a valid error level and a nonnegative search budget.",
        );
      this.m = m;
      this.n = m * (m - 1);
      this.h = 1 / alpha;
      this.alpha = alpha;
      this.nodes = nodes;
      this.perLook = perLook;
      this.scale =
        2 ** Math.floor(Math.log2(2 ** 47 / (this.n * this.n * this.h)));
      this.ceilH = Math.ceil(this.h * this.scale);
      this.tol = Math.ceil(1e-9 * this.n * this.h * this.scale);
      this.cap = Math.exp(Math.log(this.n / alpha) + 1e-9);
      this.d = new U8(m * m);
      this.peaks = new F64(m * m);
      this.witnesses = [];
      this.history = [];
      this.failed = false;
      this.searched = 0;
      this.totalNodes = 0;
      this.rejected = 0;
      this.pairs = [];
      for (let i = 0; i < m; i++)
        for (let j = i + 1; j < m; j++) this.pairs.push([i * m + j, j * m + i]);
    }
    valid(list, c) {
      let sum = 2 * list.length;
      for (let i = 0; i < list.length; i++) sum += c[list[i]];
      return sum < -this.tol;
    }
    remember(list) {
      this.witnesses.push(list);
      for (const e of list) this.covered[e] = 1;
    }
    check(list) {
      for (let s = this.history.length - 1; s >= 0; s--)
        if (!this.valid(list, this.history[s])) return false;
      this.remember(list);
      return true;
    }
    tryLevels(v) {
      const { m, covered, d } = this;
      const list = [];
      let helps = false;
      for (let i = 0; i < m; i++)
        for (let j = 0; j < m; j++)
          if (i !== j && v[i] <= v[j]) {
            const q = i * m + j;
            if (d[q]) return false;
            if (!covered[q]) helps = true;
            list.push(q);
          }
      return helps && this.check(list);
    }
    move(j, k, scores) {
      const { m, d } = this;
      const center = (scores[j] + scores[k]) / 2;
      const v = scores.slice();
      for (let b = 0; b < m; b++) {
        if (d[j * m + b]) v[b] = Math.min(v[b], center - 1);
        if (d[b * m + k]) v[b] = Math.max(v[b], center + 1);
      }
      v[j] = v[k] = center;
      if (this.tryLevels(v)) return true;
      // Also try tying every model between the endpoints.
      for (let b = 0; b < m; b++) {
        if (
          v[b] >= scores[k] &&
          v[b] <= scores[j] &&
          !d[j * m + b] &&
          !d[b * m + k]
        )
          v[b] = center;
      }
      return this.tryLevels(v);
    }
    guess() {
      const { m, d, peaks, covered } = this;
      const topo = subtract(d, m),
        score = subtract(peaks.map(Math.log1p), m);
      const stable = new F64(m);
      all(m)
        .sort((a, b) => score[a] - score[b])
        .forEach((a, j) => {
          stable[a] = j;
        });
      this.tryLevels(new F64(m));
      for (const v of [topo, score, stable]) this.tryLevels(v);
      for (const v of [topo, score, stable])
        for (let q = 0; q < d.length; q++) {
          const j = Math.floor(q / m),
            k = q % m;
          if (j !== k && !d[q] && !covered[q]) this.move(j, k, v);
        }
    }
    // Construct promising witnesses only. For a linear extension, choose
    // the cheapest partition into consecutive tied blocks by dynamic programming.
    // A rank order is accepted only by the all-looks witness check.
    blocks(order, c) {
      const { m } = this;
      const part = new Int16Array(m),
        dp = new F64(m + 1),
        surcharge = new F64(m);
      for (let end = 0; end < m; end++) {
        let sum = 0,
          best = dp[end],
          at = end;
        for (let start = end - 1; start >= 0; start--) {
          sum += c[order[end] * m + order[start]];
          surcharge[start] += sum;
          if (surcharge[start] + dp[start] < best) {
            at = start;
            best = surcharge[start] + dp[start];
          }
        }
        dp[end + 1] = best;
        part[end] = at;
      }
      const levels = new Int16Array(m);
      for (let i = m - 1; i >= 0; ) {
        const start = part[i];
        for (; i >= start; i--) levels[order[i]] = start;
      }
      return levels;
    }
    arrange(dom, hard) {
      const { m, peaks, history } = this;
      const prior = new Int16Array(m),
        topo = new Int16Array(m),
        weight = subtract(peaks.map(Math.log1p), m);
      for (let i = 0; i < m; i++)
        for (let j = 0; j < m; j++)
          if (i !== j) {
            const r = dom[i * m + j];
            if (!(r & 1) && (r & 4 || j < i)) prior[i]++;
            if (r === 4) topo[i]++;
            if (r === 1) topo[i]--;
          }
      for (const score of [weight, topo, prior]) {
        const remains = prior.slice(),
          order = [];
        for (let s = 0; s < m; s++) {
          let pick = -1;
          for (let j = 0; j < m; j++)
            if (!remains[j] && (pick < 0 || score[j] < score[pick])) pick = j;
          if (pick < 0) return false;
          order.push(pick);
          remains[pick] = -1;
          for (let j = 0; j < m; j++) {
            const r = dom[j * m + pick];
            if (!(r & 1) && (r & 4 || pick < j)) remains[j]--;
          }
        }
        for (const c of [hard, history[history.length - 1]]) {
          const v = this.blocks(order, c);
          if (this.tryLevels(v) && this.covered[this.query]) return true;
          if (hard === history[history.length - 1]) break;
        }
      }
      return false;
    }

    // A feasible domain path gives a real weak order only when every pair
    // has a single state, or a complete order is checked separately.
    search(dom) {
      if (this.left <= 0 || this.lookLeft <= 0) return unknown;
      const depthUsed = this.nodes - this.left;
      this.left--;
      this.lookLeft--;
      this.totalNodes++;
      const { m, pairs, history, tol } = this;
      let changed = true,
        hard = null;
      while (changed) {
        if (!propagate(dom, m)) return false;
        changed = false;
        let top = -Infinity;
        for (let z = history.length - 1; z >= 0; z--) {
          const c = history[z];
          let lower = 0,
            biggest = 0;
          for (const [i, j] of pairs) {
            const a = c[i],
              b = c[j],
              p = dom[i];
            const x = p & 1 ? a : Infinity,
              y = p & 4 ? b : Infinity,
              tie = p & 2 ? a + b : Infinity;
            const best = Math.min(x, y, tie);
            lower += best;
            if ((p & (p - 1)) !== 0)
              biggest = Math.max(
                biggest,
                (p & 1 ? a : best) - best,
                (p & 4 ? b : best) - best,
                (p & 2 ? a + b : best) - best,
              );
          }
          if (lower > tol) return false;
          if (lower > top) {
            hard = c;
            top = lower;
          }
          const slack = tol - lower;
          if (biggest <= slack) continue;
          for (const [i, j] of pairs) {
            const a = c[i],
              b = c[j],
              p = dom[i];
            if (!(p & (p - 1))) continue;
            const best = Math.min(
              p & 1 ? a : Infinity,
              p & 4 ? b : Infinity,
              p & 2 ? a + b : Infinity,
            );
            const max = best + slack;
            const mask =
              p &
              ((a <= max ? 1 : 0) |
                (b <= max ? 4 : 0) |
                (a + b <= max ? 2 : 0));
            if (mask !== p) {
              if (!constrain(dom, i, mask, m)) return false;
              changed = true;
            }
          }
        }
      }
      if (triangleBudget(m, pairs, dom, hard, tol, 0)) return false;
      if (depthUsed < 3 && this.arrange(dom, hard)) return true;
      const fav = new U8(m * m),
        gap = new F64(m * m);
      let split = -1,
        priority = -1;
      for (const [i, j] of pairs) {
        const p = dom[i];
        const a = p & 1 ? hard[i] : Infinity,
          b = p & 4 ? hard[j] : Infinity,
          t = p & 2 ? hard[i] + hard[j] : Infinity;
        const v = Math.min(a, b, t),
          r = v === t ? 2 : v === a ? 1 : 4;
        fav[i] = r;
        fav[j] = reverse[r];
        if (p & (p - 1)) {
          const diff =
            r === 2
              ? Math.min(a, b) - t
              : r === 1
                ? Math.min(b, t) - a
                : Math.min(a, t) - b;
          gap[i] = gap[j] = diff;
          if (diff > priority) {
            priority = diff;
            split = i;
          }
        }
      }
      for (let i = 0; i < m; i++) fav[i * m + i] = 2;
      // Split a violated triangle first. Test an integral solution against all
      // reports when the independent minima form a valid weak order.
      let violation = -1;
      for (let a = 0; a < m && violation < 0; a++)
        for (let b = 0; b < m && violation < 0; b++) {
          const i = a * m + b;
          for (let c = 0; c < m; c++) {
            const j = b * m + c,
              k = a * m + c;
            if (product[(fav[i] << 3) | fav[j]] & fav[k]) continue;
            for (const q of [i, j, k])
              if (
                dom[q] & (dom[q] - 1) &&
                (violation < 0 || gap[q] > gap[violation])
              )
                violation = q;
            if (violation < 0) return false;
            break;
          }
        }
      if (violation < 0) {
        const list = [];
        for (const [i, j] of pairs) {
          if (fav[i] !== 4) list.push(i);
          if (fav[i] !== 1) list.push(j);
        }
        if (this.check(list)) return true;
        if (split < 0) return unknown; // possible numerical boundary
      } else split = violation;
      const x = dom.slice();
      constrain(x, split, fav[split], m);
      const first = this.search(x);
      if (first === true) return true;
      constrain(dom, split, 7 ^ fav[split], m);
      const other = this.search(dom);
      return other === true
        ? true
        : first === unknown || other === unknown
          ? unknown
          : false;
    }
    decide(q) {
      const { m, d } = this;
      this.searched++;
      this.query = q;
      this.left = this.nodes;
      const dom = new U8(m * m).fill(7);
      for (let i = 0; i < m; i++) dom[i * m + i] = 2;
      for (let i = 0; i < d.length; i++) if (d[i]) constrain(dom, i, 4, m);
      if (!constrain(dom, q, 3, m)) return false;
      return this.search(dom);
    }
    update(values) {
      if (this.failed) throw new Error("Empty confidence set");
      const { m, d, scale, ceilH, peaks } = this;
      if (values.length !== m * m)
        throw new Error("Expected a square evidence matrix");
      const c = new F64(m * m);
      const w = new F64(m * m);
      for (let i = 0; i < c.length; i++) {
        if (i % (m + 1) === 0) continue;
        const x = values[i];
        if (!Number.isFinite(x) || x < 0)
          throw new Error("Expected finite nonnegative wealths");
        w[i] = Math.min(this.cap, x);
        c[i] = Math.floor(w[i] * scale) - ceilH;
      }
      for (let i = 0; i < c.length; i++) if (w[i] > peaks[i]) peaks[i] = w[i];
      this.history.push(c);
      this.lookLeft = this.perLook;
      const covered = (this.covered = new U8(m * m));
      for (let i = 0; i < m; i++) covered[i * m + i] = 1;
      this.witnesses = this.witnesses.filter((list) => {
        if (!this.valid(list, c)) return false;
        for (const p of list) covered[p] = 1;
        return true;
      });
      const open = () => d.some((x, i) => !x && !covered[i]);
      if (open()) {
        while (screen(c, d, covered, m, ceilH, this.tol)) {
          if (!close(d, m)) {
            this.failed = true;
            break;
          }
        }
        if (!this.failed && open()) {
          this.guess();
          for (let q = 0; q < d.length; q++)
            if (!d[q] && !covered[q]) {
              const result = this.decide(q);
              if (result === false) {
                d[q] = 1;
                this.rejected++;
                if (!close(d, m)) {
                  this.failed = true;
                  break;
                }
              }
            }
        }
      }
      const uncertain = new U8(m * m);
      if (!this.failed) {
        for (let q = 0; q < d.length; q++) {
          if (d[q] && covered[q])
            throw new Error("Inconsistent lower bound and checked witness");
          if (!d[q] && !covered[q]) uncertain[q] = 1;
        }
      }
      return { failed: this.failed, dominance: d.slice(), uncertain };
    }
  }
  return { Screen };
}
if (typeof module !== "undefined" && module.exports)
  module.exports = createRankCS();
