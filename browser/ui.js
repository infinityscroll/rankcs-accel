/* UI for the self-contained RankCS comparison. Untrusted fields are plain text. */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const panels = JSON.parse($("builtin").textContent);
  const workerURL = URL.createObjectURL(
    new Blob([$("backend").textContent], { type: "text/javascript" }),
  );
  const fmt = (n) => n.toLocaleString("en-US");
  const tiny = new Intl.NumberFormat("en-US", {
    notation: "compact",
    maximumSignificantDigits: 3,
  });
  const pct = (x) => 100 * x + "%";
  const span = (text, cls = "") => make("span", text, cls);
  function make(tag, text, cls = "") {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }
  function ticks(n, intervals) {
    const p = Math.min(intervals, n);
    return p === 0
      ? [0]
      : Array.from({ length: p + 1 }, (_, j) => Math.round((n * j) / p));
  }
  function count(r, k) {
    return r.hi.reduce((n, d) => n + (d <= k), 0);
  }
  let run = null,
    worker = null,
    timer = null,
    custom = null;
  let key = "reserve",
    view = "result",
    k = 5,
    idx = 0,
    series;
  const data = () => run.results[key];
  const iid = () => Object.hasOwn(panels, run.id);
  function selectReport(i) {
    idx = Math.max(0, Math.min(i, series.end));
    showReport();
  }
  function render(jump = false) {
    if (!run) return;
    const m = run.names.length;
    const history = data().history;
    const end = history.length - 1;
    const a = history.map((r) => count(r.result, k)),
      b = history.map((r) => count(r.control, k));
    const first = a.indexOf(k),
      control = b.indexOf(k);
    const unresolved = history.reduce((s, r) => s + r.open, 0);
    series = { end, a, b, first, control, unresolved };
    const screen = unresolved ? "Screened test" : "Exact test";
    $("exactName").textContent = screen;
    $("fastView").textContent = screen;
    $("target").textContent = k;
    $("goal").max = m - 1;
    $("goal").value = k;
    $("less").disabled = k === 1;
    $("more").disabled = k === m - 1;
    $("stateHead").textContent = "Top " + k;
    for (const el of document.querySelectorAll(".countK")) el.textContent = k;
    $("standard").setAttribute("aria-pressed", key === "default");
    $("reserve").setAttribute("aria-pressed", key === "reserve");
    $("bets").hidden = !iid();
    $("design").hidden = iid();
    $("meta").replaceChildren(
      span(
        fmt(run.items) +
          (iid()
            ? " source items · IID replay"
            : " items · " + fmt(m) + " models"),
      ),
      make("br"),
      span(
        run.id === "sample"
          ? "Illustration at α = 0.05"
          : "95% simultaneous confidence",
      ),
    );
    $("scope").textContent = iid()
      ? "This is a simulation on the 20 highest-scoring models from the " +
        (run.id === "mmlu" ? "MMLU" : "HellaSwag") +
        " table in the RankCS supplement. It samples with replacement from the original items. Each draw uses a common item for all models. The 122 reports use the same stream for both betting rules (seed 2). The horizontal axis advances one report at a time. Gaps in the number of draws grow roughly geometrically."
      : (run.id === "sample"
          ? "This synthetic table uses 960 simulated binary outcomes per model in a fixed example order. The example illustrates the calculations."
          : "The selected scores define a fixed population. The app drew one uniform permutation without replacement. This comparison concerns the table you supplied. It does not predict performance on unseen items.") +
        " Both methods use the default five bets and the same " +
        history.length +
        " reports. Equal steps on the horizontal axis represent equal numbers of reports.";
    $("look").max = end;
    $("look").disabled = !end;
    function setJump(id, i) {
      const el = $(id);
      el.textContent =
        i < 0
          ? "Open at " + fmt(history[end].t)
          : "First at " + fmt(history[i].t);
      el.disabled = i < 0;
      el.onclick = i < 0 ? null : () => selectReport(i);
    }
    setJump("whenFast", first);
    setJump("whenShort", control);
    let takeaway;
    if (first === -1 && control === -1)
      takeaway = "Neither method confirms all " + k + " by the last report.";
    else if (first === control)
      takeaway =
        "Both methods first confirm the top " + k + " at the same report.";
    else {
      const earlier =
        control < 0 || (first >= 0 && first < control) ? screen : "Shortcut";
      const diff = Math.abs(first - control);
      takeaway =
        first < 0 || control < 0
          ? "Only the " +
            earlier.toLowerCase() +
            " confirms the top " +
            k +
            " on this run."
          : "The " +
            earlier.toLowerCase() +
            " confirms the top " +
            k +
            " " +
            diff +
            " report" +
            (diff === 1 ? "" : "s") +
            " earlier on this run.";
    }
    $("takeaway").textContent = takeaway;
    $("verified").textContent = unresolved
      ? fmt(unresolved) + " unfinished across all reports"
      : fmt(m * (m - 1) * history.length) + " directed comparisons checked";
    $("uncertain").hidden = !unresolved;
    $("uncertain").textContent = unresolved
      ? "The browser stopped some searches at its work limit. Affected comparisons remain undecided unless certified by other results. Use the Python solver to finish."
      : "";
    $("resultPanel").hidden = false;
    selectReport(jump ? (first === -1 ? end : first) : idx);
  }

  function showReport() {
    const { a, b, end } = series;
    const r = data().history[idx];
    $("countFast").textContent = a[idx];
    $("countShort").textContent = b[idx];
    $("instant").replaceChildren(
      document.createTextNode(fmt(r.t)),
      span(iid() ? "draws" : r.t === 1 ? "item" : "items"),
    );
    $("reportNumber").textContent = idx + 1 + " / " + (end + 1);
    $("previous").disabled = !idx;
    $("next").disabled = idx >= end;
    $("look").value = idx;
    $("look").setAttribute(
      "aria-valuetext",
      fmt(r.t) + (iid() ? " draws" : " items"),
    );
    $("look").style.setProperty("--at", pct(end ? idx / end : 0));
    chart();
    table();
  }

  function table() {
    const r = data().history[idx],
      m = run.names.length;
    const short = view === "control";
    $("fastView").setAttribute("aria-pressed", !short);
    $("shortView").setAttribute("aria-pressed", short);
    const { lo, hi, pairs } = r[view];
    const rows = document.createDocumentFragment();
    const byScore = Array.from({ length: m }, (_, i) => i).sort(
      (i, j) => r.scores[j] - r.scores[i] || i - j,
    );
    let open = 0;
    byScore.forEach((i, pos) => {
      const state = hi[i] <= k ? "inside" : lo[i] > k ? "outside" : "open";
      if (state === "open") open++;
      const tr = make("tr", null, state + (pos === k ? " cut" : ""));
      const th = make("th");
      th.scope = "row";
      const full = run.names[i];
      const name = span(
        iid() ? full.slice(full.indexOf("/") + 1) : full,
        "name",
      );
      name.title = full;
      name.dir = "auto";
      th.append(name);
      const band = make("td", null, "band");
      band.setAttribute("aria-hidden", "true");
      const rail = make("div", null, "rail"),
        bar = make("i", null, "interval"),
        point = make("i", null, "point");
      rail.style.setProperty("--split", pct((k - 0.5) / (m - 1)));
      bar.style.left = pct((lo[i] - 1) / (m - 1));
      bar.style.width = pct((hi[i] - lo[i]) / (m - 1));
      point.style.left = pct(pos / (m - 1));
      rail.append(bar, point);
      band.append(rail);
      const cell = make("td", null, "state");
      cell.append(
        span(
          state === "inside" ? "In" : state === "outside" ? "Out" : "Open",
          "mark",
        ),
      );
      tr.append(
        th,
        make("td", (100 * r.scores[i]).toFixed(2) + "%"),
        band,
        make("td", lo[i] === hi[i] ? lo[i] : lo[i] + "–" + hi[i], "rank"),
        cell,
      );
      rows.append(tr);
    });
    $("rows").replaceChildren(rows);
    const size = $("ordinal").clientWidth;
    $("ordinal").replaceChildren(
      ...ticks(m - 1, Math.max(1, Math.floor(size / 23))).map((i) => {
        const s = span(i + 1);
        s.style.left = pct(i / (m - 1));
        return s;
      }),
    );
    $("subhead").textContent =
      fmt(pairs) +
      " of " +
      fmt((m * (m - 1)) / 2) +
      " pairs ordered · " +
      open +
      (open === 1
        ? " model undecided for the top "
        : " models undecided for the top ") +
      k;
    $("explanation").textContent =
      !short && r.open
        ? fmt(r.open) + " searches still open at this report."
        : "Rows follow current mean score. Rank 1 is best.";
  }
  function chart() {
    const { a, b, end } = series;
    const svg = $("trace"),
      w = $("plot").clientWidth,
      h = $("plot").clientHeight;
    if (!w || !h) return;
    svg.setAttribute("viewBox", "0 0 " + w + " " + h);
    const x = (i) => 30 + ((w - 42) * i) / Math.max(1, end);
    const y = (j) => h - 10 - (h - 22) * (j / k);
    const plot = document.createDocumentFragment();
    function add(tag, attrs, label) {
      const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
      if (label != null) e.textContent = label;
      plot.appendChild(e);
    }
    const green = "#087463",
      amber = "#B36523";
    for (const j of ticks(k, h < 130 ? 4 : 5)) {
      add("path", {
        d: "M30 " + y(j) + "H" + (w - 12),
        stroke: "#DEE6EB",
        fill: "none",
        "stroke-width": 1,
      });
      add(
        "text",
        {
          x: 18,
          y: y(j) + 4,
          fill: "#566A7D",
          "text-anchor": "end",
          "font-size": 12,
        },
        j,
      );
    }
    function line(s, color, style) {
      let d = "M" + x(0) + " " + y(s[0]);
      for (let i = 1; i < s.length; i++)
        if (s[i] !== s[i - 1]) d += "H" + x(i) + "V" + y(s[i]);
      d += "H" + x(end);
      add("path", {
        d,
        stroke: color,
        fill: "none",
        "stroke-linejoin": "round",
        ...style,
      });
    }
    line(a, green, { "stroke-width": 3 });
    line(b, amber, { "stroke-width": 2.5, "stroke-dasharray": "6 5" });
    if (idx < end)
      add("rect", {
        x: x(idx),
        y: 0,
        width: x(end) - x(idx) + 1,
        height: h,
        fill: "white",
        opacity: 0.42,
      });
    add("line", {
      x1: x(idx),
      x2: x(idx),
      y1: 4,
      y2: h - 2,
      stroke: "#445A71",
      "stroke-dasharray": "3 3",
    });
    add("circle", {
      cx: x(idx),
      cy: y(b[idx]),
      r: a[idx] === b[idx] ? 7 : 5,
      fill: amber,
      stroke: "white",
      "stroke-width": 1.5,
    });
    add("circle", {
      cx: x(idx),
      cy: y(a[idx]),
      r: 4.5,
      fill: green,
      stroke: "white",
      "stroke-width": 1.75,
    });
    svg.replaceChildren(plot);
    const timeline = data().history;
    $("labels").replaceChildren(
      ...ticks(end, Math.min(6, Math.max(1, Math.floor((w - 42) / 63)))).map(
        (i) => {
          const s = span(tiny.format(timeline[i].t));
          s.title = fmt(timeline[i].t);
          s.style.left = pct(i / Math.max(1, end));
          return s;
        },
      ),
    );
  }

  function setTarget(n) {
    if (!run) return;
    k = Math.max(
      1,
      Math.min(run.names.length - 1, Number.isInteger(n) ? n : k),
    );
    render();
  }
  $("less").onclick = () => setTarget(k - 1);
  $("more").onclick = () => setTarget(k + 1);
  $("goal").onchange = () => setTarget($("goal").valueAsNumber);
  $("goal").onkeydown = (e) => {
    if (e.key === "Enter") $("goal").blur();
  };
  $("standard").onclick = () => {
    if (!run || !iid()) return;
    key = "default";
    render();
  };
  $("reserve").onclick = () => {
    if (!run || !iid()) return;
    key = "reserve";
    render();
  };
  $("previous").onclick = () => selectReport(idx - 1);
  $("next").onclick = () => selectReport(idx + 1);
  $("look").oninput = () => selectReport(Number($("look").value));
  $("plot").onclick = (e) => {
    const { left, width } = $("plot").getBoundingClientRect();
    selectReport(
      Math.round(((e.clientX - left - 30) / (width - 42)) * series.end),
    );
  };
  $("fastView").onclick = () => {
    view = "result";
    table();
  };
  $("shortView").onclick = () => {
    view = "control";
    table();
  };
  addEventListener("resize", () => {
    if (run) {
      chart();
      table();
    }
  });
  for (const id of ["explain", "tips", "interpret"])
    $(id).onclick = () => $("guide").showModal();
  $("open").onclick = () => $("files").showModal();
  $("choose").onclick = () => $("picker").click();
  $("picker").onchange = () => {
    const file = $("picker").files[0];
    $("picker").value = "";
    if (file) importFile(file);
  };
  const drop = $("dropzone");
  addEventListener("dragover", (e) => e.preventDefault());
  addEventListener("drop", (e) => e.preventDefault());
  drop.ondragover = (e) => {
    e.preventDefault();
    drop.classList.add("active");
  };
  drop.ondragleave = () => drop.classList.remove("active");
  drop.ondrop = (e) => {
    e.preventDefault();
    drop.classList.remove("active");
    if (e.dataTransfer.files.length === 1) importFile(e.dataTransfer.files[0]);
    else {
      $("files").close();
      error("Select one CSV at a time.");
    }
  };
  function importFile(file) {
    $("files").close();
    start("custom", file);
  }
  function cancel() {
    if (worker) worker.terminate();
    worker = null;
    clearTimeout(timer);
    $("busy").hidden = true;
    $("dataset").value = run ? run.id : "mmlu";
    $("resultPanel").setAttribute("aria-busy", "false");
    for (const element of document.querySelectorAll("main > section,header"))
      element.inert = false;
  }
  $("cancel").onclick = cancel;
  addEventListener("keydown", (e) => {
    if (e.key === "Escape" && worker) cancel();
  });
  function error(msg) {
    cancel();
    $("alert").hidden = false;
    $("alert").textContent =
      msg + (run ? " The previous run is still shown." : "");
    $("alert").scrollIntoView({ block: "nearest" });
  }
  function display(result) {
    const keepBets = run && iid();
    run = result;
    cancel();
    if (run.id === "custom") {
      custom = run;
      let opt = $("localoption");
      if (!opt) {
        opt = make("option");
        opt.value = "custom";
        opt.id = "localoption";
        $("dataset").add(opt, $("dataset").length - 1);
      }
      opt.textContent = "Local CSV · " + run.names.length + " models";
    }
    $("dataset").value = run.id;
    k = Math.min(k, run.names.length - 1);
    key = iid() ? (keepBets ? key : "reserve") : "fixed";
    view = "result";
    render(true);
  }
  $("dataset").onchange = () => {
    const id = $("dataset").value;
    if (id === "open") {
      $("dataset").value = run ? run.id : "mmlu";
      $("files").showModal();
    } else start(id);
  };
  function start(id, file = null) {
    cancel();
    $("alert").hidden = true;
    if (id === "custom" && !file && custom) {
      display(custom);
      return;
    }
    $("dataset").value =
      id === "custom" && !custom ? (run ? run.id : "mmlu") : id;
    $("progress").textContent = "Starting the local solver…";
    $("resultPanel").setAttribute("aria-busy", "true");
    try {
      const active = new Worker(workerURL);
      worker = active;
      timer = setTimeout(() => {
        if (worker !== active) return;
        for (const element of document.querySelectorAll(
          "main > section,header",
        ))
          element.inert = true;
        $("busy").hidden = false;
        $("cancel").focus({ preventScroll: true });
      }, 180);
      active.onmessage = ({ data: r }) => {
        if (active !== worker) return;
        if (r.error) error(r.error);
        else if (r.done) display(r);
        else
          $("progress").textContent =
            Math.round(100 * r.progress) + "% of reports checked";
      };
      active.onerror = () => {
        if (worker === active)
          error(
            "The browser could not run the local worker. Try a recent browser or the Python solver.",
          );
      };
      active.postMessage({ id, panel: panels[id] || null, file });
    } catch {
      error(
        "This browser did not start a local worker. Check its settings or use the Python solver.",
      );
    }
  }
  function save(name, s, mime = "application/json") {
    const link = make("a");
    const obj = URL.createObjectURL(new Blob([s], { type: mime }));
    link.href = obj;
    link.download = name;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(obj), 60000);
  }
  function exportResult(full) {
    const r = data().history[idx],
      history = data().history;
    const source = run.id === "custom" ? "imported" : run.id;
    const first = (i) => (i < 0 ? null : history[i].t);
    const summary = {
      schema: "rankcs-accel.browser.v1",
      source,
      models: run.names.length,
      items: run.items,
      alpha: 0.05,
      sampling: iid()
        ? "iid-replay-seed-2"
        : run.id === "sample"
          ? "illustrative-fixed-order"
          : "uniform-without-replacement",
      bets: key === "fixed" ? "default" : key,
      top: k,
      reports: history.length,
      selected: {
        report: idx + 1,
        t: r.t,
        screen_pairs: r.result.pairs,
        shortcut_pairs: r.control.pairs,
        screen_in: series.a[idx],
        shortcut_in: series.b[idx],
        unfinished: r.open,
      },
      whole_stream: {
        first_screen: first(series.first),
        first_shortcut: first(series.control),
        budget: history.at(-1).t,
        unfinished: series.unresolved,
        searches: data().queries,
        nodes: data().nodes,
      },
    };
    if (full) {
      const toRows = (a) =>
        Array.from({ length: run.names.length }, (_, i) =>
          Array.from(
            a.subarray(i * run.names.length, (i + 1) * run.names.length),
          ),
        );
      summary.names = run.names;
      summary.mean_scores = Array.from(r.scores);
      summary.schedule = history.map((q) => q.t);
      summary.history = history.map((row) => ({
        screen: Array.from(row.dominance, (bit, i) =>
          row.uncertain[i] ? "?" : String(bit),
        ).join(""),
        shortcut: row.shortcut.join(""),
      }));
      summary.masks_row_over_column = {
        screen: toRows(r.dominance),
        shortcut: toRows(r.shortcut),
        unfinished: toRows(r.uncertain),
      };
      summary.ranks = {};
      for (const [method, d] of [
        ["screen", r.result],
        ["shortcut", r.control],
      ])
        summary.ranks[method] = { lo: Array.from(d.lo), hi: Array.from(d.hi) };
      if (run.order) summary.row_order_zero_based = Array.from(run.order);
    }
    save(
      "rankcs-" + (full ? "report" : "summary") + ".json",
      JSON.stringify(summary, null, 2) + "\n",
    );
    $("downloads").close();
  }
  $("example").onclick = () =>
    save(
      "rankcs-example.csv",
      createInputs().example(),
      "text/csv;charset=utf-8",
    );
  $("save").onclick = () => $("downloads").showModal();
  $("summaryOut").onclick = () => exportResult(false);
  $("fullOut").onclick = () => exportResult(true);
  start("mmlu");
})();
