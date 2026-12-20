/* All ranking work is local. A new worker receives just the chosen panel. */
const study = createStudy(createRankCS()),
  input = createInputs();
self.onmessage = async ({ data: job }) => {
  try {
    let names,
      results = {},
      items,
      order = null;
    if (job.panel) {
      const p = job.panel;
      names = p.names;
      items = p.items;
      for (const key of ["reserve", "default"]) {
        results[key] = study.apply({ names }, (visit) =>
          study.pairedCounts(p, key === "reserve", visit),
        );
      }
    } else {
      let raw;
      if (job.file) {
        if (job.file.size > input.maxBytes)
          throw Error("Use a CSV no larger than 16 MiB.");
        const bytes = await job.file.arrayBuffer();
        try {
          raw = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
        } catch {
          throw Error("Save the CSV as UTF-8 and retry.");
        }
      } else raw = input.example();
      const tab = input.parse(raw);
      names = tab.names;
      items = tab.n;
      const at = study.timePoints(items, 100);
      order = job.file ? study.shuffled(items) : null;
      results.fixed = study.apply(
        { names },
        (visit) => study.fixed(tab.x, names.length, at, order, visit),
        (idx) => self.postMessage({ progress: idx / at.length }),
      );
    }
    self.postMessage({ done: true, id: job.id, names, items, results, order });
  } catch (error) {
    self.postMessage({
      error: error.message || "Could not compare this panel.",
    });
  }
};
