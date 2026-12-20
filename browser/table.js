/* Local input parser. No names, IDs, or scores are sent over the network. */
function createInputs() {
  "use strict";
  const maxBytes = 16 * 1024 * 1024;
  function rows(raw, callback) {
    const s = raw.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
    let record = [],
      cell = "",
      quoted = false,
      ended = false;
    for (let i = 0; i <= s.length; i++) {
      const c = i === s.length ? "\n" : s[i];
      if (quoted) {
        if (c === '"') {
          if (s[i + 1] === '"') {
            cell += '"';
            i++;
          } else {
            quoted = false;
            ended = true;
          }
        } else cell += c;
      } else if (c === "," || c === "\n") {
        record.push(cell.trim());
        if (record.length > 41)
          throw Error("This browser version supports at most 40 models.");
        cell = "";
        ended = false;
        if (c === "\n") {
          if (record.length !== 1 || record[0] !== "") callback(record);
          record = [];
        }
      } else if (ended) {
        if (!/\s/.test(c))
          throw Error("Unexpected text after a closing quote.");
      } else if (c === '"') {
        if (cell !== "")
          throw Error("Expected a quote at the start of a field.");
        quoted = true;
      } else cell += c;
    }
    if (quoted) throw Error("An opening quote has no closing quote.");
  }
  function parse(text) {
    const nums = [],
      ids = new Set();
    const number = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;
    let skip = 0,
      n = 0,
      names;
    rows(text, (row) => {
      if (!names) {
        skip = /^(id|item|item_id)$/i.test(row[0]) ? 1 : 0;
        names = row.slice(skip);
        if (names.length < 2 || names.length > 40)
          throw Error("Use between 2 and 40 model columns.");
        if (
          row.some(
            (s) => !s || s.length > 240 || /[\u0000-\u001f\u007f]/.test(s),
          ) ||
          new Set(row).size !== row.length
        )
          throw Error(
            "Give every column a unique, nonempty name of at most 240 characters.",
          );
        return;
      }
      n++;
      if (row.length !== names.length + skip)
        throw Error("Data row " + n + " has the wrong number of columns.");
      if (skip && (!row[0] || ids.has(row[0])))
        throw Error("An item ID is missing or repeated on data row " + n + ".");
      if (skip) ids.add(row[0]);
      for (let j = skip; j < row.length; j++) {
        const x = Number(row[j]);
        if (!number.test(row[j]) || !(x >= 0 && x <= 1))
          throw Error(
            "Enter a score from 0 to 1 on data row " +
              n +
              ", column " +
              (j + 1) +
              ".",
          );
        nums.push(x);
      }
    });
    if (!n) throw Error("Add a header and at least one complete score row.");
    return { names, n, x: Float64Array.from(nums) };
  }
  function example() {
    let state = 104729;
    const rand = () => {
      state = (Math.imul(1664525, state) + 1013904223) >>> 0;
      return state / 2 ** 32;
    };
    const names = [
      "Ash",
      "Beech",
      "Cedar",
      "Alder",
      "Elm",
      "Hazel",
      "Lime",
      "Pine",
      "Oak",
      "Poplar",
      "Birch",
      "Willow",
    ];
    const skills = [
      0.91, 0.58, 0.43, 0.85, 0.33, 0.56, 0.71, 0.66, 0.39, 0.765, 0.32, 0.51,
    ];
    const lines = [["item", ...names].join(",")];
    for (let i = 0; i < 960; i++) {
      const item = rand() - 0.5;
      const vals = skills.map((p) => Number(rand() < p + 0.32 * item));
      lines.push([i + 1, ...vals].join(","));
    }
    return lines.join("\n") + "\n";
  }
  return { maxBytes, parse, example };
}
if (typeof module !== "undefined" && module.exports)
  module.exports = createInputs();
