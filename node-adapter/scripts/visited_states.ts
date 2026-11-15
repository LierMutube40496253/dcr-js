// E1.6 (special course): distinct states visited during training, full view vs abstract view. No learning.
// Replays the training-trace CSVs of runs that start every episode at the initial marking (no partway starts):
// each episode starts from the initial marking and executes the logged action_event of every compliant step.
// Counts the distinct observations the agent acted on (the marking before each step) in the full view (3 bits per
// event: included, executed, pending) and in the abstract view of obs_abstraction="enabled_pending" (enabled set,
// included pending set), over the whole run and over the steps of the final 20% of the run.
//
// Usage (from node-adapter/):
//   npx tsx scripts/visited_states.ts <graph.xml> <out.json> <train_trace.csv> [more csv ...]
import fs from "fs";
import { xmlToDCR } from "../../dcr-engine/src/graphConversion.js";
import { isEnabledS, executeS } from "../../dcr-engine/src/executionEngine.js";
import { copyMarking } from "../../dcr-engine/src/utility.js";
import type { DCRGraphS, Marking } from "../../dcr-engine/src/types.js";

const log = console.error;
console.log = () => {};
const [xmlPath, outPath, ...csvs] = process.argv.slice(2);
if (!csvs.length) { log("usage: visited_states.ts <graph.xml> <out.json> <train_trace.csv> [...]"); process.exit(1); }

const graph: DCRGraphS = xmlToDCR(fs.readFileSync(xmlPath, "utf-8"));
const events = Array.from(graph.events).sort();
const eventSet = new Set(events);
const byLabel = new Map(events.map(e => [graph.labelMap[e] || e, e]));
const initial = copyMarking(graph.marking);

const fullKey = (m: Marking) => {
  let k = "";
  for (const e of events) k += String.fromCharCode(48 + (m.included.has(e) ? 1 : 0) + (m.executed.has(e) ? 2 : 0) + (m.pending.has(e) ? 4 : 0));
  return k;
};
const absKey = (m: Marking) => {
  graph.marking = m;
  const en = events.filter(e => isEnabledS(e, graph, graph.subProcessMap[e] ? graph.subProcessMap[e] : graph).enabled);
  return en.join(",") + "|" + events.filter(e => m.included.has(e) && m.pending.has(e)).join(",");
};

// Minimal CSV line split with quotes
const split = (line: string) => {
  const out: string[] = []; let cur = "", q = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (q) { if (c === '"') { if (line[i + 1] === '"') { cur += '"'; i++; } else q = false; } else cur += c; }
    else if (c === '"') q = true; else if (c === ",") { out.push(cur); cur = ""; } else cur += c;
  }
  out.push(cur); return out;
};

const results: any[] = [];
for (const csv of csvs) {
  const lines = fs.readFileSync(csv, "utf-8").split(/\r?\n/).filter(l => l.length);
  const head = split(lines[0]);
  const col = (n: string) => { const i = head.indexOf(n); if (i < 0) throw new Error(`${csv}: no column ${n}`); return i; };
  const cEp = col("episode"), cEv = col("action_event"), cOk = col("action_compliant"), cT = col("global_timestep"), cPa = col("pending_after");
  const rows = lines.slice(1).map(split);
  const lastT = Number(rows[rows.length - 1][cT]);
  const tailFrom = lastT * 0.8;
  const full = new Set<string>(), abs = new Set<string>(), fullTail = new Set<string>(), absTail = new Set<string>();
  const absCache = new Map<string, string>();
  let ep = "", m: Marking = copyMarking(initial), skipped = 0, mismatch = 0;
  for (const r of rows) {
    if (r[cEp] !== ep) { ep = r[cEp]; m = copyMarking(initial); }
    const fk = fullKey(m);
    let ak = absCache.get(fk);
    if (ak === undefined) { ak = absKey(m); absCache.set(fk, ak); }
    full.add(fk); abs.add(ak);
    if (Number(r[cT]) > tailFrom) { fullTail.add(fk); absTail.add(ak); }
    if (r[cOk] !== "True") { skipped++; continue; }
    const e = eventSet.has(r[cEv]) ? r[cEv] : byLabel.get(r[cEv]);
    if (!e) throw new Error(`${csv}: unknown event ${r[cEv]}`);
    graph.marking = m; executeS(e, graph); m = graph.marking;
    // check the replay against the logged count of included pending events after the step
    if (r[cPa] !== "" && events.filter(x => m.included.has(x) && m.pending.has(x)).length !== Number(r[cPa])) mismatch++;
  }
  const name = csv.split(/[\\/]/).pop()!;
  const res = { run: name, steps: rows.length, nonCompliantSteps: skipped, pendingMismatches: mismatch, full: full.size, abstract: abs.size,
                fullFinal20: fullTail.size, abstractFinal20: absTail.size };
  results.push(res);
  log(`${name}: ${rows.length} steps; full ${full.size}, abstract ${abs.size}; final 20%: full ${fullTail.size}, abstract ${absTail.size}` +
      (skipped ? `; ${skipped} non-compliant steps not executed` : "") + `; replay mismatches ${mismatch}`);
}
fs.writeFileSync(outPath, JSON.stringify({ graph: xmlPath.split(/[\\/]/).pop(), results }, null, 1));
