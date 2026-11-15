// Special course (E1.4b analysis): replay a demonstration and print, for its last positions, the number of
// included pending events and of enabled events at each marking, and which event the demonstration executes next.
// Usage (from node-adapter/): npx tsx scripts/demo_tail.ts <graph.xml> <trace.json> [last N positions, default 8]
import fs from "fs";
import { xmlToDCR } from "../../dcr-engine/src/graphConversion.js";
import { isEnabledS, executeS, isAcceptingS } from "../../dcr-engine/src/executionEngine.js";
import type { DCRGraphS } from "../../dcr-engine/src/types.js";

const log = console.error;
console.log = () => {};
const [xmlPath, tracePath, lastArg] = process.argv.slice(2);
const last = Number(lastArg || 8);
const graph: DCRGraphS = xmlToDCR(fs.readFileSync(xmlPath, "utf-8"));
const events = Array.from(graph.events) as string[];
const byLabel = new Map(events.map(e => [graph.labelMap[e] || e, e]));
const trace: string[] = JSON.parse(fs.readFileSync(tracePath, "utf-8"))[0];
const enabled = () => events.filter(e => isEnabledS(e, graph, graph.subProcessMap[e] ? graph.subProcessMap[e] : graph).enabled);
const pendingIncluded = () => events.filter(e => graph.marking.pending.has(e) && graph.marking.included.has(e)).length;
for (let i = 0; i <= trace.length; i++) {
  if (i >= trace.length - last) {
    const en = enabled();
    const next = i < trace.length ? trace[i] : "-";
    log(`prefix ${String(i).padStart(3)} (${trace.length - i} left): pending ${pendingIncluded()}, enabled ${en.length}, accepting ${isAcceptingS(graph, graph)}, next ${next}`);
  }
  if (i < trace.length) executeS(byLabel.get(trace[i])!, graph);
}
