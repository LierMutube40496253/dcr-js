// E1.5 DQN check (special course): what does a discount gamma < 1 change in the best policy? No learning.
// Under the new reward (SHAPING_FIX) a legal step earns -(w x cost / maxCost + (1 - w) x duration / maxDuration)
// plus gamma x Phi(after) - Phi(before), and the accepting step adds +100. With Phi = 0 at the end, the discounted
// return of a case of T steps is  gamma^(T-1) x 100 - sum_t gamma^t x c_t - Phi(initial)  (the last step is t = T-1), so
// with gamma < 1 every extra step also costs about (1 - gamma) x 100. Value iteration over the reachable markings
// (an episode ends at the first accepting marking) gives the best discounted policy; the script reports its route and
// its undiscounted objective against the exact optimum (gamma 1, as scripts/exact_optimum.ts).
//
// Usage (from node-adapter/):
//   npx tsx scripts/discounted_optimum.ts <graph.xml> <out.json> [--w 0,0.5,1] [--gamma 0.99] [--default-duration X]
import fs from "fs";
import { xmlToDCR } from "../../dcr-engine/src/graphConversion.js";
import { isEnabledS, executeS, isAcceptingS } from "../../dcr-engine/src/executionEngine.js";
import { copyMarking } from "../../dcr-engine/src/utility.js";
import type { DCRGraphS, Marking } from "../../dcr-engine/src/types.js";

const log = console.error;
console.log = () => {};
const argv = process.argv.slice(2);
const [xmlPath, outPath] = argv;
let ws = [0, 0.5, 1], gamma = 0.99;
let defaultDuration: number | null = null;
for (let i = 2; i < argv.length; i++) {
  if (argv[i] === "--w") ws = argv[++i].split(",").map(Number);
  else if (argv[i] === "--gamma") gamma = Number(argv[++i]);
  else if (argv[i] === "--default-duration") defaultDuration = Number(argv[++i]);
}
if (!outPath || !(gamma > 0 && gamma <= 1)) { log("usage: discounted_optimum.ts <graph.xml> <out.json> [--w ...] [--gamma g in (0, 1]] [--default-duration X]"); process.exit(1); }

const graph: DCRGraphS = xmlToDCR(fs.readFileSync(xmlPath, "utf-8"));
const events = Array.from(graph.events).sort();
const label = (e: string) => graph.labelMap[e] || e;
if (defaultDuration !== null) for (const e of events) if (graph.durationMap[e] === undefined) graph.durationMap[e] = defaultDuration;
const positive = (vals: number[]) => vals.filter(v => v > 0);
const maxCost = positive(Object.values(graph.costMap)).length === 0 ? 1 : Math.max(...positive(Object.values(graph.costMap)));
const maxDur = positive(Object.values(graph.durationMap)).length === 0 ? 1 : Math.max(...positive(Object.values(graph.durationMap)));
const roleNames = Object.keys(graph.roleMultipliers || {}).sort();
const roles = roleNames.length ? roleNames : [""];
const encode = (m: Marking) => events.map(e => String.fromCharCode(48 + (m.included.has(e) ? 1 : 0) + (m.executed.has(e) ? 2 : 0) + (m.pending.has(e) ? 4 : 0))).join("");
const enabledOf = (m: Marking) => { graph.marking = m; return events.filter(e => isEnabledS(e, graph, graph.subProcessMap[e] ? graph.subProcessMap[e] : graph).enabled); };
const values = (e: string, role: string) => {
  const mult = role ? graph.roleMultipliers[role] : undefined;
  const c = graph.costMap[e] ?? 0, d = graph.durationMap[e] ?? 0;
  return { cost: mult ? c * mult.costMultiplier : c, duration: mult ? d * mult.durationMultiplier : d };
};

// Reachable markings; node 0 = initial before the first step; others terminal if accepting
type Node = { m: Marking; terminal: boolean; enabled: string[]; succ: number[] };
const nodes: Node[] = [{ m: copyMarking(graph.marking), terminal: false, enabled: [], succ: [] }];
const byKey = new Map<string, number>();
for (let i = 0; i < nodes.length; i++) {
  const n = nodes[i];
  if (n.terminal) continue;
  n.enabled = enabledOf(n.m);
  for (const e of n.enabled) {
    const m2 = copyMarking(n.m); graph.marking = m2; executeS(e, graph);
    const k = encode(m2);
    let id = byKey.get(k);
    if (id === undefined) { id = nodes.length; byKey.set(k, id); graph.marking = m2; nodes.push({ m: m2, terminal: isAcceptingS(graph, graph), enabled: [], succ: [] }); }
    n.succ.push(id);
  }
}

const solve = (w: number, g: number) => {
  const c = (e: string, r: string) => { const v = values(e, r); return w * v.cost / maxCost + (1 - w) * v.duration / maxDur; };
  const best = (e: string) => roles.reduce((a, r) => (c(e, r) < c(a.e, a.r) ? { e, r } : a), { e, r: roles[0] });
  // V(m) = max over actions of -c + (next accepting ? 100 : g x V(next)); terminal nodes are never entered as states
  const V = new Float64Array(nodes.length).fill(0);
  const q = (i: number, k: number) => { const e = nodes[i].enabled[k], j = nodes[i].succ[k]; return -c(e, best(e).r) + (nodes[j].terminal ? 100 : g * V[j]); };
  for (let it = 0; it < 100000; it++) {
    let delta = 0;
    for (let i = 0; i < nodes.length; i++) {
      if (nodes[i].terminal || !nodes[i].enabled.length) continue;
      let v = -Infinity;
      for (let k = 0; k < nodes[i].enabled.length; k++) v = Math.max(v, q(i, k));
      delta = Math.max(delta, Math.abs(v - V[i])); V[i] = v;
    }
    if (delta < 1e-12) break;
  }
  // Follow the greedy policy from the start (ties: first in event order)
  let at = 0, objective = 0, cost = 0, duration = 0; const route: string[] = [];
  while (!nodes[at].terminal && route.length < 1000) {
    let bk = 0, bv = -Infinity;
    for (let k = 0; k < nodes[at].enabled.length; k++) { const v = q(at, k); if (v > bv + 1e-12) { bv = v; bk = k; } }
    const e = nodes[at].enabled[bk], r = best(e).r, v = values(e, r);
    objective += c(e, r); cost += v.cost; duration += v.duration;
    route.push(label(e) + (r ? `/${r}` : "")); at = nodes[at].succ[bk];
  }
  return { w, gamma: g, value: V[0], objective, cost, duration, steps: route.length, route };
};

const out = ws.map(w => {
  const ref = solve(w, 1); // gamma 1: value iteration converges here (no cycle earns anything)
  const dis = solve(w, gamma);
  const r = { w, gamma, discounted: dis, undiscounted: ref, gapToOptimum: dis.objective - ref.objective };
  log(`w=${w}: gamma ${gamma}: ${dis.steps} steps, objective ${dis.objective.toFixed(4)} (cost ${dis.cost}, duration ${dis.duration}); ` +
      `gamma 1: ${ref.steps} steps, objective ${ref.objective.toFixed(4)} (cost ${ref.cost}, duration ${ref.duration}); gap ${r.gapToOptimum.toFixed(4)}`);
  return r;
});
fs.writeFileSync(outPath, JSON.stringify({ graph: xmlPath.split(/[\\/]/).pop(), nodes: nodes.length, gamma, results: out }, null, 1));
