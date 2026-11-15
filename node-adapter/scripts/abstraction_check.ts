// E1.6 (special course): is the abstract observation exact? No learning.
// Enumerates every marking reachable in an episode (an episode ends at the first accepting marking reached after
// at least one step, so accepting markings are not expanded) and computes, for each weight w, the exact best
// remaining objective J(m): the cheapest sum of  w x cost / maxCost + (1 - w) x duration / maxDuration  from m to an
// accepting marking, the same step cost as scripts/exact_optimum.ts (role multipliers, same normalisation).
// Then groups the markings by the abstract view of dcr_env.py's obs_abstraction="enabled_pending":
// (set of enabled events, set of included and pending events). Both views give every marking of a group the same
// actions and the same potential Phi = -2 x included pending, so with gamma = 1 the value of a marking under the
// new reward is 100 - J(m) + 2 x pending(m) and differences in J are differences in value.
// For each group with 2 or more markings it reports:
//   - whether J differs inside the group (merged markings with different best futures);
//   - the regret of the best single action for the whole group, max over markings of Q(m, a) - J(m), minimised over
//     the actions a = (event, role); above 0 means no action is optimal for every marking of the group, so a policy
//     on the abstract view cannot be optimal there (a harmful merge);
//   - whether the group holds a marking on an optimal route from the initial marking (g(m) + J(m) = J(initial)).
// Also counts the reachable full states (3 bits per event: included, executed, pending) and abstract states.
//
// Usage (from node-adapter/):
//   npx tsx scripts/abstraction_check.ts <graph.xml> <out.json> [--w 0,0.5,1] [--default-duration X] [--no-roles]
//                                         [--max-states N] [--examples N]
import fs from "fs";
import { xmlToDCR } from "../../dcr-engine/src/graphConversion.js";
import { isEnabledS, executeS, isAcceptingS } from "../../dcr-engine/src/executionEngine.js";
import { copyMarking } from "../../dcr-engine/src/utility.js";
import type { DCRGraphS, Marking } from "../../dcr-engine/src/types.js";

const log = console.error;
console.log = () => {};

const argv = process.argv.slice(2);
const [xmlPath, outPath] = argv;
let ws = [0, 0.5, 1];
let defaultDuration: number | null = null;
let noRoles = false;
let maxStates = 2_000_000;
let nExamples = 3;
let variant = "enabled_pending";
for (let i = 2; i < argv.length; i++) {
  if (argv[i] === "--w") ws = argv[++i].split(",").map(Number);
  else if (argv[i] === "--default-duration") defaultDuration = Number(argv[++i]);
  else if (argv[i] === "--no-roles") noRoles = true;
  else if (argv[i] === "--max-states") maxStates = Number(argv[++i]);
  else if (argv[i] === "--examples") nExamples = Number(argv[++i]);
  else if (argv[i] === "--variant") variant = argv[++i];
}
// --variant: enabled_pending (default, the view of dcr_env.py), or a candidate refinement (not in dcr_env.py):
//   pending_executed:   also the executed bit of each included pending event (3 values instead of 2);
//   condition_executed: also the executed bit of each included event that is the source of a condition relation;
//   full_relevant:      not abstract: the full marking without the executed bits of events that are not the source
//                       of a condition (DCR semantics reads the executed bit only through conditions), so exact by
//                       construction; gives the size of the smallest view that is exact for every graph.
if (!["enabled_pending", "pending_executed", "condition_executed", "full_relevant"].includes(variant)) { log(`unknown --variant ${variant}`); process.exit(1); }
if (!outPath) {
  log("usage: abstraction_check.ts <graph.xml> <out.json> [--w 0,0.5,1] [--default-duration X] [--no-roles] [--max-states N] [--examples N] [--variant V]");
  process.exit(1);
}

const graph: DCRGraphS = xmlToDCR(fs.readFileSync(xmlPath, "utf-8"));
const events = Array.from(graph.events).sort();
const label = (e: string) => graph.labelMap[e] || e;
if (defaultDuration !== null) for (const e of events) if (graph.durationMap[e] === undefined) graph.durationMap[e] = defaultDuration;
const positive = (vals: number[]) => vals.filter(v => v > 0);
const maxCost = positive(Object.values(graph.costMap)).length === 0 ? 1 : Math.max(...positive(Object.values(graph.costMap)));
const maxDur = positive(Object.values(graph.durationMap)).length === 0 ? 1 : Math.max(...positive(Object.values(graph.durationMap)));
const roleNames = noRoles ? [] : Object.keys(graph.roleMultipliers || {}).sort();
const roles = roleNames.length ? roleNames : [""];
const conditionSources = new Set<string>();
for (const set of Object.values(graph.conditionsFor || {})) for (const e of set as Set<string>) conditionSources.add(e);

const encode = (m: Marking) => {
  let k = "";
  for (const e of events) k += String.fromCharCode(48 + (m.included.has(e) ? 1 : 0) + (m.executed.has(e) ? 2 : 0) + (m.pending.has(e) ? 4 : 0));
  return k;
};
const enabledOf = (m: Marking) => {
  graph.marking = m;
  return events.filter(e => isEnabledS(e, graph, graph.subProcessMap[e] ? graph.subProcessMap[e] : graph).enabled);
};
const accepting = (m: Marking) => { graph.marking = m; return isAcceptingS(graph, graph); };
const fire = (m: Marking, e: string) => { const n = copyMarking(m); graph.marking = n; executeS(e, graph); return n; };
const stepValues = (e: string, role: string) => {
  const mult = role ? graph.roleMultipliers[role] : undefined;
  const c = graph.costMap[e] ?? 0, d = graph.durationMap[e] ?? 0;
  return { cost: mult ? c * mult.costMultiplier : c, duration: mult ? d * mult.durationMultiplier : d };
};

class Heap {
  a: [number, number][] = [];
  push(x: [number, number]) {
    const a = this.a; a.push(x); let i = a.length - 1;
    while (i > 0) { const p = (i - 1) >> 1; if (a[p][0] <= a[i][0]) break; [a[p], a[i]] = [a[i], a[p]]; i = p; }
  }
  pop(): [number, number] | undefined {
    const a = this.a; if (!a.length) return undefined;
    const top = a[0], last = a.pop()!;
    if (a.length) {
      a[0] = last; let i = 0;
      for (;;) {
        const l = 2 * i + 1, r = l + 1; let s = i;
        if (l < a.length && a[l][0] < a[s][0]) s = l;
        if (r < a.length && a[r][0] < a[s][0]) s = r;
        if (s === i) break; [a[s], a[i]] = [a[i], a[s]]; i = s;
      }
    }
    return top;
  }
}

// ---- Enumerate the reachable markings. Node 0 is the initial marking before the first step (never terminal);
// every other node is a marking reached after at least one step, terminal if accepting.
type Node = { m: Marking; full: string; abs: string; enabled: string[]; terminal: boolean; succ: number[] };
const nodes: Node[] = [];
const byKey = new Map<string, number>();
const makeNode = (m: Marking, started: boolean): Node => {
  const enabled = enabledOf(m);
  const ip = events.filter(e => m.included.has(e) && m.pending.has(e));
  let abs = enabled.join(",") + "|" + ip.join(",");
  if (variant === "pending_executed") abs += "|" + ip.filter(e => m.executed.has(e)).join(",");
  if (variant === "condition_executed") abs += "|" + events.filter(e => conditionSources.has(e) && m.included.has(e) && m.executed.has(e)).join(",");
  if (variant === "full_relevant")
    abs = events.map(e => `${m.included.has(e) ? 1 : 0}${conditionSources.has(e) && m.executed.has(e) ? 1 : 0}${m.pending.has(e) ? 1 : 0}`).join("");
  return { m, full: encode(m), abs, enabled,
           terminal: started && accepting(m), succ: [] };
};
nodes.push(makeNode(copyMarking(graph.marking), false));
const t0 = Date.now();
for (let i = 0; i < nodes.length; i++) {
  const node = nodes[i];
  if (node.terminal) continue;
  for (const e of node.enabled) {
    const m2 = fire(node.m, e);
    const key = encode(m2);
    let id = byKey.get(key);
    if (id === undefined) {
      if (nodes.length >= maxStates) { log(`more than ${maxStates} reachable markings: stopped`); process.exit(2); }
      id = nodes.length; byKey.set(key, id); nodes.push(makeNode(m2, true));
    }
    node.succ.push(id);
  }
}
const N = nodes.length;
const fullStates = new Set(nodes.map(n => n.full)).size;
const absStates = new Set(nodes.map(n => n.abs)).size;
const deadEnds = nodes.filter(n => !n.terminal && n.enabled.length === 0).length;
log(`${xmlPath.split(/[\\/]/).pop()}: ${N} nodes, ${fullStates} full states, ${absStates} abstract states, ` +
    `${nodes.filter(n => n.terminal).length} accepting, ${deadEnds} without enabled events; ${(Date.now() - t0) / 1000} s`);

// Reverse edges once
const pred: [number, string][][] = Array.from({ length: N }, () => []);
for (let i = 0; i < N; i++) nodes[i].succ.forEach((j, k) => pred[j].push([i, nodes[i].enabled[k]]));

const groups = new Map<string, number[]>();
nodes.forEach((n, i) => { const g = groups.get(n.abs); if (g) g.push(i); else groups.set(n.abs, [i]); });

const EPS = 1e-9;
const describe = (i: number) => {
  const m = nodes[i].m;
  return { included: events.filter(e => m.included.has(e)).map(label), executed: events.filter(e => m.executed.has(e)).map(label),
           pending: events.filter(e => m.pending.has(e)).map(label) };
};
const diff = (a: number, b: number) => {
  const ma = nodes[a].m, mb = nodes[b].m, out: string[] = [];
  for (const e of events) {
    const fa = `${ma.included.has(e) ? "I" : "-"}${ma.executed.has(e) ? "X" : "-"}${ma.pending.has(e) ? "P" : "-"}`;
    const fb = `${mb.included.has(e) ? "I" : "-"}${mb.executed.has(e) ? "X" : "-"}${mb.pending.has(e) ? "P" : "-"}`;
    if (fa !== fb) out.push(`${label(e)}: ${fa} vs ${fb}`);
  }
  return out;
};

const analyse = (w: number) => {
  const cost = (e: string, role: string) => { const v = stepValues(e, role); return w * v.cost / maxCost + (1 - w) * v.duration / maxDur; };
  const evCost = new Map(events.map(e => [e, Math.min(...roles.map(r => cost(e, r)))]));
  // J: reverse Dijkstra from the accepting nodes
  const J = new Float64Array(N).fill(Infinity);
  let heap = new Heap();
  nodes.forEach((n, i) => { if (n.terminal) { J[i] = 0; heap.push([0, i]); } });
  for (let top = heap.pop(); top; top = heap.pop()) {
    const [d, j] = top; if (d > J[j]) continue;
    for (const [i, e] of pred[j]) { const nd = d + evCost.get(e)!; if (nd < J[i] - 1e-15) { J[i] = nd; heap.push([nd, i]); } }
  }
  // g: forward Dijkstra from the initial node (terminal nodes are not expanded)
  const g = new Float64Array(N).fill(Infinity); g[0] = 0; heap = new Heap(); heap.push([0, 0]);
  for (let top = heap.pop(); top; top = heap.pop()) {
    const [d, i] = top; if (d > g[i] || nodes[i].terminal) continue;
    nodes[i].succ.forEach((j, k) => { const nd = d + evCost.get(nodes[i].enabled[k])!; if (nd < g[j] - 1e-15) { g[j] = nd; heap.push([nd, j]); } });
  }
  const J0 = J[0];
  const onPath = (i: number) => Number.isFinite(J[i]) && Math.abs(g[i] + J[i] - J0) < 1e-7;
  const Q = (i: number, k: number, role: string) => cost(nodes[i].enabled[k], role) + J[nodes[i].succ[k]];

  let mergedAccepting = 0, merged = 0, differ = 0, harmful = 0, harmfulOnPath = 0, differOnPath = 0, mixedDead = 0, markingsInHarmful = 0;
  let maxRegret = 0;
  const harmfulList: any[] = [];
  const policy = new Map<string, [number, string]>(); // abstract state -> best shared action (index into enabled, role)
  const bestShared = (ids: number[]): [number, number, string] => {
    let best = Infinity, bk = -1, br = "";
    for (let k = 0; k < nodes[ids[0]].enabled.length; k++) for (const role of roles) {
      let worst = 0;
      for (const i of ids) worst = Math.max(worst, Q(i, k, role) - J[i]);
      if (worst < best) { best = worst; bk = k; br = role; }
    }
    return [best, bk, br];
  };
  for (const [abs, ids] of groups) {
    const liveIds = ids.filter(i => Number.isFinite(J[i]) && !nodes[i].terminal);
    if (liveIds.length) { const [, k, r] = bestShared(liveIds); policy.set(abs, [k, r]); }
  }
  for (const [abs, ids] of groups) {
    if (ids.length < 2) continue;
    if (ids.every(i => nodes[i].terminal)) { mergedAccepting++; continue; } // all accepting: J = 0, the episode has ended
    merged++;
    const live = ids.filter(i => Number.isFinite(J[i]));
    if (live.length && live.length < ids.length) mixedDead++;
    if (live.length < 2) { if (live.length && live.length < ids.length) differ++; continue; }
    const Js = live.map(i => J[i]);
    const spread = Math.max(...Js) - Math.min(...Js);
    const path = ids.some(onPath);
    if (spread > EPS || live.length < ids.length) { differ++; if (path) differOnPath++; }
    if (nodes[live[0]].terminal) continue; // accepting markings: the episode has ended, no action
    // Best shared action: the enabled events (and so the actions) are the same for the whole group
    const [best, bk, br] = bestShared(live);
    const bestAction = label(nodes[live[0]].enabled[bk]) + (br ? `/${br}` : "");
    if (best > EPS) {
      harmful++; markingsInHarmful += ids.length; if (path) harmfulOnPath++;
      maxRegret = Math.max(maxRegret, best);
      const lo = live[Js.indexOf(Math.min(...Js))], hi = live[Js.indexOf(Math.max(...Js))];
      const optimalActions = (i: number) => {
        const out: string[] = [];
        nodes[i].enabled.forEach((e, k) => roles.forEach(r => { if (Q(i, k, r) - J[i] < EPS) out.push(label(e) + (r ? `/${r}` : "")); }));
        return out;
      };
      harmfulList.push({ regret: best, bestSharedAction: bestAction, markings: ids.length, onOptimalRoute: path,
                         enabled: nodes[lo].enabled.map(label), includedPending: describe(lo).pending.filter(p => describe(lo).included.includes(p)),
                         lowJ: { J: J[lo], optimalActions: optimalActions(lo), onOptimalRoute: onPath(lo) },
                         highJ: { J: J[hi], optimalActions: optimalActions(hi), onOptimalRoute: onPath(hi) },
                         difference: diff(lo, hi) });
    }
  }
  // Follow the deterministic policy "best shared action per abstract state" from the initial marking: an achievable
  // value for a policy on this view (an upper bound on the best such policy's objective).
  let pol = 0, at = 0, polSteps = 0;
  const seen = new Set<number>();
  while (!nodes[at].terminal) {
    const a = policy.get(nodes[at].abs);
    if (!a || seen.has(at)) { pol = Infinity; break; }
    seen.add(at);
    pol += cost(nodes[at].enabled[a[0]], a[1]); at = nodes[at].succ[a[0]]; polSteps++;
  }
  harmfulList.sort((a, b) => (Number(b.onOptimalRoute) - Number(a.onOptimalRoute)) || b.regret - a.regret);
  const res = { w, J0, greedyAbstractPolicy: { objective: pol, steps: polSteps, gap: pol - J0 }, mergedAcceptingOnly: mergedAccepting, merged, mergedWithDifferentJ: differ, differentJOnOptimalRoute: differOnPath, mixedDeadEnd: mixedDead,
                harmful, harmfulOnOptimalRoute: harmfulOnPath, markingsInHarmful, maxRegret,
                reachableOnOptimalRoute: nodes.filter((_, i) => onPath(i)).length, examples: harmfulList.slice(0, nExamples) };
  log(`w=${w}: J0 ${J0.toFixed(4)}; merged groups ${merged} (+${mergedAccepting} of accepting markings only), different J ${differ} (${differOnPath} on an optimal route), ` +
      `no shared optimal action ${harmful} (${harmfulOnPath} on an optimal route), max regret ${maxRegret.toFixed(4)}; ` +
      `best-shared-action policy ${pol.toFixed(4)} (gap ${(pol - J0).toFixed(4)})`);
  for (const x of res.examples)
    log(`   regret ${x.regret.toFixed(4)}, ${x.markings} markings, route ${x.onOptimalRoute}; best shared ${x.bestSharedAction}; ` +
        `J ${x.lowJ.J.toFixed(4)} [${x.lowJ.optimalActions.join(" ")}] vs ${x.highJ.J.toFixed(4)} [${x.highJ.optimalActions.join(" ")}]; ${x.difference.join("; ")}`);
  return { res, J };
};

const sizes = Array.from(groups.values()).map(g => g.length);
const result = { graph: xmlPath.split(/[\\/]/).pop(), maxCost, maxDuration: maxDur, roles: roleNames, defaultDuration, noRoles,
                 nodes: N, fullStates, abstractStates: absStates, accepting: nodes.filter(n => n.terminal).length, deadEnds,
                 largestGroup: Math.max(...sizes), groupsWith2Plus: sizes.filter(s => s >= 2).length,
                 variant, byWeight: [] as any[], splitByFuture: 0, seconds: 0 };
const runs = ws.map(analyse);
result.byWeight = runs.map(r => r.res);
// Abstract states after splitting each group by its markings' best futures (J at every weight, rounded)
result.splitByFuture = new Set(nodes.map((n, i) => n.abs + "#" + runs.map(r => Number.isFinite(r.J[i]) ? r.J[i].toFixed(9) : "inf").join(","))).size;
log(`abstract states after splitting groups by best future: ${result.splitByFuture} (full ${fullStates}, abstract ${absStates})`);
result.seconds = (Date.now() - t0) / 1000;
fs.writeFileSync(outPath, JSON.stringify(result, null, 1));
