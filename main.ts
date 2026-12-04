// Undervisited Radar: rank the next Roblox breakout.
// Reads one snapshot JSON from /input/<id>.in (or argv[2]) and writes
// {"ranked": [ids...]} to /output/<id>.out (or argv[3]).
// Offline, deterministic, Node stdlib only. No network, clock, or randomness.
//
// Method (fitted by me on the 12 public practice snapshots):
//   1. Week-dead gate: if the whole platform is flat/down (day-14 total < 1.08x
//      day-1 total AND last-7-days total < 1.08x first-7-days total), answer []
//      -- no-breakout weeks separate cleanly on both ratios in practice.
//   2. Otherwise rank eligible games (visits < 25000, age < 60 days) by a
//      logistic model over growth/quality features: recent level, steady
//      exponential growth (log-linear slope over nonzero days, with R^2
//      shrunk by evidence), consistency of day-over-day gains, favorites
//      share, session length, age, spike penalty, and a projection of
//      30-day visits vs the 100k breakout bar. Old games (>= 60 days) never
//      broke out in practice, so they are excluded outright.
//   3. Keep top-k by inferred week type (platform day-14/day-1 ratio):
//      quiet 3, normal 6, viral 10 -- extra picks past the breakout count
//      dilute the DCG score, so quiet weeks stay short.
import * as fs from "node:fs";
import * as path from "node:path";

// Logistic weights fitted on the 12 practice snapshots (gradient descent,
// L2 lambda 3). Feature order is defined in `features()` below.
const W: number[] = [
  0.11253, 0.427339, 0.003782, -0.028125, 0.126894, 0.24784, 0.282312,
  0.27945, -0.189374, 0.120763, -0.125953, 0.008566, 0.173569, 0.589271,
  0.188254, -0.171864, 0.143914, 0.161552,
];
const B: number = -4.278346;
const MU: number[] = [
  4.712229, 4.576187, 0.017163, 0.009119, 0.361765, 0.434624, 0.052467,
  2.459892, 3.572775, 0.143656, 0.540603, 1.182269, 0.110592, 0.007507,
  0.837153, 0.089845, -2.551394, -2.484519,
];
const SD: number[] = [
  1.546112, 1.469094, 0.093938, 0.018863, 0.32726, 0.189707, 0.029847,
  0.620091, 1.581743, 0.35074, 0.516917, 0.489785, 0.544576, 0.058245,
  2.08066, 0.193212, 1.850775, 1.154972,
];

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] : (s[m - 1] + s[m]) / 2;
}

// Least-squares fit of y = a*x + b; returns [slope, rSquared].
function linfit(xs: number[], ys: number[]): [number, number] {
  const n = xs.length;
  if (n < 2) return [0, 0];
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    mx += xs[i];
    my += ys[i];
  }
  mx /= n;
  my /= n;
  let sxx = 0;
  let sxy = 0;
  let sst = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    sxx += dx * dx;
    sxy += dx * dy;
    sst += dy * dy;
  }
  const slope = sxx === 0 ? 0 : sxy / sxx;
  let ssr = 0;
  for (let i = 0; i < n; i++) {
    const pred = my + slope * (xs[i] - mx);
    const r = ys[i] - pred;
    ssr += r * r;
  }
  const r2 = sst === 0 ? 0 : 1 - ssr / sst;
  return [slope, r2];
}

function features(g: Game): number[] {
  const dv = g.daily_visits;
  const nzIdx: number[] = [];
  const nz: number[] = [];
  for (let i = 0; i < dv.length; i++) {
    if (dv[i] > 0) {
      nzIdx.push(i);
      nz.push(dv[i]);
    }
  }
  const nNz = nz.length;
  const med = median(nz);
  const last3 = dv.slice(-3);
  const m3 = last3.reduce((a, b) => a + b, 0) / Math.max(1, last3.length);
  const last7 = dv.slice(-7);
  const m7 = last7.reduce((a, b) => a + b, 0) / Math.max(1, last7.length);
  const [slopeNz, r2Nz] = linfit(nzIdx, nz.map((v) => Math.log1p(v)));
  // R^2 from 2 points is vacuous (a line always fits); shrink by evidence.
  const r2s = r2Nz * clamp((nNz - 2) / 4, 0, 1);
  const [slope7] = linfit(
    last7.map((_, i) => i),
    last7.map((v) => Math.log1p(v)),
  );
  let ups = 0;
  for (let i = 1; i < last7.length; i++) if (last7[i] > last7[i - 1]) ups++;
  const cons = last7.length > 1 ? ups / (last7.length - 1) : 0;
  const fav = g.visits > 0 ? (g.favorites ?? 0) / g.visits : 0;
  const age = g.days_since_release ?? 1;
  const last = dv.length > 0 ? dv[dv.length - 1] : 0;
  const lm3 = Math.log1p(m3);
  const sNzC = clamp(slopeNz, -0.2, 0.45);
  const s7c = clamp(slope7, -0.2, 0.45);
  const mx = dv.length > 0 ? Math.max(...dv) : 0;
  const logSpike = m3 > 0 ? Math.log(mx / m3) : 3;
  // 30-day projection: compound the recent growth rate (capped) for 20 days,
  // then flat for the last 10 days, vs the visits still needed to reach 100k.
  const r = clamp(slopeNz, 0, 0.25);
  let gf = 0;
  for (let k = 1; k <= 20; k++) gf += Math.pow(1 + r, k);
  gf += 10 * Math.pow(1 + r, 20);
  const need = Math.max(1, 100000 - (g.visits ?? 0));
  const proj = m3 * gf;
  const logRatio = Math.log(clamp(proj / need, 0.01, 10));
  const flat = Math.log(clamp(((g.visits ?? 0) + 30 * m3) / 100000, 0.01, 10));
  return [
    lm3,
    Math.log1p(med),
    sNzC,
    sNzC * sNzC,
    r2s,
    cons,
    fav,
    Math.log(Math.max(g.avg_session_min ?? 0, 0.1)),
    Math.log(Math.max(age, 1)),
    age <= 5 ? 1 : 0,
    logSpike,
    m7 > 0 ? m3 / m7 : 1,
    sNzC * lm3,
    sNzC * r2s,
    age <= 5 ? Math.log1p(last) : 0,
    s7c,
    logRatio,
    flat,
  ];
}

function breakoutProb(g: Game): number {
  const f = features(g);
  let z = B;
  for (let i = 0; i < W.length; i++) z += W[i] * ((f[i] - MU[i]) / SD[i]);
  z = clamp(z, -30, 30);
  return 1 / (1 + Math.exp(-z));
}

function weekType(games: Game[]): string {
  let t1 = 0;
  let t14 = 0;
  let first7 = 0;
  let last7 = 0;
  for (const g of games) {
    const dv = g.daily_visits;
    if (dv.length === 0) continue;
    t1 += dv[0];
    t14 += dv[dv.length - 1];
    const half = Math.floor(dv.length / 2);
    for (let i = 0; i < dv.length; i++) {
      if (i < half) first7 += dv[i];
      else last7 += dv[i];
    }
  }
  if (t14 < 1.08 * t1 && last7 < 1.08 * first7) return "dead";
  const ratio = t1 > 0 ? t14 / t1 : 1;
  if (ratio < 1.3) return "quiet";
  if (ratio < 1.7) return "normal";
  return "viral";
}

function main(): void {
  let inPath = process.argv[2] || "";
  let outPath = process.argv[3] || "";
  if (!inPath) {
    const files = fs
      .readdirSync("/input")
      .filter((f) => f.endsWith(".in"))
      .sort();
    if (files.length === 0) throw new Error("no .in file under /input");
    inPath = path.join("/input", files[0]);
    outPath = path.join(
      "/output",
      files[0].replace(/\.in$/, ".out"),
    );
  }
  if (!outPath) {
    const base = path.basename(inPath).replace(/\.in$/, ".out");
    outPath = path.join("/output", base);
  }
  const snap = JSON.parse(fs.readFileSync(inPath, "utf8")) as {
    games: Game[];
  };
  const games = snap.games || [];
  const type = weekType(games);
  let ranked: string[] = [];
  if (type !== "dead") {
    const k = type === "quiet" ? 3 : type === "normal" ? 6 : 10;
    const scored: [number, string][] = [];
    for (const g of games) {
      if (g.visits >= 25000) continue;
      if (g.days_since_release >= 60) continue;
      scored.push([breakoutProb(g), g.id]);
    }
    scored.sort((a, b) => b[0] - a[0] || (a[1] < b[1] ? -1 : 1));
    ranked = scored.slice(0, k).map((s) => s[1]);
  }
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify({ ranked }) + "\n", "utf8");
}

main();
