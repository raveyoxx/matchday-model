// Match predictor: online-learning Poisson goals model (Dixon-Coles style) with pre-match
// features, a reward system and a walk-forward mode that predicts every match before kickoff.
// Runs in the browser and in Node.
(function (root) {
  const MAXG = 8;
  const FEATS = ['Chance creation form (xG)', 'Opponent chances conceded (xG)', 'Finishing luck (goals − xG)', 'Points form gap', 'Rest days', 'Opponent rest days', 'Fixture congestion', 'Opponent congestion', 'Red card last match', 'Shots on target form', 'Referee goal rate', 'Opponent red card last match'];
  // Explanation groups: which raw factors make up each plain-language reason
  const GROUPS = [['home', 'Home advantage', ['home']], ['att', 'Attack quality', ['att']], ['def', 'Defensive quality', ['def']], ['lg', 'League strength', ['lg']], ['form', 'Recent form (xG, shots, points)', ['f0', 'f1', 'f3', 'f9']], ['luck', 'Finishing luck cooling off', ['f2']], ['rest', 'Rest and fixture congestion', ['f4', 'f5', 'f6', 'f7']], ['red', 'Red cards last match', ['f8', 'f11']], ['ref', 'Referee', ['f10']]];
  const REWARD = { outcome: 1, exact: 3, wrong: -1, retryFix: 0.5 };
  const sig = x => 1 / (1 + Math.exp(-x));
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

  function pois(l) { const p = new Float64Array(MAXG + 1); p[0] = Math.exp(-l); for (let k = 1; k <= MAXG; k++) p[k] = p[k - 1] * l / k; return p; }
  function grid(lh, la, rho) {
    const ph = pois(lh), pa = pois(la); let H = 0, D = 0, A = 0, tot = 0;
    const M = [];
    for (let i = 0; i <= MAXG; i++) {
      M.push(new Float64Array(MAXG + 1));
      for (let j = 0; j <= MAXG; j++) {
        let tau = 1; if (i === 0 && j === 0) tau = 1 - lh * la * rho; else if (i === 0 && j === 1) tau = 1 + lh * rho; else if (i === 1 && j === 0) tau = 1 + la * rho; else if (i === 1 && j === 1) tau = 1 - rho;
        const p = ph[i] * pa[j] * Math.max(tau, 0); M[i][j] = p; tot += p;
        if (i > j) H += p; else if (i === j) D += p; else A += p;
      }
    }
    return { H: H / tot, D: D / tot, A: A / tot, M, tot };
  }
  // Expected goals implied by bookmaker odds: solve for the two Poisson means that reproduce
  // the market's home-win, away-win and over-2.5 probabilities (least squares, Gauss-Newton).
  function implied(pH, pA, pO) {
    const f = (s, u) => {
      const ph = pois(Math.exp(s)), pa = pois(Math.exp(u)); let H = 0, A = 0, U = 0;
      for (let i = 0; i <= MAXG; i++) for (let j = 0; j <= MAXG; j++) { const p = ph[i] * pa[j]; if (i > j) H += p; else if (i < j) A += p; if (i + j <= 2) U += p; }
      return [H - pH, A - pA, pO != null ? (1 - U) - pO : 0];
    };
    let s = Math.log(1.45), u = Math.log(1.15);
    for (let it = 0; it < 30; it++) {
      const e = 1e-4, r = f(s, u), rs = f(s + e, u), ru = f(s, u + e);
      let a11 = 0, a12 = 0, a22 = 0, b1 = 0, b2 = 0;
      for (let k = 0; k < 3; k++) { const j1 = (rs[k] - r[k]) / e, j2 = (ru[k] - r[k]) / e; a11 += j1 * j1; a12 += j1 * j2; a22 += j2 * j2; b1 -= j1 * r[k]; b2 -= j2 * r[k]; }
      const det = a11 * a22 - a12 * a12; if (Math.abs(det) < 1e-14) break;
      const ds = clamp((b1 * a22 - b2 * a12) / det, -0.5, 0.5), du = clamp((a11 * b2 - a12 * b1) / det, -0.5, 0.5);
      s = clamp(s + ds, -2.5, 1.6); u = clamp(u + du, -2.5, 1.6);
      if (Math.abs(ds) + Math.abs(du) < 1e-7) break;
    }
    return [Math.exp(s), Math.exp(u)];
  }

  function create(data, opt = {}) {
    const o = Object.assign({ lrTeam: 0.08, lrGlobal: 0.004, lrW: 0.003, decay: 0.12, wGoals: 1, wXg: 1, wMkt: 2, rewardShaping: true, holdDays: 21, useOdds: false, rule: 'points' }, opt);
    const C = data.cols, ix = Object.fromEntries(C.map((k, i) => [k, i]));
    const matches = data.matches.map((r, i) => {
      const m = { i }; for (const k of C) m[k] = r[ix[k]]; m.t *= 6e4;
      if (m.pH != null && m.mh == null) { const [a, b] = implied(m.pH, m.pA, m.pO); m.mh = a; m.ma = b; }
      return m;
    });
    const nT = data.teams.length, F = FEATS.length;
    const last = matches.at(-1).t, split = last - o.holdDays * 864e5;
    const nTrain = matches.findIndex(m => m.t > split);
    let G, S;

    function resetGlobals() { G = { base: {}, home: {}, lg: { OTH: -0.35 }, w: new Float64Array(F), rho: -0.06, mix: 0, cup: { EL: 1, ECL: 1, UCL: 1 } }; }
    function resetSeason() {
      S = { att: new Float64Array(nT), def: new Float64Array(nT), sA: new Float64Array(nT), sD: new Float64Array(nT), fin: new Float64Array(nT), pts: new Float64Array(nT), sot: new Float64Array(nT), lastT: new Float64Array(nT), prevT: new Float64Array(nT), lastRed: new Uint8Array(nT), n: new Uint16Array(nT), lgAvg: {}, lgSot: {}, ref: {}, refAvg: 2.7 };
      for (let t = 0; t < nT; t++) if (data.teamLeague[t] === 'OTH') { S.att[t] = -0.05; S.def[t] = -0.05; }
    }
    resetGlobals(); resetSeason();

    const lgOf = t => data.teamLeague[t];
    const base = c => G.base[c] ?? (G.base[c] = Math.log(1.35));
    const home = c => G.home[c] ?? (G.home[c] = 0.15);
    const lgOff = l => G.lg[l] ?? (G.lg[l] = 0);
    const isCup = c => !!G.cup[c];

    function feats(X, Y, m) {
      const days = d => clamp((m.t - S.lastT[d]) / 864e5, 0, 10);
      const rest = d => S.lastT[d] ? (Math.min(days(d), 7) - 4) / 3 : 0;
      const cong = d => (S.lastT[d] && days(d) < 8 ? 1 : 0) + (S.prevT[d] && (m.t - S.prevT[d]) / 864e5 < 8 ? 1 : 0);
      const rg = m.ref != null && m.ref >= 0 && S.ref[m.ref] ? (S.ref[m.ref].g / S.ref[m.ref].n - S.refAvg) * Math.min(1, S.ref[m.ref].n / 8) : 0;
      return [S.sA[X], S.sD[Y], S.fin[X], (S.pts[X] - S.pts[Y]) / 3, rest(X), rest(Y), cong(X) / 2, cong(Y) / 2, S.lastRed[X], S.sot[X] / 4, rg / 2, S.lastRed[Y]];
    }
    function lambdas(m) {
      const cup = isCup(m.c), fh = feats(m.h, m.a, m), fa = feats(m.a, m.h, m);
      let zh = base(m.c) + home(m.c) + S.att[m.h] - S.def[m.a], za = base(m.c) + S.att[m.a] - S.def[m.h];
      if (cup) { const d = lgOff(lgOf(m.h)) - lgOff(lgOf(m.a)); zh += d; za -= d; }
      for (let k = 0; k < F; k++) { zh += G.w[k] * fh[k]; za += G.w[k] * fa[k]; }
      zh = clamp(zh, -2.5, 1.6); za = clamp(za, -2.5, 1.6);
      return { lh: Math.exp(zh), la: Math.exp(za), fh, fa, cup };
    }
    // The score pick maximises expected points under the reward rules:
    // E[points] = 3·P(exact) + 1·(P(result) − P(exact)) − 1·(1 − P(result)) = 2·P(exact) + 2·P(result) − 1
    function choose(p, g) {
      if (o.rule === 'points') {
        let best = -1, sc = [1, 1];
        for (let i = 0; i <= 6; i++) for (let j = 0; j <= 6; j++) { const v = p[i > j ? 0 : i === j ? 1 : 2] + g.M[i][j] / g.tot; if (v > best) { best = v; sc = [i, j]; } }
        return { sc, pick: sc[0] > sc[1] ? 'H' : sc[0] === sc[1] ? 'D' : 'A' };
      }
      const pick = p[0] >= p[1] && p[0] >= p[2] ? 'H' : p[2] >= p[1] ? 'A' : 'D';
      let b = -1, sc = [1, 1]; const ok = (i, j) => pick === 'H' ? i > j : pick === 'A' ? i < j : i === j;
      for (let i = 0; i <= 6; i++) for (let j = 0; j <= 6; j++) if (ok(i, j) && g.M[i][j] > b) { b = g.M[i][j]; sc = [i, j]; }
      return { sc, pick };
    }
    function predict(m) {
      const L = lambdas(m), g = grid(L.lh, L.la, G.rho);
      let p = [g.H, g.D, g.A];
      const mk = m.pH != null ? [m.pH, m.pD, m.pA] : null, mx = sig(G.mix);
      if (o.useOdds && mk) p = p.map((v, k) => (1 - mx) * v + mx * mk[k]);
      const { sc, pick } = choose(p, g);
      return { p, model: [g.H, g.D, g.A], market: mk, mix: o.useOdds && mk ? mx : 0, pick, score: sc, lh: L.lh, la: L.la, L, g };
    }
    const res = m => m.hg > m.ag ? 'H' : m.hg < m.ag ? 'A' : 'D';

    function learn(m, P, scale) {
      const { L } = P;
      // learning target: a blend of real goals, expected goals (xG) and the goals the odds implied
      let W = o.wGoals, yh = o.wGoals * m.hg, ya = o.wGoals * m.ag;
      if (m.hx != null) { const w = m.xp ? o.wXg * 0.45 : o.wXg; W += w; yh += w * m.hx; ya += w * m.ax; }
      if (m.mh != null && o.wMkt > 0) { W += o.wMkt; yh += o.wMkt * m.mh; ya += o.wMkt * m.ma; }
      yh /= W; ya /= W;
      const eh = L.lh - yh, ea = L.la - ya; // gradient of the Poisson loss w.r.t. log expected goals
      const lr = o.lrTeam * scale, lg = o.lrGlobal * scale;
      S.att[m.h] -= lr * eh; S.def[m.a] += lr * eh; S.att[m.a] -= lr * ea; S.def[m.h] += lr * ea;
      G.base[m.c] -= lg * (eh + ea) * 0.5; G.home[m.c] -= lg * eh;
      if (L.cup) { const lh = lgOf(m.h), la = lgOf(m.a); if (lh !== la) { G.lg[lh] = lgOff(lh) - lg * 4 * (eh - ea); G.lg[la] = lgOff(la) + lg * 4 * (eh - ea); } }
      for (let k = 0; k < F; k++) G.w[k] -= o.lrW * scale * (eh * L.fh[k] + ea * L.fa[k]);
      if (P.market) { const k = 'HDA'.indexOf(res(m)), mx = sig(G.mix); G.mix += 0.02 * ((P.market[k] - P.model[k]) / Math.max((1 - mx) * P.model[k] + mx * P.market[k], 1e-6)) * mx * (1 - mx); }
      if (m.hg <= 1 && m.ag <= 1) {
        const r = G.rho, a = L.lh, b = L.la; let d;
        if (m.hg === 0 && m.ag === 0) d = -a * b / (1 - a * b * r); else if (m.hg === 0) d = a / (1 + a * r); else if (m.ag === 0) d = b / (1 + b * r); else d = -1 / (1 - r);
        G.rho = clamp(G.rho + 0.0015 * d, -0.2, 0.05);
      }
    }
    function updateState(m) {
      const dk = o.decay, both = [[m.h, m.hg, m.ag, m.hx, m.ax, m.hst, m.hr], [m.a, m.ag, m.hg, m.ax, m.hx, m.ast, m.ar]];
      const lgA = S.lgAvg[m.c] ?? 1.35, lgS = S.lgSot[m.c] ?? 4.3;
      for (const [X, gf, ga, xf, xa, sot, red] of both) {
        const fx = xf ?? gf, fa = xa ?? ga, k = S.n[X] < 4 ? 0.3 : dk;
        S.sA[X] += k * ((fx - lgA) - S.sA[X]); S.sD[X] += k * ((fa - lgA) - S.sD[X]);
        if (xf != null) S.fin[X] += k * ((gf - xf) - S.fin[X]);
        S.pts[X] += k * ((gf > ga ? 3 : gf === ga ? 1 : 0) - 1.37 - S.pts[X]);
        if (sot != null) S.sot[X] += k * ((sot - lgS) - S.sot[X]);
        S.prevT[X] = S.lastT[X]; S.lastT[X] = m.t; S.lastRed[X] = red ? 1 : 0; S.n[X]++;
      }
      S.lgAvg[m.c] = lgA + 0.02 * (((m.hx ?? m.hg) + (m.ax ?? m.ag)) / 2 - lgA);
      if (m.hst != null) S.lgSot[m.c] = lgS + 0.02 * ((m.hst + m.ast) / 2 - lgS);
      if (m.ref != null && m.ref >= 0) { const r = S.ref[m.ref] ||= { g: 0, n: 0 }; r.g += m.hg + m.ag; r.n++; S.refAvg += 0.01 * (m.hg + m.ag - S.refAvg); }
    }
    function shape(hit, exact) { return o.rewardShaping ? (exact ? 0.8 : hit ? 0.9 : 1.25) : 1; }

    // One match: guess -> reveal -> reward -> learn -> retry. quick=true skips the bookkeeping.
    function step(i, quick) {
      const m = matches[i], P = predict(m), r = res(m);
      const hit = P.pick === r, exact = P.score[0] === m.hg && P.score[1] === m.ag;
      if (quick) { learn(m, P, shape(hit, exact)); updateState(m); return null; }
      let reward = exact ? REWARD.exact : hit ? REWARD.outcome : REWARD.wrong;
      const k = 'HDA'.indexOf(r), ll = -Math.log(Math.max(P.p[k], 1e-9));
      const cum = [P.p[0], P.p[0] + P.p[1]], ac = [r === 'H' ? 1 : 0, r === 'A' ? 0 : 1];
      const rps = ((cum[0] - ac[0]) ** 2 + (cum[1] - ac[1]) ** 2) / 2;
      learn(m, P, shape(hit, exact));
      let retry = null;
      if (!hit) { const R = predict(m); retry = { pick: R.pick, p: R.p, score: R.score, fixed: R.pick === r }; if (retry.fixed) reward += REWARD.retryFix; }
      updateState(m);
      return { i, m, P, r, hitOutcome: hit, exact, reward, ll, rps, retry };
    }
    function runRange(a, b, cb) { const out = []; for (let i = a; i < b; i++) { const s = step(i); out.push(s); cb && cb(s); } return out; }
    const mktPick = m => { const p = [m.pH, m.pD, m.pA]; return 'HDA'[p.indexOf(Math.max(...p))]; };
    const summary = rs => {
      const n = rs.length || 1, mk = rs.filter(s => s.m.pH != null);
      return { n: rs.length, acc: rs.filter(s => s.hitOutcome).length / n, exact: rs.filter(s => s.exact).length / n, ll: rs.reduce((a, s) => a + s.ll, 0) / n, rps: rs.reduce((a, s) => a + s.rps, 0) / n, reward: rs.reduce((a, s) => a + s.reward, 0), marketAcc: mk.filter(s => mktPick(s.m) === s.r).length / (mk.length || 1), nMarket: mk.length };
    };
    // Demo protocol: several passes over all but the final weeks, then a blind test on them.
    function train(epochs = 4, onEpoch) {
      resetGlobals(); const hist = [];
      for (let e = 0; e < epochs; e++) { resetSeason(); const rs = runRange(0, nTrain); const s = summary(rs); hist.push(s); onEpoch && onEpoch(e, s, rs); }
      const test = runRange(nTrain, matches.length);
      return { hist, test, testSummary: summary(test) };
    }
    // Live protocol: every `stepDays` the model is retrained from scratch (several passes) on all
    // matches played so far; in between it predicts each match before kickoff, then learns from it.
    function walkForward(stepDays = 7, epochs = 3, cb) {
      const N = matches.length, t0 = matches[0].t, span = stepDays * 864e5, log = new Array(N);
      let i = 0, k = 0, lastRetrain = 0; resetGlobals(); resetSeason();
      while (i < N) {
        const end = t0 + (k + 1) * span;
        if (i > lastRetrain) { resetGlobals(); for (let e = 0; e < epochs; e++) { resetSeason(); for (let j = 0; j < i; j++) step(j, true); } lastRetrain = i; }
        while (i < N && matches[i].t < end) { log[i] = step(i); i++; }
        k++; cb && cb(i / N);
      }
      return log;
    }
    function factors(m) {
      const L = lambdas(m), raw = { home: home(m.c), att: S.att[m.h] - S.att[m.a], def: S.def[m.h] - S.def[m.a], lg: L.cup ? 2 * (lgOff(lgOf(m.h)) - lgOff(lgOf(m.a))) : 0 };
      for (let k = 0; k < F; k++) raw['f' + k] = G.w[k] * (L.fh[k] - L.fa[k]);
      return GROUPS.map(([key, , parts]) => [key, parts.reduce((a, p) => a + raw[p], 0)]);
    }
    function predictFixture(f) { const m = { t: f[0] * 6e4, c: f[1], h: f[2], a: f[3], ref: -1, pH: f[4] ?? null, pD: f[5] ?? null, pA: f[6] ?? null }; return predict(m); }
    // Team news nudges: shift log expected goals by dh (home) and da (away), then re-pick the score.
    function adjust(P, dh, da) {
      const lh = clamp(P.lh * Math.exp(dh), 0.05, 6), la = clamp(P.la * Math.exp(da), 0.05, 6), g = grid(lh, la, G.rho);
      const p = [g.H, g.D, g.A], { sc, pick } = choose(p, g);
      return { p, model: p, market: null, mix: 0, pick, score: sc, lh, la, L: P.L, g };
    }
    function ratings() { return data.teams.map((n, t) => ({ t, n, lg: lgOf(t), att: S.att[t] + lgOff(lgOf(t)), def: S.def[t] + lgOff(lgOf(t)), form: S.pts[t], games: S.n[t] })); }
    return { matches, nTrain, step, train, walkForward, predict, predictFixture, adjust, factors, summary, resetGlobals, resetSeason, runRange, ratings, G: () => G, S: () => S, FEATS, GROUPS, REWARD, opts: o };
  }
  root.MatchModel = { create, grid, implied, FEATS, GROUPS, REWARD };
  if (typeof module !== 'undefined') module.exports = root.MatchModel;
})(typeof window !== 'undefined' ? window : globalThis);
