// Browser version of the trained pipeline: same preprocessing, quantised trees.
(function (root) {
  const seen = (x) => x !== null && x !== undefined && x !== "unknown";
  function derive(r) {
    const d = Object.assign({}, r);
    d.prev_contacted = r.pdays !== 999 ? 1 : 0;
    d.life_stage = r.age <= 25 ? "youth" : r.age <= 59 ? "working" : "senior";
    d.loan_burden = (r.housing === "yes" ? 1 : 0) + (r.loan === "yes" ? 1 : 0);
    d.contact_fatigue = Math.log1p(r.campaign);
    return d;
  }
  function encode(model, row) {
    const d = derive(row);
    return model.features.map((f) => {
      let v = d[f.c];
      if (f.t === "cat") {
        if (f.c === "default" ? v == null : !seen(v)) v = f.d;
        return v === f.v ? 1 : 0;
      }
      if (f.t === "ord") v = f.o.indexOf(seen(v) ? v : f.d);
      if (f.t === "raw") return v;
      if (f.lo !== undefined) v = Math.min(f.hi, Math.max(f.lo, v));
      return (v - f.m) / f.s;
    });
  }
  function predict(model, row) {
    const x = encode(model, row);
    let s = model.base;
    for (const [feat, val, left, right] of model.trees) {
      let n = 0;
      while (feat[n] >= 0) n = x[feat[n]] <= val[n] ? left[n] : right[n];
      s += val[n] * model.scale;
    }
    return 1 / (1 + Math.exp(-s));
  }
  root.Sanchay = { predict, encode };
  if (typeof module !== "undefined") module.exports = root.Sanchay;
})(typeof window !== "undefined" ? window : globalThis);
