(function (root) {
  "use strict";
  const { mode } = typeof module === "undefined" ? root.Cycles : require("./cycles.js");
  const discovery = ["045", 10, 40, 6, 4];
  function alternatives(best) {
    const [group, stop, restart] = best;
    const farm = +group[0];
    const total = Array.from({ length: 109 - restart }, (_, i) => restart + i).filter(
      (t) => mode(best, farm, t) === "press",
    ).length;
    return {
      staff: "staff",
      split: "split",
      discovery,
      hold: [group, stop, restart, 109, 0],
      block: [group, stop, restart, 109, total],
      continuous: [group, stop, restart, 109, 109],
      selected: best,
    };
  }

  const api = { discovery, alternatives };
  if (typeof module === "undefined") root.CyclePresets = api;
  else module.exports = api;
})(globalThis);
