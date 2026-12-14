// Frozen before testing on 41001–41064. See research/grand/phase5.md.
(function (root) {
  const plan = Object.freeze(["05", 10, 28, 9, 5]);
  if (typeof module === "undefined") root.CycleFinalist = plan;
  else module.exports = plan;
})(globalThis);
