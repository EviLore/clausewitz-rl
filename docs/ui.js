// Keep map palettes and the page theme in sync, including on static hosting.
try {
  if (localStorage.getItem('clausewitz-theme') === 'dark') document.documentElement.dataset.theme = 'dark';
} catch { /* Storage may be disabled. */ }

function bindTheme(onChange = () => {}) {
  const button = document.getElementById('btn-theme');
  function updateIcon() {
    const dark = document.documentElement.dataset.theme === 'dark';
    button.title = dark ? 'Use parchment theme' : 'Use dark theme';
    button.setAttribute('aria-label', button.title);
    const icon = dark
      ? '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>'
      : '<path d="M20 15A9 9 0 0 1 9 4a9 9 0 1 0 11 11Z"/>';
    button.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true">' + icon + '</svg>';
  }
  updateIcon();
  button.addEventListener('click', () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'parchment' : 'dark';
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem('clausewitz-theme', next); } catch { /* Session only. */ }
    updateIcon();
    onChange(next);
  });
}

// Reserve space for sector labels above the board and the raised edge below it.
function fitBoard(width, height, rows, cols) {
  const size = Math.max(1, Math.min(
    (width - 20) / ((cols + .5) * Math.sqrt(3)),
    (height - 48) / (rows * 1.5 + .5)
  ));
  const gridW = (cols - .5) * size * Math.sqrt(3);
  return { size, gridW, ox: (width - gridW) / 2, oy: (height - (rows - 1) * size * 1.5) / 2 + 3 };
}
