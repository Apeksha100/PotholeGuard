// Theme toggle
(function () {
  const root = document.documentElement;
  const btn = document.getElementById('themeBtn');
  const saved = localStorage.getItem('pg-theme') || 'light';
  root.setAttribute('data-theme', saved);
  if (btn) btn.textContent = saved === 'dark' ? '☀️' : '🌙';

  if (btn) {
    btn.addEventListener('click', () => {
      const next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
      localStorage.setItem('pg-theme', next);
      btn.textContent = next === 'dark' ? '☀️' : '🌙';
    });
  }
})();
