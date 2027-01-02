(() => {
  const root = document.documentElement; let saved = null; try { saved = localStorage.getItem('theme'); } catch {}
  const set = t => { root.dataset.theme = t; document.querySelector('meta[name=theme-color]')?.setAttribute('content', t === 'dark' ? '#212121' : '#ffffff'); document.querySelectorAll('[data-set]').forEach(b => b.setAttribute('aria-pressed', b.dataset.set === t)); };
  set(saved === 'dark' ? 'dark' : 'light');
  addEventListener('DOMContentLoaded', () => { set(root.dataset.theme); document.querySelectorAll('[data-set]').forEach(b => { b.onclick = () => { set(b.dataset.set); try { localStorage.setItem('theme', b.dataset.set); } catch {} }; }); });
})();
