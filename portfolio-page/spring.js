// spring.js — Apple Design Behavioral Kernel & Interruptible Spring Engine
const REDUCED = () =>
  typeof window !== 'undefined' &&
  window.matchMedia('(prefers-reduced-motion: reduce)').matches;

export function project(velocityPxPerSec, decelerationRate = 0.998) {
  return ((velocityPxPerSec / 1000) * decelerationRate) / (1 - decelerationRate);
}

export function rubberband(overshoot, dimension, constant = 0.55) {
  return (overshoot * dimension * constant) / (dimension + constant * Math.abs(overshoot));
}

export class SpringValue {
  constructor(initial = 0, { dampingRatio = 1.0, response = 0.35, onUpdate } = {}) {
    this.value = initial;
    this.target = initial;
    this.velocity = 0;
    this.dampingRatio = dampingRatio;
    this.response = response;
    this.onUpdate = onUpdate || (() => {});
    this._raf = null;
    this._lastT = 0;
  }

  setTarget(nextTarget, { velocity, dampingRatio, response } = {}) {
    if (dampingRatio !== undefined) this.dampingRatio = dampingRatio;
    if (response !== undefined) this.response = response;
    if (velocity !== undefined) this.velocity = velocity;
    this.target = nextTarget;

    if (REDUCED()) {
      this.value = nextTarget;
      this.velocity = 0;
      this.onUpdate(this.value);
      return;
    }
    if (!this._raf) {
      this._lastT = performance.now();
      this._raf = requestAnimationFrame(this._tick);
    }
  }

  snap(val) {
    if (this._raf) cancelAnimationFrame(this._raf);
    this._raf = null;
    this.value = this.target = val;
    this.velocity = 0;
    this.onUpdate(val);
  }

  _tick = (now) => {
    const dt = Math.min((now - this._lastT) / 1000, 0.032);
    this._lastT = now;

    const omega = (2 * Math.PI) / Math.max(this.response, 0.08);
    const stiffness = omega * omega;
    const damping = 2 * this.dampingRatio * omega;

    const disp = this.value - this.target;
    const accel = -stiffness * disp - damping * this.velocity;
    this.velocity += accel * dt;
    this.value += this.velocity * dt;

    this.onUpdate(this.value);

    if (Math.abs(this.value - this.target) < 0.05 && Math.abs(this.velocity) < 0.5) {
      this.value = this.target;
      this.velocity = 0;
      this.onUpdate(this.value);
      this._raf = null;
      return;
    }
    this._raf = requestAnimationFrame(this._tick);
  };
}

// Auto-hide sticky top chrome on downward scroll, reveal on upward scroll
function initChrome() {
  const nav = document.querySelector('.top-chrome');
  if (!nav) return;
  let lastY = window.scrollY;
  let hidden = false;
  const springY = new SpringValue(0, {
    dampingRatio: 1.0,
    response: 0.32,
    onUpdate: (v) => {
      nav.style.transform = `translate3d(0, ${v.toFixed(2)}px, 0)`;
    },
  });

  window.addEventListener(
    'scroll',
    () => {
      const y = window.scrollY;
      if (y > 120 && y > lastY + 6 && !hidden) {
        hidden = true;
        springY.setTarget(-76);
      } else if ((y < lastY - 4 || y <= 80) && hidden) {
        hidden = false;
        springY.setTarget(0);
      }
      lastY = y;
    },
    { passive: true }
  );
}

// Smooth reveal for case-study sections
function initReveals() {
  const els = document.querySelectorAll('[data-reveal]');
  if (!els.length) return;
  if (REDUCED() || !('IntersectionObserver' in window)) {
    els.forEach((el) => el.classList.add('is-visible'));
    return;
  }
  const io = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add('is-visible');
          io.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.08, rootMargin: '0px 0px -24px 0px' }
  );
  els.forEach((el) => io.observe(el));
}

// Interactive module/architecture inspector tabs with spring indicator
function initInspector() {
  const root = document.querySelector('[data-inspector]');
  if (!root) return;
  const tabs = Array.from(root.querySelectorAll('[data-tab]'));
  const panels = Array.from(root.querySelectorAll('[data-panel]'));
  const pill = root.querySelector('.tab-indicator');
  const preset = document.documentElement.dataset.preset;
  const damping = preset === 'commerce-media' ? 0.8 : 1.0;

  let xSpring = null;
  let wSpring = null;

  function movePill(btn, instant = false) {
    if (!pill || !btn) return;
    const x = btn.offsetLeft;
    const w = btn.offsetWidth;
    if (!xSpring) {
      xSpring = new SpringValue(x, {
        dampingRatio: damping,
        response: 0.34,
        onUpdate: (v) => {
          pill.style.transform = `translate3d(${v.toFixed(1)}px, 0, 0)`;
        },
      });
      wSpring = new SpringValue(w, {
        dampingRatio: damping,
        response: 0.34,
        onUpdate: (v) => {
          pill.style.width = `${Math.max(0, v).toFixed(1)}px`;
        },
      });
      pill.style.opacity = '1';
      xSpring.snap(x);
      wSpring.snap(w);
      return;
    }
    if (instant) {
      xSpring.snap(x);
      wSpring.snap(w);
    } else {
      xSpring.setTarget(x);
      wSpring.setTarget(w);
    }
  }

  function activate(id, instant = false) {
    tabs.forEach((t) => {
      const active = t.dataset.tab === id;
      t.setAttribute('aria-selected', active ? 'true' : 'false');
      t.classList.toggle('is-active', active);
      if (active) movePill(t, instant);
    });
    panels.forEach((p) => {
      const active = p.dataset.panel === id;
      p.hidden = !active;
      p.classList.toggle('is-active', active);
    });
  }

  tabs.forEach((t) => {
    t.addEventListener('click', () => activate(t.dataset.tab));
  });
  window.addEventListener('resize', () => {
    const active = tabs.find((t) => t.classList.contains('is-active'));
    if (active) movePill(active, true);
  });
  if (tabs[0]) activate(tabs[0].dataset.tab, true);
}

// Pointer-tracked specular bloom on diagram stage (Alter Ego / Apple pattern)
function initDiagramBloom() {
  const stage = document.querySelector('.diagram-stage');
  if (!stage || REDUCED()) return;
  stage.addEventListener(
    'pointermove',
    (e) => {
      const rect = stage.getBoundingClientRect();
      const px = ((e.clientX - rect.left) / Math.max(1, rect.width)) * 100;
      const py = ((e.clientY - rect.top) / Math.max(1, rect.height)) * 100;
      stage.style.setProperty('--mx', `${px.toFixed(1)}%`);
      stage.style.setProperty('--my', `${py.toFixed(1)}%`);
    },
    { passive: true }
  );
}

// Optional live GitHub repo metadata badge (stars + pushed date)
async function initRepoTelemetry() {
  const el = document.querySelector('[data-gh-repo]');
  if (!el) return;
  const repo = el.getAttribute('data-gh-repo');
  try {
    const res = await fetch(`https://api.github.com/repos/Hanishchow/${repo}`);
    if (!res.ok) return;
    const data = await res.json();
    const starEl = el.querySelector('[data-gh-stars]');
    if (starEl && typeof data.stargazers_count === 'number') {
      starEl.textContent = `${data.stargazers_count} ★`;
      starEl.hidden = false;
    }
  } catch {
    // Graceful no-op offline or rate-limited
  }
}

document.addEventListener('DOMContentLoaded', () => {
  initChrome();
  initReveals();
  initInspector();
  initDiagramBloom();
  initRepoTelemetry();
});
