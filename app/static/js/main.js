/**
 * Application entry point: navigation, scroll spy, health probe and module
 * bootstrapping. Modules are deliberately independent so a failure in one
 * section never blocks the rest of the workspace.
 */

import { api } from './core/api.js';
import { $, $$, element, setStatusPill, toast } from './core/ui.js';
import { initForecast, runDefaultForecast } from './modules/forecast.js';
import { initInventory } from './modules/inventory.js';
import { initCompare } from './modules/compare.js';
import { initReplay } from './modules/replay.js';

const AUTORUN_KEY = 'vi.autoboot.forecast';

function initNavigation() {
  const toggle = element('navToggle');
  const nav = element('mainNav');
  const topbar = element('topbar');

  const closeNav = () => {
    if (!nav || !toggle) return;
    nav.classList.remove('is-open');
    toggle.setAttribute('aria-expanded', 'false');
  };

  toggle?.addEventListener('click', () => {
    if (!nav) return;
    const open = nav.classList.toggle('is-open');
    toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
  });

  nav?.addEventListener('click', (event) => {
    if (event.target instanceof HTMLAnchorElement) closeNav();
  });

  document.addEventListener('click', (event) => {
    if (!nav || !toggle || !nav.classList.contains('is-open')) return;
    if (nav.contains(event.target) || toggle.contains(event.target)) return;
    closeNav();
  });

  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') closeNav();
  });

  const onScroll = () => {
    if (!topbar) return;
    topbar.classList.toggle('is-scrolled', window.scrollY > 12);
  };
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();
}

function initScrollSpy() {
  const links = $$('[data-nav]');
  if (!links.length || !('IntersectionObserver' in window)) return;
  const sections = links
    .map((link) => {
      const id = new URL(link.href, window.location.href).hash.replace('#', '');
      const section = id ? document.getElementById(id) : null;
      return section ? { link, section } : null;
    })
    .filter(Boolean);
  if (!sections.length) return;

  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        sections.forEach(({ link, section }) => {
          link.classList.toggle('is-active', section === entry.target);
        });
      });
    },
    { rootMargin: '-38% 0px -52% 0px', threshold: 0 },
  );
  sections.forEach(({ section }) => observer.observe(section));
}

async function probeHealth() {
  try {
    const health = await api.health();
    const deps = health.optional_dependencies || {};
    const enabled = ['xgboost', 'lightgbm'].filter((name) => deps[name]).length;
    setStatusPill('MC Engine Ready', false);
    const pill = element('engine-status');
    if (pill) pill.title = `Healthy · ${enabled}/2 boosting backends · ${health.monte_carlo_iterations} MC iterations · cache ${health.cache_backend}`;
  } catch {
    setStatusPill('Engine offline', true);
  }
}

function scheduleHealthProbe() {
  probeHealth();
  window.setInterval(probeHealth, 180000);
}

function initIndexModules() {
  initForecast();
  initInventory();
  initCompare();
  initReplay();

  const cta = document.querySelector('a[href="#forecast"].btn-primary');
  cta?.addEventListener('click', () => runDefaultForecast());

  let autorun = '1';
  try {
    autorun = window.sessionStorage.getItem(AUTORUN_KEY) || '1';
  } catch {
    /* ignore */
  }
  const allow = !window.location.search.includes('autorun=0') && autorun !== 'done';
  if (allow) {
    window.setTimeout(() => {
      runDefaultForecast();
      try {
        window.sessionStorage.setItem(AUTORUN_KEY, 'done');
      } catch {
        /* ignore */
      }
    }, 1100);
  }
}

async function initAdminPage() {
  try {
    const module = await import('./modules/admin.js');
    module.initAdmin();
  } catch (error) {
    toast('Admin console unavailable', 'The admin module failed to load.', 'error');
  }
}

function init() {
  initNavigation();
  initScrollSpy();
  scheduleHealthProbe();

  const page = document.body.dataset.page || '';
  if (page.startsWith('admin.')) {
    initAdminPage();
    return;
  }
  if (element('forecastForm')) initIndexModules();
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', init, { once: true });
} else {
  init();
}
