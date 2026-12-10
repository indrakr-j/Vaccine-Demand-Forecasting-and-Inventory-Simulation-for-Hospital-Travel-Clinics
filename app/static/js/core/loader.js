/**
 * Global Loading Animation & Single-Tab Transition Controller.
 * Provides:
 *  - Initial top-bar sweep on page load
 *  - Full transition overlay on navigation & form submissions
 *  - Top progress bar feedback during fetch() API requests
 */

'use strict';

(function initLoader() {
  let safetyTimer = null;
  let activeFetches = 0;

  function ensureLoaderElements() {
    if (!document.body) return;
    if (!document.getElementById('app-top-loader')) {
      const bar = document.createElement('div');
      bar.id = 'app-top-loader';
      bar.setAttribute('aria-hidden', 'true');
      document.body.prepend(bar);
    }

    if (!document.getElementById('app-page-transition')) {
      const overlay = document.createElement('div');
      overlay.id = 'app-page-transition';
      overlay.setAttribute('aria-hidden', 'true');
      overlay.innerHTML = `
        <div class="app-loader-card">
          <div class="app-loader-spinner">
            <div class="app-loader-ring"></div>
            <div class="app-loader-ring-inner"></div>
            <div class="app-loader-core"></div>
          </div>
          <div class="app-loader-text" id="app-loader-msg">
            <span>Loading</span>
            <span class="app-loader-dots"><span>.</span><span>.</span><span>.</span></span>
          </div>
        </div>
      `;
      document.body.appendChild(overlay);
    }
  }

  function showBar() {
    ensureLoaderElements();
    const bar = document.getElementById('app-top-loader');
    if (bar) {
      bar.classList.remove('is-done');
      void bar.offsetWidth;
      bar.classList.add('is-active');
    }
  }

  function hideBar() {
    const bar = document.getElementById('app-top-loader');
    if (bar) {
      bar.classList.remove('is-active');
      bar.classList.add('is-done');
    }
  }

  function showLoader(message = 'Loading') {
    showBar();
    const overlay = document.getElementById('app-page-transition');
    const msgEl = document.querySelector('#app-loader-msg span:first-child');
    if (msgEl) msgEl.textContent = message;
    if (overlay) overlay.classList.add('is-visible');

    window.clearTimeout(safetyTimer);
    safetyTimer = window.setTimeout(hideLoader, 15000);
  }

  function hideLoader() {
    window.clearTimeout(safetyTimer);
    hideBar();
    const overlay = document.getElementById('app-page-transition');
    if (overlay) overlay.classList.remove('is-visible');
  }

  // Initial page-load entrance sweep
  function onReady() {
    showBar();
    window.setTimeout(hideBar, 260);
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', onReady, { once: true });
  } else {
    onReady();
  }

  window.addEventListener('pageshow', hideLoader);

  // Track fetch() requests with the top progress bar
  if (typeof window.fetch === 'function') {
    const nativeFetch = window.fetch.bind(window);
    window.fetch = function wrappedFetch(...args) {
      activeFetches += 1;
      showBar();
      return nativeFetch(...args).finally(() => {
        activeFetches = Math.max(0, activeFetches - 1);
        if (activeFetches === 0) hideBar();
      });
    };
  }

  // Same-origin link navigation loader
  document.addEventListener('click', (event) => {
    const link = event.target.closest('a');
    if (!link) return;
    const href = link.getAttribute('href');
    if (!href || href.startsWith('#') || href.startsWith('javascript:')) return;

    const isSameOrigin = link.origin === window.location.origin || href.startsWith('/');
    if (!isSameOrigin) return;
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;

    link.target = '_self';
    showLoader('Loading');
  });

  // Form submit loader
  document.addEventListener('submit', (event) => {
    const form = event.target;
    if (!form) return;
    form.target = '_self';
    const submitBtn = form.querySelector('button[type="submit"], input[type="submit"]');
    const label = submitBtn ? submitBtn.textContent.trim() : 'Processing';
    const msg = /train/i.test(label)
      ? 'Training Model'
      : /predict/i.test(label)
        ? 'Running Prediction'
        : /save|upload|publish/i.test(label)
          ? 'Saving'
          : 'Processing';
    showLoader(msg);
  });

  window.appLoader = {
    show: showLoader,
    hide: hideLoader,
  };
})();
