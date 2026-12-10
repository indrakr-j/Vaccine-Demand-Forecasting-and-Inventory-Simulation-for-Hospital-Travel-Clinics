/** Workbench app.js: mobile nav, menus and interactive form helpers. */

'use strict';

function el(id) {
  return document.getElementById(id);
}

// Mobile sidebar toggle
const navToggle = el('wb-nav-toggle');
const nav = el('wb-side');
if (navToggle && nav) {
  navToggle.addEventListener('click', () => {
    nav.classList.toggle('is-open');
    navToggle.setAttribute('aria-expanded', nav.classList.contains('is-open') ? 'true' : 'false');
  });
}

// Keyboard accessibility for form buttons that only act on Enter.
document.addEventListener('keydown', (event) => {
  if (event.key !== 'Enter' || event.target.tagName !== 'TEXTAREA') return;
  const form = event.target.form;
  if (!form) return;
  const submit = form.querySelector('button[type="submit"], button.wb-btn-primary');
  if (submit) {
    event.preventDefault();
    submit.click();
  }
});

// Show/hide password helpers.
document.querySelectorAll('.wb-toggle-password').forEach((btn) => {
  btn.addEventListener('click', () => {
    const target = document.getElementById(btn.dataset.target);
    if (!target) return;
    const visible = target.type === 'password';
    target.type = visible ? 'text' : 'password';
    btn.textContent = visible ? 'Hide' : 'Show';
  });
});

// CSV-mode vs paste-mode toggles on user/admin screens.
document.querySelectorAll('.wb-mode-link').forEach((link) => {
  link.addEventListener('click', (event) => {
    event.preventDefault();
    document.querySelectorAll('.wb-mode-panel').forEach((panel) => panel.classList.add('is-hidden'));
    document.getElementById(link.dataset.show).classList.remove('is-hidden');
    document.querySelectorAll('.wb-mode-link').forEach((item) => item.classList.toggle('is-active', item === link));
  });
});

// Fake progress states on long forms while the server works.
document.querySelectorAll('form.wb-async').forEach((form) => {
  form.addEventListener('submit', () => {
    const button = form.querySelector('button[type="submit"]');
    if (!button) return;
    button.disabled = true;
    button.innerHTML = '<span class="wb-spinner"></span>Processing…';
  });
});

// Collapsible sections with dynamic caret.
document.querySelectorAll('.wb-collapsible-head').forEach((head) => {
  head.addEventListener('click', () => head.parentElement.classList.toggle('is-open'));
});
