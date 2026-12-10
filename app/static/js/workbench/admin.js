/** Admin app.js: form busy states, toggles and fade-in. */

'use strict';

// Busy state for async forms (e.g. training, prediction).
document.querySelectorAll('form.wb-async, [data-busy]').forEach((form) => {
  form.addEventListener('submit', () => {
    const button = form.querySelector('button[type="submit"]');
    if (!button) return;
    button.disabled = true;
    button.innerHTML = `<span class="wb-spinner"></span>Working…`;
  });
});

// Fade-in after theme.js loads.
document.addEventListener('DOMContentLoaded', () => {
  document.documentElement.style.transition = 'opacity 0.25s ease';
  setTimeout(() => document.body.classList.add('wb-visible'), 50);
});
