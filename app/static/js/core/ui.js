/** Shared UI helpers: formatting, pills, toasts and busy states. */

export const $ = (selector, root = document) => root.querySelector(selector);
export const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

const EM_DASH = '—';

export function num(value, digits = 1) {
  if (value === null || value === undefined || value === '') return EM_DASH;
  const number = Number(value);
  if (!Number.isFinite(number)) return EM_DASH;
  return number.toLocaleString('en-US', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function int(value) {
  if (value === null || value === undefined || value === '') return EM_DASH;
  const number = Number(value);
  if (!Number.isFinite(number)) return EM_DASH;
  return Math.round(number).toLocaleString('en-US');
}

export function pct(fraction, digits = 1) {
  if (fraction === null || fraction === undefined) return EM_DASH;
  const number = Number(fraction);
  if (!Number.isFinite(number)) return EM_DASH;
  return `${(number * 100).toFixed(digits)}%`;
}

/**
 * Format a probability expressed as a fraction. Very small but non-zero risks
 * are shown as "<0.01%" rather than a misleading 0.00%.
 */
export function probPct(fraction, digits = 2) {
  if (fraction === null || fraction === undefined) return EM_DASH;
  const number = Number(fraction);
  if (!Number.isFinite(number)) return EM_DASH;
  if (number > 0 && number * 100 < 0.01) return '<0.01%';
  return `${(number * 100).toFixed(digits)}%`;
}

export function pctValue(value, digits = 1) {
  if (value === null || value === undefined) return EM_DASH;
  const number = Number(value);
  if (!Number.isFinite(number)) return EM_DASH;
  return `${number.toFixed(digits)}%`;
}

export function compact(value) {
  if (value === null || value === undefined) return EM_DASH;
  const number = Number(value);
  if (!Number.isFinite(number)) return EM_DASH;
  const abs = Math.abs(number);
  if (abs >= 1_000_000) return `${(number / 1_000_000).toFixed(1)}M`;
  if (abs >= 10_000) return `${(number / 1000).toFixed(1)}k`;
  return num(number, Number.isInteger(number) ? 0 : 1);
}

export function shortDate(iso) {
  if (!iso) return EM_DASH;
  const date = new Date(`${iso}T00:00:00`);
  if (Number.isNaN(date.getTime())) return String(iso);
  return date.toLocaleDateString('en-US', { month: 'short', day: '2-digit' });
}

export function longDate(iso) {
  if (!iso) return EM_DASH;
  const date = new Date(`${iso}T00:00:00`);
  if (Number.isNaN(date.getTime())) return String(iso);
  return date.toLocaleDateString('en-US', { month: 'short', day: '2-digit', year: 'numeric' });
}

export function escapeHtml(value) {
  return String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
    .replaceAll("'", '&#39;');
}

export function setPill(element, text, tone = 'neutral') {
  if (!element) return;
  element.classList.remove('pill-ok', 'pill-warn', 'pill-bad', 'pill-neutral', 'pill-mint');
  element.classList.add(`pill-${tone}`);
  const dot = tone === 'ok' || tone === 'warn' || tone === 'bad';
  element.innerHTML = `${dot ? '<span class="status-dot"></span>' : ''}<span>${escapeHtml(text)}</span>`;
}

export function setBusy(button, busy, busyLabel = 'Working') {
  if (!button) return;
  const label = button.querySelector('.btn-label');
  if (!button.dataset.idleLabel && label) button.dataset.idleLabel = label.textContent;
  button.classList.toggle('is-busy', Boolean(busy));
  button.disabled = Boolean(busy);
  button.setAttribute('aria-busy', busy ? 'true' : 'false');
  if (label) label.textContent = busy ? busyLabel : button.dataset.idleLabel || label.textContent;
}

export function setStatusPill(text, isError = false) {
  const pill = document.getElementById('engine-status');
  if (!pill) return;
  pill.classList.toggle('is-error', Boolean(isError));
  const target = pill.querySelector('.status-text');
  if (target) target.textContent = text;
}

export function toast(title, message = '', type = 'info', timeout = 5200) {
  const stack = document.getElementById('toasts');
  if (!stack) return null;
  const node = document.createElement('div');
  node.className = `toast toast-${type}`;
  node.setAttribute('role', type === 'error' ? 'alert' : 'status');
  const glyph = type === 'error' ? '!' : type === 'warn' ? '!' : type === 'success' ? '✓' : 'i';
  node.innerHTML = `
    <span class="toast-icon" aria-hidden="true">${glyph}</span>
    <span class="toast-body">
      <strong>${escapeHtml(title)}</strong>
      <span>${escapeHtml(message)}</span>
    </span>
    <button class="toast-close" type="button" aria-label="Dismiss notification">×</button>`;

  const remove = () => {
    node.classList.add('is-leaving');
    window.setTimeout(() => node.remove(), 220);
  };
  node.querySelector('.toast-close').addEventListener('click', remove);
  stack.appendChild(node);
  if (timeout > 0) window.setTimeout(remove, timeout);
  return node;
}

export function renderMiniStats(container, items) {
  if (!container) return;
  if (!items.length) {
    container.innerHTML = '';
    return;
  }
  container.innerHTML = items
    .map(
      (item) => `
      <div class="mini-stat">
        <span class="mini-stat-label">${escapeHtml(item.label)}</span>
        <span class="mini-stat-value">${escapeHtml(item.value)}</span>
      </div>`,
    )
    .join('');
}

export function setTableMessage(tbody, colspan, message, loading = false) {
  if (!tbody) return;
  tbody.innerHTML = `<tr class="${loading ? 'loading-row' : 'table-empty-row'}"><td colspan="${colspan}">${escapeHtml(
    message,
  )}${loading ? '<span class="loading-dots"></span>' : ''}</td></tr>`;
}

export function toggleEmpty(emptyElement, isEmpty) {
  if (!emptyElement) return;
  emptyElement.classList.toggle('is-visible', Boolean(isEmpty));
}

export function radioValue(container, fallback = '95') {
  if (!container) return fallback;
  const checked = container.querySelector('input[type="radio"]:checked');
  return checked ? checked.value : fallback;
}

export function numberValue(input, fallback) {
  if (!input) return fallback;
  const parsed = Number(input.value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

export function debounce(fn, wait = 180) {
  let handle = null;
  return (...args) => {
    window.clearTimeout(handle);
    handle = window.setTimeout(() => fn(...args), wait);
  };
}

export function element(id) {
  return document.getElementById(id);
}

export function announce(message) {
  const stack = document.getElementById('toasts');
  if (!stack) return;
  const node = document.createElement('p');
  node.className = 'sr-only';
  node.textContent = message;
  stack.appendChild(node);
  window.setTimeout(() => node.remove(), 2500);
}
