/** Admin console: dataset registry, CSV upload, reset and cache controls. */

import { api, ApiError, loadAdminToken, saveAdminToken } from '../core/api.js';
import {
  element,
  escapeHtml,
  int,
  longDate,
  num,
  pct,
  setBusy,
  setTableMessage,
  toast,
} from '../core/ui.js';

const state = { token: loadAdminToken(), loading: false, file: null };

const DEP_LABELS = {
  xgboost: 'XGBoost',
  lightgbm: 'LightGBM',
  optuna: 'Optuna',
  catboost: 'CatBoost',
  prophet: 'Prophet',
  torch: 'PyTorch',
  tensorflow: 'TensorFlow',
};

function token() {
  return element('adminToken')?.value?.trim() || state.token || '';
}

function setHint(text, isError = false) {
  const hint = element('uploadStatus');
  if (!hint) return;
  hint.textContent = text;
  hint.classList.toggle('is-error', Boolean(isError));
}

function authMessage(error) {
  if (error instanceof ApiError && error.isAuth) {
    return 'Admin token rejected. Enter the token configured in ADMIN_TOKEN and try again.';
  }
  return error instanceof ApiError ? error.message : 'Unexpected admin request failure.';
}

function renderDatasets(datasets) {
  const body = element('datasetBody');
  if (!body) return;
  if (!datasets.length) {
    setTableMessage(body, 8, 'No datasets registered.');
    return;
  }
  body.innerHTML = datasets
    .map((item) => {
      const uploaded = item.source === 'Uploaded CSV';
      return `
        <tr>
          <td>
            <span class="model-cell">
              <span class="model-dot" style="--dot:${item.color}"></span>
              <span>${escapeHtml(item.code)}<span class="cell-sub">${escapeHtml(item.name)}</span></span>
            </span>
          </td>
          <td>
            <span class="pill ${uploaded ? 'pill-mint' : 'pill-neutral'}">${escapeHtml(item.source)}</span>
          </td>
          <td class="num">${int(item.rows)}</td>
          <td><span class="cell-strong">${escapeHtml(item.start_date)}</span><span class="cell-sub">${escapeHtml(item.end_date)}</span></td>
          <td class="num">${num(item.mean_demand, 1)}</td>
          <td class="num">${pct(item.zero_rate, 1)}</td>
          <td>${item.last_upload ? escapeHtml(longDate(String(item.last_upload).slice(0, 10))) : '<span class="text-dim">—</span>'}</td>
          <td>
            <button class="btn btn-ghost btn-sm" type="button" data-reset="${escapeHtml(item.code)}" ${
              uploaded ? '' : 'disabled title="Already using the synthetic baseline"'
            }>${uploaded ? 'Reset' : 'Baseline'}</button>
          </td>
        </tr>`;
    })
    .join('');

  body.querySelectorAll('[data-reset]').forEach((button) => {
    button.addEventListener('click', () => resetVaccine(button.dataset.reset, button));
  });
}

function renderEvents(events) {
  const body = element('eventBody');
  if (!body) return;
  if (!events.length) {
    setTableMessage(body, 4, 'No upload or reset events recorded.');
    return;
  }
  body.innerHTML = events
    .map(
      (event) => `
      <tr>
        <td><span class="cell-strong">${escapeHtml(String(event.created_at).replace('T', ' ').slice(0, 16))}</span></td>
        <td>${escapeHtml(event.vaccine)}</td>
        <td><span class="pill ${event.action === 'upload' ? 'pill-mint' : 'pill-neutral'}">${escapeHtml(event.action)}</span></td>
        <td class="num">${event.rows ? int(event.rows) : '—'}</td>
      </tr>`,
    )
    .join('');
}

function renderRuntime(overview) {
  const runtime = overview.runtime || {};
  element('rtMc').textContent = int(runtime.monte_carlo_iterations);
  element('rtTrials').textContent = int(runtime.default_trials);
  element('rtHorizon').textContent = `${int(runtime.default_horizon)} days`;
  element('rtCache').textContent = `${int(runtime.cache_ttl)}s`;
  element('dataVersionPill').textContent = `data ${String(overview.data_version || '').slice(0, 24)}`;

  const list = element('depList');
  if (!list) return;
  const dependencies = overview.optional_dependencies || {};
  list.innerHTML = Object.entries(dependencies)
    .map(([name, available]) => {
      const label = DEP_LABELS[name] || name;
      return `<span class="dep ${available ? 'is-on' : 'is-off'}" title="${label} ${available ? 'available' : 'not installed'}">${escapeHtml(label)}</span>`;
    })
    .join('');
}

function renderOverview(overview) {
  renderDatasets(overview.datasets || []);
  renderEvents(overview.events || []);
  renderRuntime(overview);
}

async function loadOverview(silent = false) {
  if (state.loading) return;
  state.loading = true;
  try {
    const overview = await api.get('/api/admin/overview', { token: token() });
    renderOverview(overview);
    if (!silent) toast('Registry refreshed', `${(overview.datasets || []).length} vaccine series loaded.`, 'success', 3200);
  } catch (error) {
    const message = authMessage(error);
    if (!silent) toast('Could not load registry', message, 'error');
    else setTableMessage(element('datasetBody'), 8, message);
    setHint(message, true);
  } finally {
    state.loading = false;
  }
}

async function resetVaccine(code, button) {
  const label = button.textContent;
  button.disabled = true;
  button.textContent = 'Resetting…';
  try {
    const result = await api.resetVaccine(code, token());
    toast('Dataset reset', result.message || `${code} restored to the synthetic baseline.`, 'success');
    await loadOverview(true);
  } catch (error) {
    toast('Reset failed', authMessage(error), 'error');
    button.disabled = false;
    button.textContent = label;
  }
}

async function clearCaches() {
  const button = element('cacheClear');
  setBusy(button, true, 'Clearing');
  try {
    const result = await api.clearCache(token());
    toast('Caches cleared', result.message || 'Response and model caches cleared.', 'success');
    await loadOverview(true);
  } catch (error) {
    toast('Cache clear failed', authMessage(error), 'error');
  } finally {
    setBusy(button, false);
  }
}

function updateFile(file) {
  state.file = file || null;
  const dropzone = element('uploadDropzone');
  const label = element('uploadFileName');
  if (!dropzone || !label) return;
  if (!file) {
    label.textContent = 'date, demand[, advance_bookings]';
    dropzone.classList.remove('is-loaded');
    return;
  }
  const size = `${(file.size / 1024).toFixed(1)} KB`;
  label.textContent = `${file.name} · ${size}`;
  dropzone.classList.add('is-loaded');
}

async function uploadDataset(event) {
  event.preventDefault();
  const fileInput = element('uploadFile');
  const file = state.file || fileInput?.files?.[0];
  if (!file) {
    setHint('Choose a CSV file before publishing.', true);
    toast('No file selected', 'Attach a CSV containing date and demand columns.', 'warn');
    return;
  }
  if (!file.name.toLowerCase().endsWith('.csv')) {
    setHint('Only .csv files are accepted.', true);
    return;
  }
  const button = element('uploadRun');
  const vaccine = element('uploadVaccine').value;
  const formData = new FormData();
  formData.append('vaccine', vaccine);
  formData.append('file', file, file.name);

  setBusy(button, true, 'Publishing');
  setHint(`Validating ${file.name} and invalidating trained models…`);
  try {
    const result = await api.upload('/api/admin/upload', formData, token());
    toast('Dataset published', result.message || `${vaccine} replaced.`, 'success');
    setHint(`${result.message || 'Upload complete.'} Data version ${String(result.data_version || '').slice(0, 24)}.`);
    if (fileInput) fileInput.value = '';
    updateFile(null);
    await loadOverview(true);
  } catch (error) {
    const message = authMessage(error);
    setHint(message, true);
    toast('Upload rejected', message, 'error');
  } finally {
    setBusy(button, false);
  }
}

function wireDropzone() {
  const dropzone = element('uploadDropzone');
  const fileInput = element('uploadFile');
  if (!dropzone || !fileInput) return;
  fileInput.addEventListener('change', () => updateFile(fileInput.files?.[0] || null));
  ['dragenter', 'dragover'].forEach((type) => {
    dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      dropzone.classList.add('is-dragover');
    });
  });
  ['dragleave', 'drop'].forEach((type) => {
    dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      dropzone.classList.remove('is-dragover');
    });
  });
  dropzone.addEventListener('drop', (event) => {
    const file = event.dataTransfer?.files?.[0];
    if (!file) return;
    try {
      const transfer = new DataTransfer();
      transfer.items.add(file);
      fileInput.files = transfer.files;
    } catch {
      /* assignment may be blocked; the fallback path uses the File object directly */
    }
    updateFile(file);
  });
}

export function initAdmin() {
  const tokenInput = element('adminToken');
  if (tokenInput) {
    tokenInput.value = state.token;
    tokenInput.addEventListener('change', () => {
      state.token = tokenInput.value.trim();
      saveAdminToken(state.token);
      loadOverview(true);
    });
  }
  element('refreshOverview')?.addEventListener('click', () => loadOverview(false));
  element('cacheClear')?.addEventListener('click', clearCaches);
  element('uploadForm')?.addEventListener('submit', uploadDataset);
  wireDropzone();
  loadOverview(true);
}
