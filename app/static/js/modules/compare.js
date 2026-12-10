/** Cross-vaccine comparison controller. */

import { api, ApiError } from '../core/api.js';
import {
  element,
  escapeHtml,
  int,
  num,
  probPct,
  radioValue,
  setBusy,
  setPill,
  setStatusPill,
  setTableMessage,
  toast,
  toggleEmpty,
} from '../core/ui.js';
import { groupedBars } from '../core/charts.js';

const state = { running: false, last: null };

function setHint(text, isError = false) {
  const hint = element('compareStatus');
  if (!hint) return;
  hint.textContent = text;
  hint.classList.toggle('is-error', Boolean(isError));
}

function renderAggregates(data) {
  const aggregate = data.aggregate || {};
  element('cmpMeanMae').textContent = num(aggregate.mean_mae, 2);
  element('cmpTotalQ').textContent = int(aggregate.total_q_star);
  element('cmpMaxStockout').textContent = probPct(aggregate.max_stockout_prob, 3);
  element('cmpSuccessful').textContent = `${int(aggregate.successful)}/${int(aggregate.vaccines)}`;
  element('cmpAggregateSub').textContent = `successful / total · P${int(data.percentile)} policy`;
}

function renderTable(data) {
  const body = element('compareBody');
  if (!body) return;
  const rows = data.results || [];
  if (!rows.length) {
    setTableMessage(body, 8, 'No comparison rows returned.');
    return;
  }
  body.innerHTML = rows
    .map((row) => {
      if (row.status !== 'ok') {
        return `
          <tr class="row-muted">
            <td><span class="model-cell"><span class="model-dot" style="--dot:${row.color}"></span>${escapeHtml(row.code)}</span></td>
            <td>—</td><td class="num">—</td><td class="num">—</td><td class="num">—</td>
            <td class="num">—</td><td class="num">—</td>
            <td><span class="pill pill-bad">failed</span></td>
          </tr>`;
      }
      const status = row.feasible
        ? '<span class="pill pill-ok"><span class="status-dot"></span>feasible</span>'
        : '<span class="pill pill-warn">review</span>';
      return `
        <tr>
          <td>
            <span class="model-cell">
              <span class="model-dot" style="--dot:${row.color}"></span>
              <span>${escapeHtml(row.code)}<span class="cell-sub">${escapeHtml(row.name)}</span></span>
            </span>
          </td>
          <td><span class="pill pill-neutral">${escapeHtml(row.model_label || '—')}</span></td>
          <td class="num">${num(row.mae, 2)}</td>
          <td class="num">${num(row.rop, 1)}</td>
          <td class="num">${int(row.q_star)}</td>
          <td class="num">${probPct(row.stockout_prob)}</td>
          <td class="num">${num(row.mean_days_of_supply, 2)}</td>
          <td>${status}</td>
        </tr>`;
    })
    .join('');
}

function renderChart(data) {
  const chart = data.chart || {};
  const results = data.results || [];
  const groups = (chart.series || []).map((series) => ({
    name: series.name,
    color: series.color,
    data: series.data,
  }));
  const hasData = results.some((row) => row.status === 'ok');
  toggleEmpty(element('compareEmpty'), !hasData);
  if (!hasData || !groups.length) return;
  const canvas = element('compareChart');
  groupedBars(canvas, {
    labels: chart.labels || results.map((row) => row.code),
    groups,
    yTicks: 4,
  });
  canvas.setAttribute(
    'aria-label',
    `Grouped bar chart comparing reorder points and order quantities for ${(chart.labels || []).join(', ')}.`,
  );
}

function renderNotes(data) {
  const list = element('compareNotes');
  if (!list) return;
  const notes = data.notes || [];
  if (!notes.length) {
    list.innerHTML = '';
    return;
  }
  list.innerHTML = notes.map((note) => `<li>${escapeHtml(note)}</li>`).join('');
}

function render(data) {
  state.last = data;
  renderAggregates(data);
  renderTable(data);
  renderChart(data);
  renderNotes(data);
  element('compareCached').textContent = data.cached ? 'cache hit' : 'fresh run';
  element('compareTableSub').textContent = `P${int(data.percentile)} · ${int(data.horizon)}-day horizon · lead time ${int(data.lead_time)}d · generated ${data.generated_at?.replace('T', ' ').replace('+00:00', ' UTC')}`;
}

async function runCompare() {
  if (state.running) return;
  const button = element('compareRun');
  if (!button) return;
  const payload = {
    percentile: Number(radioValue(element('comparePercentile'), '95')),
    model: 'lightgbm',
    trials: 2,
  };

  state.running = true;
  setBusy(button, true, 'Comparing');
  setPill(element('compareStatePill'), 'running', 'warn');
  setHint('Training four independent pipelines sequentially; cached vaccines return immediately.');
  setStatusPill('Comparison running', false);
  const started = performance.now();

  try {
    const data = await api.post('/api/compare', payload);
    render(data);
    const seconds = ((performance.now() - started) / 1000).toFixed(1);
    setPill(element('compareStatePill'), data.cached ? 'cached' : 'ready', 'ok');
    setHint(`${int(data.aggregate?.successful)}/${int(data.aggregate?.vaccines)} pipelines compared · ${seconds}s · ${data.cached ? 'cached' : 'fresh'}`);
    setStatusPill('MC Engine Ready', false);
    toast('Comparison complete', `${int(data.aggregate?.successful)} of ${int(data.aggregate?.vaccines)} vaccines simulated at P${payload.percentile}.`, 'success');
  } catch (error) {
    const message = error instanceof ApiError ? error.message : 'Unexpected comparison failure.';
    setPill(element('compareStatePill'), 'failed', 'bad');
    setHint(message, true);
    setStatusPill('Engine error', true);
    toast('Comparison failed', message, 'error');
  } finally {
    setBusy(button, false);
    state.running = false;
  }
}

export function initCompare() {
  const form = element('compareForm');
  if (!form) return;
  form.addEventListener('submit', (event) => {
    event.preventDefault();
    runCompare();
  });
}

export function getLastCompare() {
  return state.last;
}
