/** 180-day FIFO replay controller. */

import { api, ApiError } from '../core/api.js';
import {
  element,
  escapeHtml,
  int,
  num,
  pct,
  radioValue,
  setBusy,
  setPill,
  setStatusPill,
  setTableMessage,
  shortDate,
  toast,
  toggleEmpty,
} from '../core/ui.js';
import { lineChart } from '../core/charts.js';

const state = { running: false, last: null };

function setHint(text, isError = false) {
  const hint = element('replayStatus');
  if (!hint) return;
  hint.textContent = text;
  hint.classList.toggle('is-error', Boolean(isError));
}

function renderSummary(payload, percentile) {
  const body = element('replaySummaryBody');
  if (!body) return;
  const rows = payload.summary || [];
  if (!rows.length) {
    setTableMessage(body, 6, 'No replay summary returned.');
    return;
  }
  body.innerHTML = rows
    .map(
      (row) => `
      <tr class="${row.percentile === percentile ? 'row-selected' : ''}">
        <td>
          <span class="model-cell">
            <span class="model-dot" style="--dot:${row.color}"></span>
            P${int(row.percentile)}
          </span>
        </td>
        <td class="num">${int(row.q_star)}</td>
        <td class="num ${row.stockout_days > 0 ? 'text-amber' : ''}">${int(row.stockout_days)}</td>
        <td class="num">${int(row.orders_placed)}</td>
        <td class="num">${num(row.avg_batch_days, 1)}</td>
        <td>${
          row.feasible
            ? '<span class="pill pill-ok"><span class="status-dot"></span>feasible</span>'
            : '<span class="pill pill-warn">review</span>'
        }</td>
      </tr>`,
    )
    .join('');
}

function renderStockouts(payload, percentile) {
  const list = element('stockoutList');
  if (!list) return;
  const series = (payload.series || []).find((item) => item.percentile === percentile);
  const indices = series?.stockout_indices || [];
  if (!indices.length) {
    list.innerHTML = '<span class="chip chip-muted">none · full availability</span>';
    return;
  }
  const detailed = payload.selected?.percentile === percentile ? payload.selected.stockouts || [] : [];
  list.innerHTML = indices
    .map((index) => {
      const date = payload.labels[index] || `Day ${index}`;
      const detail = detailed.find((item) => item.day === index);
      const units = detail ? ` · ${num(detail.units, 1)} u` : '';
      return `<span class="chip chip-stockout" title="${escapeHtml(date)}">${escapeHtml(shortDate(date))}${escapeHtml(units)}</span>`;
    })
    .join('');
}

function renderChart(payload, percentile) {
  const canvas = element('replayChart');
  const empty = element('replayEmpty');
  const series = payload.series || [];
  const hasData = series.length > 0 && (payload.labels || []).length > 0;
  toggleEmpty(empty, !hasData);
  if (!hasData) return;

  const selected = series.find((item) => item.percentile === percentile) || series[0];
  lineChart(canvas, {
    labels: payload.labels,
    markers: selected?.stockout_indices || [],
    series: series.map((item) => ({
      name: item.label,
      color: item.color,
      data: item.on_hand,
      width: item.percentile === percentile ? 2.2 : 1.4,
      glow: item.percentile === percentile,
    })),
    xFormat: shortDate,
    yTicks: 4,
  });
  canvas.setAttribute(
    'aria-label',
    `Inventory on hand over ${payload.horizon} days for P50, P95 and P99 safety-stock policies with stock-out markers for P${percentile}.`,
  );

  element('replayChartSub').textContent = `${int(payload.horizon)} days · P${int(percentile)} highlighted · ${int(selected?.stockout_indices?.length || 0)} stock-out day(s) · Q* ${int(selected?.q_star)}`;
  element('replayCached').textContent = payload.cached ? 'cache hit' : 'fresh run';
}

function renderBatches(payload) {
  const body = element('batchBody');
  const selected = payload.selected || {};
  const rows = selected.batch_table || [];
  element('batchCount').textContent = rows.length ? `${int(rows.length)} batches · P${int(selected.percentile)}` : `P${int(selected.percentile)} ledger`;
  if (!rows.length) {
    setTableMessage(body, 5, 'No complete batch cycles were observed for this percentile.');
    return;
  }
  body.innerHTML = rows
    .map(
      (row) => `
      <tr>
        <td class="num">#${int(row.batch)}</td>
        <td>${escapeHtml(row.arrival_date)}</td>
        <td class="num">${num(row.qty, 1)}</td>
        <td>${escapeHtml(row.depleted_date)}</td>
        <td class="num">${int(row.days_to_deplete)}</td>
      </tr>`,
    )
    .join('');
}

function applySelection(payload, percentile) {
  renderSummary(payload, percentile);
  renderStockouts(payload, percentile);
  renderChart(payload, percentile);
  const summary = (payload.summary || []).find((row) => row.percentile === percentile);
  if (summary) {
    element('replayWindowPill').textContent = `${int(payload.horizon)} days · P${int(percentile)}`;
    setHint(
      `P${int(percentile)} · Q* ${int(summary.q_star)} · ${int(summary.stockout_days)} stock-out day(s) · ${int(summary.orders_placed)} orders · ${summary.feasible ? 'feasible policy' : 'review policy'}`,
    );
  }
}

function render(data) {
  state.last = data;
  applySelection(data, data.percentile);
  renderBatches(data);
}

async function runReplay() {
  if (state.running) return;
  const button = element('replayRun');
  if (!button) return;
  const payload = {
    vaccine: element('replayVaccine').value,
    percentile: Number(radioValue(element('replayPercentile'), '95')),
    horizon: 180,
  };

  state.running = true;
  setBusy(button, true, 'Replaying');
  setPill(element('replayStatePill'), 'running', 'warn');
  setHint('Reconstructing daily reorder points and replaying FIFO batches…');
  setStatusPill('Replay running', false);
  const started = performance.now();

  try {
    const data = await api.post('/api/replay', payload);
    render(data);
    const seconds = ((performance.now() - started) / 1000).toFixed(1);
    setPill(element('replayStatePill'), data.cached ? 'cached' : 'ready', 'ok');
    setStatusPill('MC Engine Ready', false);
    const summary = (data.summary || []).find((row) => row.percentile === payload.percentile);
    toast(
      'Policy replay complete',
      `P${payload.percentile} · ${int(summary?.stockout_days)} stock-out days · ${int(summary?.orders_placed)} orders · ${seconds}s.`,
      'success',
    );
  } catch (error) {
    const message = error instanceof ApiError ? error.message : 'Unexpected replay failure.';
    setPill(element('replayStatePill'), 'failed', 'bad');
    setHint(message, true);
    setStatusPill('Engine error', true);
    toast('Replay failed', message, 'error');
  } finally {
    setBusy(button, false);
    state.running = false;
  }
}

export function initReplay() {
  const form = element('replayForm');
  if (!form) return;
  form.addEventListener('submit', (event) => {
    event.preventDefault();
    runReplay();
  });
  element('replayPercentile')?.addEventListener('change', () => {
    if (!state.last) return;
    applySelection(state.last, Number(radioValue(element('replayPercentile'), '95')));
  });
}

export function getLastReplay() {
  return state.last;
}
