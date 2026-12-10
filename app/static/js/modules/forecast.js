/** Forecast section controller. */

import { api, ApiError } from '../core/api.js';
import {
  $,
  element,
  escapeHtml,
  int,
  longDate,
  num,
  numberValue,
  pctValue,
  renderMiniStats,
  setBusy,
  setPill,
  setStatusPill,
  setTableMessage,
  shortDate,
  toast,
  toggleEmpty,
} from '../core/ui.js';
import { histogramChart, lineChart } from '../core/charts.js';

const state = { running: false, last: null };

function setSectionState(text, tone = 'ok') {
  setPill(element('forecastState'), text, tone);
}

function setHint(text, isError = false) {
  const hint = element('forecastStatus');
  if (!hint) return;
  hint.textContent = text;
  hint.classList.toggle('is-error', Boolean(isError));
}

function updateVaccineHint() {
  const select = element('forecastVaccine');
  const hint = element('forecastVaccineHint');
  if (!select || !hint) return;
  const option = select.selectedOptions[0];
  hint.textContent = option?.dataset.category || 'Managed vaccine series';
  const source = option?.dataset.source || 'Synthetic generator';
  const sourcePill = element('forecastSource');
  if (sourcePill) sourcePill.textContent = source;
}

function renderMetrics(data) {
  const metrics = data.metrics || {};
  const mcapeSd = metrics.mcape_sd;
  element('fcMae').textContent = num(metrics.mae, 2);
  element('fcMcape').textContent = metrics.mcape === null || metrics.mcape === undefined ? '—' : pctValue(metrics.mcape, 2);
  element('fcMcapeSub').textContent =
    metrics.mcape === null || metrics.mcape === undefined
      ? 'no non-zero windows'
      : `± ${num(mcapeSd, 2)}% · ${int(metrics.mcape_windows)} windows · w=${int(metrics.evaluation_window)}d`;
  element('fcRmse').textContent = num(metrics.rmse, 2);
  element('fcModel').textContent = data.best_model_label || data.model?.label || '—';
  element('fcModelSub').textContent = `CV MAE ${num(data.tuning?.best_cv_mae, 2)} · ${int(data.tuning?.trials)} trials`;
}

function renderChart(data) {
  const chart = data.chart || {};
  const canvas = element('forecastChart');
  const empty = element('forecastEmpty');
  const hasData = Array.isArray(chart.labels) && chart.labels.length > 0 && (chart.actual || []).some(Number.isFinite);
  toggleEmpty(empty, !hasData);
  if (!hasData) return;

  element('forecastChartSub').textContent = `${longDate(data.train_end)} → ${longDate(data.split_date)} · ${int(data.request?.horizon)}-day recursive hold-out`;
  element('forecastSplitNote').textContent = `split ${data.split_date}`;
  element('forecastCached').textContent = data.cached ? 'cache hit' : 'fresh run';

  lineChart(canvas, {
    labels: chart.labels,
    splitIndex: chart.split_index,
    splitLabel: chart.split_label ? shortDate(chart.split_label) : '',
    series: [
      {
        name: 'Observed',
        color: '#42f5c8',
        data: chart.actual,
        width: 1.9,
        area: true,
        areaColor: 'rgba(66, 245, 200, 0.16)',
      },
      {
        name: 'Forecast',
        color: '#7be0ff',
        data: chart.predicted,
        width: 2.1,
        glow: true,
      },
    ],
    band: {
      lower: chart.lower,
      upper: chart.upper,
      color: 'rgba(123, 224, 255, 0.1)',
    },
    xFormat: shortDate,
    yTicks: 4,
  });
  canvas.setAttribute(
    'aria-label',
    `Observed and recursive vaccine demand forecast from ${data.train_start} to ${data.split_date} plus ${data.request?.horizon} forecast days.`,
  );
}

function renderResiduals(data) {
  const residuals = data.residuals || {};
  const values = residuals.values || [];
  const summary = residuals.summary || {};
  const histogram = residuals.histogram || {};
  toggleEmpty(element('residualEmpty'), values.length === 0);
  element('residualCount').textContent = `${int(values.length)} OOF errors`;
  if (!values.length) return;

  histogramChart(element('residualChart'), {
    edges: histogram.bin_edges || [],
    counts: histogram.counts || [],
    markers: [
      { value: summary.p5, color: '#ffbe55', label: 'P5' },
      { value: summary.p95, color: '#b58cff', label: 'P95' },
    ],
    color: 'rgba(123, 224, 255, 0.7)',
    colorEnd: 'rgba(66, 245, 200, 0.12)',
    yTicks: 3,
  });

  renderMiniStats(element('residualStats'), [
    { label: 'mean', value: num(summary.mean, 2) },
    { label: 'sd', value: num(summary.sd, 2) },
    { label: 'p5', value: num(summary.p5, 2) },
    { label: 'p95', value: num(summary.p95, 2) },
  ]);
}

function renderBenchmark(data) {
  const rows = data.benchmark || [];
  const body = element('benchmarkBody');
  if (!body) return;
  if (!rows.length) {
    setTableMessage(body, 4, 'No benchmark rows returned.');
    return;
  }
  body.innerHTML = rows
    .map((row) => {
      const unavailable = row.status === 'unavailable';
      const selected = Boolean(row.selected);
      const status = unavailable
        ? '<span class="pill pill-neutral">unavailable</span>'
        : selected
          ? '<span class="pill pill-mint"><span class="status-dot"></span>selected</span>'
          : `<span class="pill pill-neutral">${escapeHtml(row.note || 'benchmark')}</span>`;
      return `
        <tr class="${selected ? 'row-selected' : ''} ${unavailable ? 'row-muted' : ''}">
          <td>
            <span class="model-cell">
              <span class="model-dot" style="--dot:${selected ? '#42f5c8' : unavailable ? '#64878a' : '#7be0ff'}"></span>
              ${escapeHtml(row.model)}
            </span>
          </td>
          <td class="num">${unavailable ? '—' : num(row.mae, 2)}</td>
          <td class="num">${unavailable || row.mcape === null ? '—' : `${num(row.mcape, 2)}%`}</td>
          <td>${status}</td>
        </tr>`;
    })
    .join('');
  const selected = rows.find((row) => row.selected);
  const note = element('tuningNote');
  if (note && selected) {
    note.textContent = `${selected.model} selected · ${selected.note} · benchmark shares the same hold-out span and recursive protocol.`;
  }
}

function renderFeatures(data) {
  const features = data.features || {};
  const chips = element('featureChips');
  if (!chips) return;
  const items = [];
  (features.lags || []).slice(0, 8).forEach((lag) => items.push({ label: `lag ${lag}`, tone: 'chip-lag' }));
  (features.rolling_windows || []).slice(0, 6).forEach((window) => items.push({ label: `rw ${window}d`, tone: '' }));
  ['DOW', 'month', 'bookings'].forEach((label) => items.push({ label, tone: '' }));
  chips.innerHTML = items
    .map((item) => `<span class="chip ${item.tone}">${escapeHtml(item.label)}</span>`)
    .join('');
  if (!items.length) chips.innerHTML = '<span class="chip chip-muted">No features reported</span>';
}

function render(data) {
  state.last = data;
  renderMetrics(data);
  renderChart(data);
  renderResiduals(data);
  renderBenchmark(data);
  renderFeatures(data);
  updateVaccineHint();
}

async function runForecast() {
  if (state.running) return;
  const form = element('forecastForm');
  const button = element('forecastRun');
  if (!form || !button) return;

  const payload = {
    vaccine: element('forecastVaccine').value,
    horizon: numberValue(element('forecastHorizon'), 90),
    model: element('forecastModel').value,
    trials: numberValue(element('forecastTrials'), 3),
  };

  state.running = true;
  setBusy(button, true, payload.model === 'auto' ? 'Tuning models' : 'Training');
  setSectionState('running', 'warn');
  setHint('Building causal features, tuning, and forecasting recursively…');
  setStatusPill('Engine busy', false);
  const started = performance.now();

  try {
    const data = await api.post('/api/forecast', payload);
    render(data);
    const seconds = ((performance.now() - started) / 1000).toFixed(1);
    setSectionState(data.cached ? 'cached' : 'ready', 'ok');
    setHint(`${data.best_model_label} · ${seconds}s · ${data.cached ? 'served from cache' : 'fresh model'} · MAE ${num(data.metrics?.mae, 2)}`);
    setStatusPill('MC Engine Ready', false);
    toast('Forecast complete', `${data.best_model_label} · MAE ${num(data.metrics?.mae, 2)} doses · ${payload.horizon}-day horizon.`, 'success');
  } catch (error) {
    const message = error instanceof ApiError ? error.message : 'Unexpected forecast failure.';
    setSectionState('failed', 'bad');
    setHint(message, true);
    setStatusPill('Engine error', true);
    toast('Forecast failed', message, 'error');
  } finally {
    setBusy(button, false);
    state.running = false;
  }
}

export function initForecast() {
  const form = element('forecastForm');
  if (!form) return;
  updateVaccineHint();
  element('forecastVaccine')?.addEventListener('change', updateVaccineHint);
  form.addEventListener('submit', (event) => {
    event.preventDefault();
    runForecast();
  });
}

export function runDefaultForecast() {
  if (!state.last) runForecast();
}

export function getLastForecast() {
  return state.last;
}
