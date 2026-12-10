/** Inventory simulation section controller. */

import { api, ApiError } from '../core/api.js';
import {
  element,
  escapeHtml,
  int,
  num,
  numberValue,
  pct,
  pctValue,
  probPct,
  radioValue,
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

function setHint(text, isError = false) {
  const hint = element('inventoryStatus');
  if (!hint) return;
  hint.textContent = text;
  hint.classList.toggle('is-error', Boolean(isError));
}

function renderKpis(data) {
  element('invRop').textContent = num(data.rop, 1);
  element('invQstar').textContent = int(data.q_star);
  element('invStockout').textContent = probPct(data.stockout_prob);
  element('invStockoutSub').textContent = `target ≤ ${pct(data.constraints?.theta, 1)} · ${int(data.iterations)} sims`;
  element('invDos').textContent = num(data.mean_days_of_supply, 2);
  element('invDosSub').textContent = `band ${int(data.constraints?.target_days)}–${int(data.constraints?.dmax)} days`;
  element('invVar5').textContent = num(data.var_5, 2);
  element('invVar95').textContent = num(data.var_95, 2);
  element('invDlt').textContent = num(data.dlt, 1);
  element('invSs').textContent = num(data.ss, 1);
  element('invSsSub').textContent = `e\u209A ${num(data.e_p, 2)} × LT ${int(data.request?.lead_time)}d`;
  element('inventoryModel').textContent = data.model?.label || '—';
  element('inventoryIterations').textContent = `${int(data.iterations)} iterations`;
  element('inventoryDosPill').textContent = `P${int(data.request?.percentile)} safety stock`;
  element('inventorySearchPill').textContent = `Δ ${int(data.delta)} · ${int(data.phase1_trace?.length + data.phase2_trace?.length)} steps`;
}

function renderBanner(data) {
  const banner = element('inventoryBanner');
  if (!banner) return;
  banner.hidden = false;
  banner.classList.remove('is-warn', 'is-bad');
  const stockoutOk = data.constraints?.stockout_ok;
  const durationOk = data.constraints?.duration_ok;
  const feasible = Boolean(data.feasible);
  let title = 'Policy feasible';
  let text = 'Both the stock-out target and the days-of-supply band are satisfied.';
  let glyph = '✓';
  if (!feasible) {
    banner.classList.add(stockoutOk ? 'is-warn' : 'is-bad');
    glyph = '!';
    if (!stockoutOk && !durationOk) {
      title = 'Policy violates both constraints';
      text = `Stock-out probability is ${probPct(data.stockout_prob)} (target ≤ ${pct(data.constraints?.theta, 1)}) and mean duration is ${num(data.mean_days_of_supply, 2)} days.`;
    } else if (!stockoutOk) {
      title = 'Availability constraint missed';
      text = `Simulated stock-out probability is ${probPct(data.stockout_prob)}, above the ${pct(data.constraints?.theta, 1)} target.`;
    } else {
      title = 'Duration constraint missed';
      text = `Mean days of supply is ${num(data.mean_days_of_supply, 2)} days, outside the ${int(data.constraints?.target_days)}–${int(data.constraints?.dmax)} day band.`;
    }
  }
  banner.querySelector('.policy-icon').textContent = glyph;
  element('inventoryBannerTitle').textContent = title;
  element('inventoryBannerText').textContent = text;
  setPill(element('inventoryFlag'), feasible ? 'feasible' : 'review required', feasible ? 'ok' : stockoutOk ? 'warn' : 'bad');
}

function renderCharts(data) {
  const forecastCurve = data.forecast_curve || [];
  const ropCurve = data.rop_curve || [];
  const canvas = element('inventoryChart');
  const empty = element('inventoryEmpty');
  const hasCurve = forecastCurve.length > 0 && ropCurve.length > 0;
  toggleEmpty(empty, !hasCurve);
  if (hasCurve) {
    const labels = forecastCurve.map((row) => row.date);
    element('inventoryChartSub').textContent = `${int(forecastCurve.length)} days · ${data.model?.label} forecast · lead time ${int(data.request?.lead_time)}d`;
    lineChart(canvas, {
      labels,
      series: [
        {
          name: 'Forecast',
          color: '#42f5c8',
          data: forecastCurve.map((row) => row.forecast),
          width: 1.9,
          area: true,
          areaColor: 'rgba(66, 245, 200, 0.14)',
        },
        {
          name: 'Reorder point',
          color: '#7be0ff',
          data: ropCurve.map((row) => row.rop),
          width: 2.1,
          glow: true,
        },
        {
          name: 'Lead-time demand',
          color: '#b58cff',
          data: ropCurve.map((row) => row.dlt),
          width: 1.4,
          dashed: true,
        },
      ],
      xFormat: shortDate,
      yTicks: 4,
    });
    canvas.setAttribute(
      'aria-label',
      `Daily forecast, lead-time demand and reorder point across ${forecastCurve.length} days.`,
    );
  }

  const distribution = data.dos_distribution || {};
  const histogram = distribution.histogram || {};
  const dosCanvas = element('dosChart');
  const dosEmpty = element('dosEmpty');
  const hasDistribution = (histogram.counts || []).length > 0;
  toggleEmpty(dosEmpty, !hasDistribution);
  if (hasDistribution) {
    histogramChart(dosCanvas, {
      edges: histogram.bin_edges || [],
      counts: histogram.counts || [],
      markers: [
        { value: distribution.var_5, color: '#ffbe55', label: 'VaR 5' },
        { value: distribution.mean, color: '#42f5c8', label: 'mean' },
        { value: distribution.var_95, color: '#b58cff', label: 'VaR 95' },
      ],
      color: 'rgba(66, 245, 200, 0.68)',
      colorEnd: 'rgba(123, 224, 255, 0.1)',
      yTicks: 3,
    });
    dosCanvas.setAttribute(
      'aria-label',
      `Days-of-supply distribution with mean ${distribution.mean} and 5th percentile ${distribution.var_5}.`,
    );
    renderMiniStats(element('dosStats'), [
      { label: 'mean', value: num(distribution.mean, 2) },
      { label: 'VaR 5', value: num(distribution.var_5, 2) },
      { label: 'VaR 95', value: num(distribution.var_95, 2) },
      { label: 'range', value: `${num(distribution.min, 1)}–${num(distribution.max, 1)}` },
    ]);
  } else {
    renderMiniStats(element('dosStats'), []);
  }
}

function renderTrace(data) {
  const body = element('inventoryTraceBody');
  if (!body) return;
  const rows = [...(data.phase1_trace || []), ...(data.phase2_trace || [])];
  if (!rows.length) {
    setTableMessage(body, 5, 'No search trace returned.');
    return;
  }
  body.innerHTML = rows
    .slice(-40)
    .map((row) => {
      const stage = row.stage === 'phase1' ? 'Expand' : row.stage === 'reconcile' ? 'Reconcile' : 'Descend';
      return `
        <tr class="${row.feasible ? '' : 'row-muted'}">
          <td>${escapeHtml(stage)}</td>
          <td class="num">${int(row.q)}</td>
          <td class="num">${probPct(row.stockout_prob)}</td>
          <td class="num">${num(row.mean_dos, 2)}</td>
          <td>${
            row.feasible
              ? '<span class="pill pill-ok"><span class="status-dot"></span>yes</span>'
              : '<span class="pill pill-neutral">no</span>'
          }</td>
        </tr>`;
    })
    .join('');
}

function render(data) {
  state.last = data;
  renderKpis(data);
  renderBanner(data);
  renderCharts(data);
  renderTrace(data);
}

async function runInventory() {
  if (state.running) return;
  const button = element('inventoryRun');
  if (!button) return;

  const payload = {
    vaccine: element('inventoryVaccine').value,
    percentile: Number(radioValue(element('inventoryPercentile'), '95')),
    horizon: numberValue(element('inventoryHorizon'), 90),
    lead_time: numberValue(element('inventoryLead'), 5),
    target_days: numberValue(element('inventoryTarget'), 45),
    dmax: numberValue(element('inventoryDmax'), 60),
    theta: numberValue(element('inventoryTheta'), 0.05),
    model: 'auto',
    trials: Number(document.body.dataset.defaultTrials) || 3,
  };

  if (payload.dmax <= payload.target_days) {
    setHint('D_max must be greater than D_min.', true);
    toast('Check the duration band', 'D_max must be greater than D_min.', 'warn');
    element('inventoryDmax').focus();
    return;
  }
  if (!(payload.theta > 0 && payload.theta < 1)) {
    setHint('Theta must be between 0 and 1 (for example 0.05).', true);
    element('inventoryTheta').focus();
    return;
  }

  state.running = true;
  setBusy(button, true, 'Simulating');
  setPill(element('inventoryState'), 'running', 'warn');
  setHint('Resampling residuals, recalculating daily ROP, searching Q*…');
  setStatusPill('Monte Carlo running', false);
  const started = performance.now();

  try {
    const data = await api.post('/api/inventory', payload);
    render(data);
    const seconds = ((performance.now() - started) / 1000).toFixed(1);
    setPill(element('inventoryState'), data.cached ? 'cached' : 'ready', 'ok');
    setHint(
      `Q* ${int(data.q_star)} · ${data.feasible ? 'feasible' : 'needs review'} · ${int(data.iterations)} iterations · ${seconds}s`,
      false,
    );
    setStatusPill('MC Engine Ready', false);
    toast(
      `P${payload.percentile} policy simulated`,
      `ROP ${num(data.rop, 1)} · Q* ${int(data.q_star)} · stock-out ${probPct(data.stockout_prob)} · mean DoS ${num(data.mean_days_of_supply, 2)} days.`,
      'success',
    );
  } catch (error) {
    const message = error instanceof ApiError ? error.message : 'Unexpected simulation failure.';
    setPill(element('inventoryState'), 'failed', 'bad');
    setHint(message, true);
    setStatusPill('Engine error', true);
    toast('Simulation failed', message, 'error');
  } finally {
    setBusy(button, false);
    state.running = false;
  }
}

export function initInventory() {
  const form = element('inventoryForm');
  if (!form) return;
  form.addEventListener('submit', (event) => {
    event.preventDefault();
    runInventory();
  });
}

export function runInventoryFor(code, percentile = 95) {
  const select = element('inventoryVaccine');
  if (!select) return;
  select.value = code;
  const radios = document.querySelectorAll('#inventoryPercentile input[type="radio"]');
  radios.forEach((radio) => {
    radio.checked = Number(radio.value) === Number(percentile);
  });
  runInventory();
}

export function getLastInventory() {
  return state.last;
}
