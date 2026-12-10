/**
 * API client for the Vaccine Intelligence Platform.
 *
 * Every request funnels through `request()` so the UI gets one error type,
 * one timeout policy and consistent JSON handling.
 */

const DEFAULT_TIMEOUT = 120000;

export class ApiError extends Error {
  constructor(message, options = {}) {
    super(message);
    this.name = 'ApiError';
    this.status = options.status ?? 0;
    this.code = options.code ?? 'network_error';
    this.details = options.details ?? {};
    this.requestId = options.requestId ?? '';
  }

  get isValidation() {
    return this.status === 400;
  }

  get isDomain() {
    return this.status === 422;
  }

  get isAuth() {
    return this.status === 401 || this.status === 403;
  }

  get isRateLimited() {
    return this.status === 429;
  }
}

async function request(path, { method = 'GET', body, headers = {}, token = '', timeout = DEFAULT_TIMEOUT } = {}) {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeout);
  const requestHeaders = { Accept: 'application/json', ...headers };
  if (token) requestHeaders['X-Admin-Token'] = token;

  try {
    const response = await fetch(path, {
      method,
      headers: requestHeaders,
      body,
      signal: controller.signal,
      credentials: 'same-origin',
    });

    const contentType = response.headers.get('content-type') || '';
    let payload = null;
    if (contentType.includes('application/json')) {
      payload = await response.json().catch(() => null);
    } else {
      const text = await response.text().catch(() => '');
      payload = text ? { message: text } : null;
    }

    if (!response.ok) {
      throw new ApiError(
        payload?.message || `Request failed with status ${response.status}.`,
        {
          status: response.status,
          code: payload?.error || 'http_error',
          details: payload?.details || {},
          requestId: response.headers.get('X-Request-ID') || '',
        },
      );
    }
    return payload;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (error.name === 'AbortError') {
      throw new ApiError('The analysis took too long. Increase server capacity or lower the trial count.', {
        status: 408,
        code: 'timeout',
      });
    }
    throw new ApiError('Could not reach the analysis engine. Check that the server is running.', {
      status: 0,
      code: 'network_error',
    });
  } finally {
    window.clearTimeout(timer);
  }
}

export const api = {
  get(path, options = {}) {
    return request(path, { ...options, method: 'GET' });
  },

  post(path, payload, options = {}) {
    return request(path, {
      ...options,
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
      body: JSON.stringify(payload ?? {}),
    });
  },

  upload(path, formData, token = '') {
    return request(path, { method: 'POST', body: formData, token, timeout: 60000 });
  },

  clearCache(token = '') {
    return request('/api/admin/cache/clear', { method: 'POST', body: '{}', headers: { 'Content-Type': 'application/json' }, token });
  },

  resetVaccine(code, token = '') {
    return request(`/api/admin/reset/${encodeURIComponent(code)}`, {
      method: 'POST',
      body: '{}',
      headers: { 'Content-Type': 'application/json' },
      token,
    });
  },

  health() {
    return request('/health', { timeout: 8000 });
  },
};

const TOKEN_KEY = 'vi.admin.token';

export function loadAdminToken() {
  try {
    return window.sessionStorage.getItem(TOKEN_KEY) || '';
  } catch {
    return '';
  }
}

export function saveAdminToken(token) {
  try {
    if (token) window.sessionStorage.setItem(TOKEN_KEY, token);
    else window.sessionStorage.removeItem(TOKEN_KEY);
  } catch {
    /* sessionStorage may be unavailable in hardened browsers */
  }
}
