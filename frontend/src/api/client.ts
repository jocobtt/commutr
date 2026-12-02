import type { Disruption, RoutesResponse, Scenario } from '../types';

const BASE = '/api/v1';

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

async function request<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(`${BASE}${path}`, {
    method: body === undefined ? 'GET' : 'POST',
    headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
    signal: AbortSignal.timeout(180_000), // the LLM fallback level can take minutes
  });
  if (!response.ok) {
    const data = await response.json().catch(() => null);
    const message =
      response.status === 429
        ? 'Too many requests. Wait a minute and try again.'
        : typeof data?.detail === 'string'
          ? data.detail
          : `Request failed (${response.status})`;
    throw new ApiError(response.status, message);
  }
  return response.json() as Promise<T>;
}

export const getRoutes = (origin: string, destination: string) =>
  request<RoutesResponse>('/routes', { origin, destination });

export const getDisruptions = () =>
  request<{ disruptions: Disruption[] }>('/disruptions').then((r) => r.disruptions);

/** Resolves to null when the backend is not in demo mode (the endpoint does not exist). */
export const getScenario = () =>
  request<Scenario>('/demo/scenario').catch((err) => {
    if (err instanceof ApiError && err.status === 404) return null;
    throw err;
  });

export const setScenario = (change: Partial<Scenario>) =>
  request<Scenario>('/demo/scenario', change);
