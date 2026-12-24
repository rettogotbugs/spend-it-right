import type {
  CampaignBacktestResponse,
  CampaignPlanRequest,
  CampaignPlanResponse,
  CampaignRevisionRequest,
  CampaignRevisionResponse,
  CreatorsResponse,
  HealthResponse,
  ModelReportResponse,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");

function parsePositiveInt(raw: string | undefined, fallback: number): number {
  if (!raw) return fallback;
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

export const API_TIMEOUTS_MS = {
  healthWarm: 15_000,
  reportWarm: 15_000,
  creatorsWarm: 20_000,
  planWarm: 30_000,
  backtestWarm: 45_000,
  coldStart: parsePositiveInt(import.meta.env.VITE_API_COLD_START_TIMEOUT_MS, 90_000),
} as const;

export class ApiClientError extends Error {
  readonly statusCode: number;
  readonly errorCode: string;
  readonly missingArtifacts: string[];

  constructor(
    message: string,
    statusCode = 0,
    errorCode = "API_ERROR",
    missingArtifacts: string[] = []
  ) {
    super(message);
    this.name = "ApiClientError";
    this.statusCode = statusCode;
    this.errorCode = errorCode;
    this.missingArtifacts = missingArtifacts;
  }
}

export function isTransientConnectionError(err: unknown): boolean {
  if (!(err instanceof ApiClientError)) return false;
  if (err.errorCode === "NETWORK_ERROR" || err.errorCode === "TIMEOUT") {
    return true;
  }
  if (err.errorCode === "MODEL_NOT_READY" || err.errorCode === "INFEASIBLE_BUDGET" || err.errorCode === "VALIDATION_ERROR") {
    return false;
  }
  return err.statusCode === 502 || err.statusCode === 503 || err.statusCode === 504;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function sleepWithAbort(ms: number, signal?: AbortSignal): Promise<void> {
  if (ms <= 0) return Promise.resolve();
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new ApiClientError("Request cancelled.", 0, "ABORTED"));
      return;
    }
    const timer = globalThis.setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      globalThis.clearTimeout(timer);
      reject(new ApiClientError("Request cancelled.", 0, "ABORTED"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function waitWhilePageHidden(signal?: AbortSignal): Promise<void> {
  if (typeof document === "undefined" || document.visibilityState !== "hidden") {
    return Promise.resolve();
  }
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new ApiClientError("Request cancelled.", 0, "ABORTED"));
      return;
    }
    const onVisible = () => {
      if (document.visibilityState !== "hidden") {
        cleanup();
        resolve();
      }
    };
    const onAbort = () => {
      cleanup();
      reject(new ApiClientError("Request cancelled.", 0, "ABORTED"));
    };
    const cleanup = () => {
      document.removeEventListener("visibilitychange", onVisible);
      signal?.removeEventListener("abort", onAbort);
    };
    document.addEventListener("visibilitychange", onVisible);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

interface RequestOptions<T> {
  method?: string;
  body?: unknown;
  timeoutMs?: number;
  retries?: number;
  retryBaseDelayMs?: number;
  signal?: AbortSignal;
  onRetry?: (attempt: number, err: ApiClientError, delayMs: number) => void;
  validate?: (data: unknown) => data is T;
}

async function requestOnce<T>(
  path: string,
  options: RequestOptions<T>
): Promise<T> {
  const { method = "GET", body, timeoutMs = 15_000, signal, validate } = options;
  const controller = new AbortController();
  let timedOut = false;

  const onExternalAbort = () => controller.abort();
  if (signal?.aborted) {
    throw new ApiClientError("Request cancelled.", 0, "ABORTED");
  }
  signal?.addEventListener("abort", onExternalAbort, { once: true });

  const timer = globalThis.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      method,
      headers: {
        "Content-Type": "application/json",
      },
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });
  } catch (err) {
    globalThis.clearTimeout(timer);
    signal?.removeEventListener("abort", onExternalAbort);
    if (err instanceof DOMException && err.name === "AbortError") {
      if (!timedOut && signal?.aborted) {
        throw new ApiClientError("Request cancelled.", 0, "ABORTED");
      }
      throw new ApiClientError(
        `Request to ${path} timed out after ${Math.round(timeoutMs / 1000)}s.`,
        408,
        "TIMEOUT"
      );
    }
    throw new ApiClientError(
      "Unable to reach the SPEND IT RIGHT backend right now.",
      0,
      "NETWORK_ERROR"
    );
  }
  globalThis.clearTimeout(timer);
  signal?.removeEventListener("abort", onExternalAbort);

  let parsedBody: unknown = null;
  try {
    parsedBody = await response.json();
  } catch {
    if (!response.ok) {
      throw new ApiClientError(`Server returned HTTP ${response.status}.`, response.status, "HTTP_ERROR");
    }
    throw new ApiClientError("Server returned non-JSON response.", response.status, "INVALID_JSON");
  }

  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    let errorCode = "HTTP_ERROR";
    let missingArtifacts: string[] = [];

    if (isRecord(parsedBody) && "detail" in parsedBody) {
      const detail = parsedBody.detail;
      if (isRecord(detail)) {
        if (typeof detail.message === "string") message = detail.message;
        if (typeof detail.code === "string") errorCode = detail.code;
        if (Array.isArray(detail.missing_artifacts)) {
          missingArtifacts = detail.missing_artifacts.filter((x): x is string => typeof x === "string");
        }
      } else if (typeof detail === "string") {
        message = detail;
      } else if (Array.isArray(detail)) {
        const msgs = detail
          .map((item) => (isRecord(item) && typeof item.msg === "string" ? item.msg : null))
          .filter((x): x is string => x !== null);
        if (msgs.length > 0) message = msgs.join("; ");
        errorCode = "VALIDATION_ERROR";
      }
    }

    throw new ApiClientError(message, response.status, errorCode, missingArtifacts);
  }

  if (validate && !validate(parsedBody)) {
    throw new ApiClientError(
      `Unexpected response structure from ${path}.`,
      response.status,
      "INVALID_SCHEMA"
    );
  }

  return parsedBody as T;
}

async function requestJson<T>(
  path: string,
  options: RequestOptions<T> = {}
): Promise<T> {
  const {
    method = "GET",
    retries = method.toUpperCase() === "GET" ? 2 : 0,
    retryBaseDelayMs = 1_500,
    signal,
    onRetry,
  } = options;

  // Never blindly retry non-idempotent POST/PUT/PATCH/DELETE requests inside generic client helper
  const maxAttempts = method.toUpperCase() === "GET" ? 1 + Math.max(0, retries) : 1;

  for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
    await waitWhilePageHidden(signal);
    try {
      return await requestOnce(path, options);
    } catch (err) {
      const canRetry =
        attempt < maxAttempts &&
        !signal?.aborted &&
        err instanceof ApiClientError &&
        isTransientConnectionError(err);

      if (!canRetry) {
        throw err;
      }
      const delayMs = Math.min(retryBaseDelayMs * 2 ** (attempt - 1), 12_000);
      onRetry?.(attempt, err, delayMs);
      await sleepWithAbort(delayMs, signal);
    }
  }

  throw new ApiClientError("Backend request failed after retries.", 0, "NETWORK_ERROR");
}

export interface ApiCallOptions {
  coldStart?: boolean;
  timeoutMs?: number;
  retries?: number;
  retryBaseDelayMs?: number;
  signal?: AbortSignal;
  onRetry?: (attempt: number, err: ApiClientError, delayMs: number) => void;
}

export function fetchHealth(opts: ApiCallOptions = {}): Promise<HealthResponse> {
  const timeoutMs =
    opts.timeoutMs ?? (opts.coldStart ? API_TIMEOUTS_MS.coldStart : API_TIMEOUTS_MS.healthWarm);
  return requestJson<HealthResponse>("/api/health", {
    timeoutMs,
    retries: opts.retries ?? (opts.coldStart ? 3 : 1),
    retryBaseDelayMs: opts.retryBaseDelayMs ?? 1_500,
    signal: opts.signal,
    onRetry: opts.onRetry,
    validate: (d): d is HealthResponse =>
      isRecord(d) && typeof d.status === "string" && typeof d.model_ready === "boolean",
  });
}

export function fetchModelReport(opts: ApiCallOptions = {}): Promise<ModelReportResponse> {
  const timeoutMs =
    opts.timeoutMs ?? (opts.coldStart ? API_TIMEOUTS_MS.coldStart : API_TIMEOUTS_MS.reportWarm);
  return requestJson<ModelReportResponse>("/api/model/report", {
    timeoutMs,
    retries: opts.retries ?? 2,
    retryBaseDelayMs: opts.retryBaseDelayMs ?? 1_500,
    signal: opts.signal,
    onRetry: opts.onRetry,
    validate: (d): d is ModelReportResponse =>
      isRecord(d) && typeof d.available === "boolean" && typeof d.status === "string",
  });
}

export function fetchCreators(
  limit = 100,
  opts: ApiCallOptions = {}
): Promise<CreatorsResponse> {
  const timeoutMs =
    opts.timeoutMs ?? (opts.coldStart ? API_TIMEOUTS_MS.coldStart : API_TIMEOUTS_MS.creatorsWarm);
  return requestJson<CreatorsResponse>(`/api/creators?limit=${limit}`, {
    timeoutMs,
    retries: opts.retries ?? 2,
    retryBaseDelayMs: opts.retryBaseDelayMs ?? 1_500,
    signal: opts.signal,
    onRetry: opts.onRetry,
    validate: (d): d is CreatorsResponse =>
      isRecord(d) && typeof d.available === "boolean" && Array.isArray(d.creators),
  });
}

export function createCampaignPlan(
  payload: CampaignPlanRequest,
  opts: ApiCallOptions = {}
): Promise<CampaignPlanResponse> {
  const timeoutMs =
    opts.timeoutMs ?? (opts.coldStart ? API_TIMEOUTS_MS.coldStart : API_TIMEOUTS_MS.planWarm);
  return requestJson<CampaignPlanResponse>("/api/campaign/plan", {
    method: "POST",
    body: payload,
    timeoutMs,
    retries: 0,
    signal: opts.signal,
    validate: (d): d is CampaignPlanResponse =>
      isRecord(d) &&
      typeof d.campaign_id === "string" &&
      typeof d.budget_inr === "number" &&
      Array.isArray(d.selected_creators),
  });
}

export function reviseCampaignPlan(
  payload: CampaignRevisionRequest,
  opts: ApiCallOptions = {}
): Promise<CampaignRevisionResponse> {
  const timeoutMs =
    opts.timeoutMs ?? (opts.coldStart ? API_TIMEOUTS_MS.coldStart : API_TIMEOUTS_MS.planWarm);
  return requestJson<CampaignRevisionResponse>("/api/campaign/revise", {
    method: "POST",
    body: payload,
    timeoutMs,
    retries: 0,
    signal: opts.signal,
    validate: (d): d is CampaignRevisionResponse =>
      isRecord(d) && isRecord(d.revised_plan) && isRecord(d.diff),
  });
}

export function runCampaignBacktest(
  payload: {
    budget_inr: number;
    eval_window_days?: number;
  },
  opts: ApiCallOptions = {}
): Promise<CampaignBacktestResponse> {
  const timeoutMs =
    opts.timeoutMs ?? (opts.coldStart ? API_TIMEOUTS_MS.coldStart : API_TIMEOUTS_MS.backtestWarm);
  return requestJson<CampaignBacktestResponse>("/api/campaign/backtest", {
    method: "POST",
    body: payload,
    timeoutMs,
    retries: 0,
    signal: opts.signal,
    validate: (d): d is CampaignBacktestResponse =>
      isRecord(d) && typeof d.num_cutoffs === "number" && Array.isArray(d.cutoffs),
  });
}

/**
 * Wake a cold-started Render Free backend via bounded idempotent GET /api/health
 * checks with exponential backoff, stopping cleanly on abort or visibility pause.
 */
export async function wakeBackendHealth(options: {
  maxTotalMs?: number;
  probeTimeoutMs?: number;
  baseDelayMs?: number;
  maxAttempts?: number;
  signal?: AbortSignal;
  onAttempt?: (attempt: number) => void;
} = {}): Promise<HealthResponse> {
  const maxTotalMs = options.maxTotalMs ?? API_TIMEOUTS_MS.coldStart;
  const probeTimeoutMs = options.probeTimeoutMs ?? 35_000;
  const baseDelayMs = options.baseDelayMs ?? 1_500;
  const maxAttempts = options.maxAttempts ?? 4;
  const startedAt = Date.now();
  let lastError: unknown = null;

  for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
    await waitWhilePageHidden(options.signal);
    if (options.signal?.aborted) {
      throw new ApiClientError("Wake cancelled.", 0, "ABORTED");
    }

    const elapsed = Date.now() - startedAt;
    const remainingBudget = Math.max(2_000, maxTotalMs - elapsed);
    const currentTimeout = Math.min(probeTimeoutMs, remainingBudget);
    options.onAttempt?.(attempt);

    try {
      return await fetchHealth({
        timeoutMs: currentTimeout,
        retries: 0,
        signal: options.signal,
      });
    } catch (err) {
      lastError = err;
      if (!isTransientConnectionError(err)) {
        throw err;
      }
      const nextElapsed = Date.now() - startedAt;
      if (attempt >= maxAttempts || nextElapsed >= maxTotalMs) {
        break;
      }
      const backoff = Math.min(baseDelayMs * 2 ** (attempt - 1), 10_000, Math.max(500, maxTotalMs - nextElapsed));
      await sleepWithAbort(backoff, options.signal);
    }
  }

  if (lastError instanceof Error) {
    throw lastError;
  }
  throw new ApiClientError(
    "Backend remained unavailable after cold-start recovery attempts.",
    0,
    "NETWORK_ERROR"
  );
}
