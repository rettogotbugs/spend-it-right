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

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

async function requestJson<T>(
  path: string,
  options: {
    method?: string;
    body?: unknown;
    timeoutMs?: number;
    validate?: (data: unknown) => data is T;
  } = {}
): Promise<T> {
  const { method = "GET", body, timeoutMs = 15_000, validate } = options;
  const controller = new AbortController();
  const timer = globalThis.setTimeout(() => controller.abort(), timeoutMs);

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
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiClientError(
        `Request to ${path} timed out after ${Math.round(timeoutMs / 1000)}s.`,
        408,
        "TIMEOUT"
      );
    }
    throw new ApiClientError(
      "Unable to connect to the SPEND IT RIGHT backend API. Confirm FastAPI is running.",
      0,
      "NETWORK_ERROR"
    );
  }
  globalThis.clearTimeout(timer);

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

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health", {
    timeoutMs: 10_000,
    validate: (d): d is HealthResponse =>
      isRecord(d) && typeof d.status === "string" && typeof d.model_ready === "boolean",
  });
}

export function fetchModelReport(): Promise<ModelReportResponse> {
  return requestJson<ModelReportResponse>("/api/model/report", {
    timeoutMs: 12_000,
    validate: (d): d is ModelReportResponse =>
      isRecord(d) && typeof d.available === "boolean" && typeof d.status === "string",
  });
}

export function fetchCreators(limit = 100): Promise<CreatorsResponse> {
  return requestJson<CreatorsResponse>(`/api/creators?limit=${limit}`, {
    timeoutMs: 15_000,
    validate: (d): d is CreatorsResponse =>
      isRecord(d) && typeof d.available === "boolean" && Array.isArray(d.creators),
  });
}

export function createCampaignPlan(payload: CampaignPlanRequest): Promise<CampaignPlanResponse> {
  return requestJson<CampaignPlanResponse>("/api/campaign/plan", {
    method: "POST",
    body: payload,
    timeoutMs: 30_000,
    validate: (d): d is CampaignPlanResponse =>
      isRecord(d) &&
      typeof d.campaign_id === "string" &&
      typeof d.budget_inr === "number" &&
      Array.isArray(d.selected_creators),
  });
}

export function reviseCampaignPlan(
  payload: CampaignRevisionRequest
): Promise<CampaignRevisionResponse> {
  return requestJson<CampaignRevisionResponse>("/api/campaign/revise", {
    method: "POST",
    body: payload,
    timeoutMs: 30_000,
    validate: (d): d is CampaignRevisionResponse =>
      isRecord(d) && isRecord(d.revised_plan) && isRecord(d.diff),
  });
}

export function runCampaignBacktest(payload: {
  budget_inr: number;
  eval_window_days?: number;
}): Promise<CampaignBacktestResponse> {
  return requestJson<CampaignBacktestResponse>("/api/campaign/backtest", {
    method: "POST",
    body: payload,
    timeoutMs: 45_000,
    validate: (d): d is CampaignBacktestResponse =>
      isRecord(d) && typeof d.num_cutoffs === "number" && Array.isArray(d.cutoffs),
  });
}
