import type {
  AlertLevel,
  ComputeDevice,
  DatasetsListResponse,
  EventRecord,
  EventReviewRequest,
  EventReviewSummary,
  ModelActivateResponse,
  ModelsListResponse,
  NotificationStatusResponse,
  NotificationTestResponse,
  SampleClipInfo,
  SampleListResponse,
  StreamPrivacyResponse,
  StreamStartRequest,
  StreamStartResponse,
  StreamStopResponse,
  TrainingJobCreatedResponse,
  TrainingJobStatusResponse,
  TrainingJobType,
} from "./types";

const BASE = "";

export function isSafeMediaPath(url: string | null | undefined): url is string {
  if (!url) return false;
  return url.startsWith("/api/v1/events/") && !url.includes("..");
}

export async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  if (!path.startsWith("/api/v1/")) throw new Error("Địa chỉ không hợp lệ.");
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    credentials: "same-origin",
    mode: "same-origin",
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    cache: "no-store",
  });
  if (!res.ok) {
    if (res.status === 401 && !path.startsWith("/api/v1/auth/")) {
      window.dispatchEvent(new Event("childwatch-expired"));
    }
    let msg = `Yêu cầu thất bại (${res.status})`;
    try {
      const errBody = (await res.json()) as { detail?: string };
      if (typeof errBody.detail === "string" && errBody.detail.length > 0) {
        msg = errBody.detail;
      }
    } catch {
      // keep fallback message
    }
    throw new Error(msg);
  }
  return res.status === 204 ? undefined as T : (await res.json()) as T;
}

export function getLiveMjpegUrl(nonce: number): string {
  return `/api/v1/stream/mjpeg?t=${nonce}`;
}

export function getLiveWsUrl(): string {
  if (typeof window === "undefined") return "ws://127.0.0.1:8000/ws/live";
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws/live`;
}

export function startStream(payload: StreamStartRequest): Promise<StreamStartResponse> {
  return requestJson<StreamStartResponse>("/api/v1/stream/start", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function stopStream(): Promise<StreamStopResponse> {
  return requestJson<StreamStopResponse>("/api/v1/stream/stop", {
    method: "POST",
  });
}

export function setStreamDisplay(payload: {
  anonymize_faces?: boolean;
  show_overlay?: boolean;
}): Promise<StreamPrivacyResponse> {
  return requestJson<StreamPrivacyResponse>("/api/v1/stream/privacy", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function setStreamPrivacy(anonymizeFaces: boolean): Promise<StreamPrivacyResponse> {
  return setStreamDisplay({ anonymize_faces: anonymizeFaces });
}

export function fetchSamples(): Promise<SampleListResponse> {
  return requestJson<SampleListResponse>("/api/v1/stream/samples");
}

export async function uploadSampleVideo(file: File): Promise<SampleClipInfo> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${BASE}/api/v1/stream/upload`, {
    method: "POST",
    credentials: "same-origin",
    mode: "same-origin",
    body: form,
    cache: "no-store",
  });
  if (!res.ok) {
    let msg = `Không thể tải video lên (${res.status})`;
    try {
      const errBody = (await res.json()) as { detail?: string };
      if (typeof errBody.detail === "string" && errBody.detail.length > 0) {
        msg = errBody.detail;
      }
    } catch {
      // keep fallback message
    }
    throw new Error(msg);
  }
  return (await res.json()) as SampleClipInfo;
}

export function fetchEvents(level?: AlertLevel | "", limit = 50): Promise<EventRecord[]> {
  const params = new URLSearchParams();
  if (level) params.set("level", level);
  params.set("limit", String(limit));
  return requestJson<EventRecord[]>(`/api/v1/events?${params.toString()}`);
}

export function fetchEventsSummary(): Promise<EventReviewSummary> {
  return requestJson<EventReviewSummary>("/api/v1/events/summary");
}

export function submitEventReview(
  eventId: string,
  payload: EventReviewRequest
): Promise<EventRecord> {
  return requestJson<EventRecord>(`/api/v1/events/${encodeURIComponent(eventId)}/review`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchTrainingDatasets(): Promise<DatasetsListResponse> {
  return requestJson<DatasetsListResponse>("/api/v1/training/datasets");
}

export function pullTrainingDatasets(
  datasetIds: string[],
  limitPerClass: number | null = null
): Promise<TrainingJobCreatedResponse> {
  return requestJson<TrainingJobCreatedResponse>("/api/v1/training/datasets/pull", {
    method: "POST",
    body: JSON.stringify({
      dataset_ids: datasetIds,
      limit_per_class: limitPerClass,
    }),
  });
}

export function startTrainingJob(params: {
  job_type: TrainingJobType;
  epochs: number;
  batch_size: number;
  lr: number;
  device: ComputeDevice;
}): Promise<TrainingJobCreatedResponse> {
  return requestJson<TrainingJobCreatedResponse>("/api/v1/training/jobs", {
    method: "POST",
    body: JSON.stringify(params),
  });
}

export function fetchTrainingJob(jobId: string): Promise<TrainingJobStatusResponse> {
  return requestJson<TrainingJobStatusResponse>(
    `/api/v1/training/jobs/${encodeURIComponent(jobId)}`
  );
}

export function fetchTrainingJobs(): Promise<TrainingJobStatusResponse[]> {
  return requestJson<TrainingJobStatusResponse[]>("/api/v1/training/jobs");
}

export function stopTrainingJob(jobId: string): Promise<TrainingJobStatusResponse> {
  return requestJson<TrainingJobStatusResponse>(
    `/api/v1/training/jobs/${encodeURIComponent(jobId)}/stop`,
    { method: "POST" }
  );
}

export function fetchTrainingModels(): Promise<ModelsListResponse> {
  return requestJson<ModelsListResponse>("/api/v1/training/models");
}

export function activateTrainingModel(modelId: string): Promise<ModelActivateResponse> {
  return requestJson<ModelActivateResponse>("/api/v1/training/models/activate", {
    method: "POST",
    body: JSON.stringify({ model_id: modelId }),
  });
}

export function fetchNotificationStatus(): Promise<NotificationStatusResponse> {
  return requestJson<NotificationStatusResponse>("/api/v1/notifications/status");
}

export function sendTestNotification(): Promise<NotificationTestResponse> {
  return requestJson<NotificationTestResponse>("/api/v1/notifications/test", {
    method: "POST",
  });
}
