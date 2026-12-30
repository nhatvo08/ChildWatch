import { requestJson } from "./api";
import type {
  AuditLog, Duty, DutyChannels, PendingAlert, EventFilters, EventHistoryEntry, EventRecord, EventsPage, IncidentKind,
  Report, SessionInfo, User, UserChange,
} from "./types";

const base = "/api/v1";
function post<T>(path: string, payload: unknown): Promise<T> {
  return requestJson<T>(base + path, { method: "POST", body: JSON.stringify(payload) });
}

export const getSession = () => requestJson<SessionInfo>(base + "/auth/me", { signal: AbortSignal.timeout(8000) });
export const login = (username: string, password: string, otp?: string) =>
  post<SessionInfo>("/auth/login", { username, password, otp });
export const logout = () => post<unknown>("/auth/logout", {});
export const getUsers = () => requestJson<User[]>(base + "/auth/users");
export const saveUser = (user: UserChange) => post<User>("/auth/users", user);
export const getAudit = () => requestJson<AuditLog>(base + "/audit?limit=50");
export const getOperators = () => requestJson<string[]>(base + "/auth/operators");
export const getDutyChannels = () => requestJson<DutyChannels>(base + "/duty/channels");
export const getPendingAlerts = () => requestJson<PendingAlert[]>(base + "/events/alerts", { signal: AbortSignal.timeout(8000) });
export const getDuty = () => requestJson<Duty[]>(base + "/duty");
export const saveDuty = (item: Omit<Duty, "id">) => post<Duty>("/duty", item);
export const removeDuty = (id: number) => requestJson<unknown>(base + "/duty/" + id, { method: "DELETE" });
export const getReport = (days: number) => requestJson<Report>(base + "/reports?days=" + days);
export const reportMissed = (onset_utc: string, event_kind: IncidentKind, note: string) =>
  post<EventRecord>("/events/missed", { onset_utc, event_kind, note });
export const getEvent = (id: string) =>
  requestJson<EventRecord>(base + "/events/" + encodeURIComponent(id));
export const getHistory = (id: string) =>
  requestJson<EventHistoryEntry[]>(base + "/events/" + encodeURIComponent(id) + "/history");

export const PAGE_SIZE = 30;
export function eventQuery(filters: EventFilters) {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(filters)) {
    if (value) params.set(key, String(value));
  }
  return params;
}
export function getEventsPage(filters: EventFilters, offset = 0, limit = PAGE_SIZE) {
  const params = eventQuery(filters);
  params.set("offset", String(offset));
  params.set("limit", String(limit));
  return requestJson<EventsPage>(base + "/events/page?" + params);
}
