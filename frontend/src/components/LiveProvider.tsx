"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
  type ReactNode,
} from "react";
import { usePathname } from "next/navigation";
import { useUser } from "./Session";
import { getLiveWsUrl } from "@/lib/api";
import { getPendingAlerts } from "@/lib/operations";
import { formatVietnamTime, isAlertNotifiable } from "@/lib/labels";
import {
  claimAlert,
  desktopState,
  isAlertsEnabledSaved,
  notifyDesktop,
  playGentleAlertChime,
  requestAlertPermission,
  setAlertsEnabledSaved,
  type DesktopState,
} from "@/lib/alerts";
import type { LiveTelemetryFrame, PendingAlert, StreamSourceType } from "@/lib/types";

export type HistoryPoint = {
  people: number;
  motion: number;
  risk: number;
};

export type TelemetrySnapshot = {
  telemetry: LiveTelemetryFrame | null;
  history: HistoryPoint[];
};

export type LiveAlertsState = {
  connected: boolean;
  enabled: boolean;
  soundBlocked: boolean;
  desktop: DesktopState;
  pending: PendingAlert[];
  syncFailed: boolean;
  shadowMode: boolean;
  streamRunning: boolean;
  latestEventId: string | null;
  sourceType: StreamSourceType | null;
  anonymizeFaces: boolean | null;
  showOverlay: boolean | null;
  tamperOk: boolean | null;
  toggle: () => void;
  sourceStopped: () => void;
};

type TelemetryStore = {
  subscribe: (listener: () => void) => () => void;
  getSnapshot: () => TelemetrySnapshot;
  pushFrame: (frame: LiveTelemetryFrame) => void;
  markStopped: () => void;
  markDisconnected: () => void;
};

const EMPTY_HISTORY: HistoryPoint[] = [];
const INITIAL_SNAPSHOT: TelemetrySnapshot = { telemetry: null, history: EMPTY_HISTORY };
const MAX_HISTORY_POINTS = 96;

function createTelemetryStore(): TelemetryStore {
  let snapshot: TelemetrySnapshot = INITIAL_SNAPSHOT;
  const listeners = new Set<() => void>();

  const emit = () => {
    if (listeners.size === 0) return;
    for (const listener of listeners) listener();
  };

  return {
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    getSnapshot() {
      return snapshot;
    },
    pushFrame(frame: LiveTelemetryFrame) {
      let nextHistory: HistoryPoint[];
      if (!frame.stream_running) {
        nextHistory = EMPTY_HISTORY;
      } else {
        const point: HistoryPoint = {
          people: frame.people_count ?? 0,
          motion: frame.motion_level ?? 0,
          risk: frame.top_fusion_score ?? 0,
        };
        const prev = snapshot.history;
        nextHistory =
          prev.length >= MAX_HISTORY_POINTS
            ? [...prev.slice(prev.length - MAX_HISTORY_POINTS + 1), point]
            : [...prev, point];
      }
      snapshot = { telemetry: frame, history: nextHistory };
      emit();
    },
    markStopped() {
      if (!snapshot.telemetry && snapshot.history.length === 0) return;
      snapshot = {
        telemetry: snapshot.telemetry ? { ...snapshot.telemetry, stream_running: false } : null,
        history: EMPTY_HISTORY,
      };
      emit();
    },
    markDisconnected() {
      if (snapshot.history.length === 0) return;
      snapshot = { telemetry: snapshot.telemetry, history: EMPTY_HISTORY };
      emit();
    },
  };
}

const LiveAlertsContext = createContext<LiveAlertsState | null>(null);
const LiveTelemetryStoreContext = createContext<TelemetryStore | null>(null);

export function useLiveAlerts(): LiveAlertsState {
  const state = useContext(LiveAlertsContext);
  if (!state) throw new Error("Thiếu phiên giám sát.");
  return state;
}

export function useLiveTelemetry(): TelemetrySnapshot {
  const store = useContext(LiveTelemetryStoreContext);
  if (!store) throw new Error("Thiếu phiên giám sát.");
  return useSyncExternalStore(store.subscribe, store.getSnapshot, () => INITIAL_SNAPSHOT);
}

/** Backward-compatible combined hook (prefer `useLiveAlerts` / `useLiveTelemetry` to isolate renders). */
export function useLive() {
  const alerts = useLiveAlerts();
  const { telemetry } = useLiveTelemetry();
  return { ...alerts, telemetry };
}

export function LiveProvider({ children }: { children: ReactNode }) {
  const { username, camera_access } = useUser();
  const path = usePathname();
  const storeRef = useRef<TelemetryStore | null>(null);
  if (!storeRef.current) {
    storeRef.current = createTelemetryStore();
  }
  const store = storeRef.current;

  const [connected, setConnected] = useState(false);
  const [enabled, setEnabled] = useState(false);
  const [desktop, setDesktop] = useState<DesktopState>("default");
  const [soundBlocked, setSoundBlocked] = useState(false);
  const [pending, setPending] = useState<PendingAlert[]>([]);
  const [syncFailed, setSyncFailed] = useState(false);
  const [shadowMode, setShadowMode] = useState(false);
  const [streamRunning, setStreamRunning] = useState(false);
  const [latestEventId, setLatestEventId] = useState<string | null>(null);
  const [sourceType, setSourceType] = useState<StreamSourceType | null>(null);
  const [anonymizeFaces, setAnonymizeFaces] = useState<boolean | null>(null);
  const [showOverlay, setShowOverlay] = useState<boolean | null>(null);
  const [tamperOk, setTamperOk] = useState<boolean | null>(null);

  const ringing = useRef(false);
  const sync = useRef(() => {});

  const toggle = useCallback(async () => {
    const next = !ringing.current;
    ringing.current = next;
    setEnabled(next);
    setAlertsEnabledSaved(username, next);
    setSoundBlocked(false);
    if (next) {
      setDesktop(await requestAlertPermission());
      sync.current();
    }
  }, [username]);

  const sourceStopped = useCallback(() => {
    setStreamRunning(false);
    store.markStopped();
  }, [store]);

  useEffect(() => {
    if (!camera_access) return;
    let active = true;
    let busy = false;
    let again = false;
    let lastId = "";
    let quiet: boolean | undefined;
    let socket: WebSocket | undefined;
    let reconnect: number | undefined;
    let watchdog: number | undefined;
    const seen = new Set<string>();
    const restore = () => {
      ringing.current = isAlertsEnabledSaved(username);
      setEnabled(ringing.current);
    };
    restore();
    setDesktop(desktopState());

    function announce(alert: PendingAlert) {
      if (!active || !ringing.current || seen.has(alert.event_id)) return;
      seen.add(alert.event_id);

      const technical = alert.event_kind === "tamper";
      void claimAlert(
        username,
        alert.event_id,
        () => active && ringing.current && (!quiet || technical),
        () => {
          setSoundBlocked(!playGentleAlertChime(!technical));
          const label = technical
            ? "Cần kiểm tra camera"
            : alert.zone_name
              ? "Có người trong vùng cấm"
              : "Cần giáo viên xác minh";
          setDesktop(
            notifyDesktop(
              "ChildWatch · " + (alert.zone_name || "Khu vực chính"),
              label + " · " + formatVietnamTime(alert.onset_utc),
              alert.event_id,
            ),
          );
        },
      );
    }

    // A snapshot also catches multiple events created between two live updates.
    async function reconcile() {
      if (!active) return;
      if (busy) {
        again = true;
        return;
      }
      busy = true;
      try {
        const records = await getPendingAlerts();
        if (!active) return;
        setPending(records);
        setSyncFailed(false);
        if (seen.size > 512) {
          const open = new Set(records.map((record) => record.event_id));
          for (const id of seen) if (!open.has(id)) seen.delete(id);
        }
        for (const alert of records) {
          if (alert.event_kind === "tamper" || !quiet) announce(alert);
        }
      } catch {
        if (active) setSyncFailed(true);
      } finally {
        busy = false;
        if (again && active) {
          again = false;
          void reconcile();
        }
      }
    }
    sync.current = () => void reconcile();

    function connect() {
      if (!active) return;
      let first = true;
      const lost = () => {
        if (!active) return;
        setConnected(false);
        store.markDisconnected();
        // /events/alerts already excludes muted alerts. Use it even when WSS is down.
        quiet = undefined;
        void reconcile();
        clearTimeout(watchdog);
        reconnect = window.setTimeout(connect, 2500);
      };
      function arm() {
        clearTimeout(watchdog);
        watchdog = window.setTimeout(() => {
          setConnected(false);
          socket?.close();
        }, 10000);
      }
      try {
        socket = new WebSocket(getLiveWsUrl());
        arm();
        socket.onmessage = (ev) => {
          if (!active) return;
          try {
            const frame = JSON.parse(ev.data) as LiveTelemetryFrame;
            const event = frame.latest_event;
            const changedMode = quiet !== frame.shadow_mode;
            quiet = frame.shadow_mode;
            arm();

            // Fast store update: notifies ONLY mounted telemetry subscribers (0 renders on secondary pages).
            store.pushFrame(frame);

            // Slow context fields: React bails out when primitives are unchanged.
            setConnected(true);
            setShadowMode(Boolean(frame.shadow_mode));
            setStreamRunning(Boolean(frame.stream_running));
            setLatestEventId(event?.event_id ?? null);
            setSourceType(frame.source_type ?? null);
            setAnonymizeFaces(typeof frame.anonymize_faces === "boolean" ? frame.anonymize_faces : null);
            setShowOverlay(typeof frame.show_overlay === "boolean" ? frame.show_overlay : null);
            setTamperOk(typeof frame.tamper_ok === "boolean" ? frame.tamper_ok : null);

            // The first frame can carry a stale pre-disconnect ticket. Verify against the queue.
            if (first || changedMode || (event && event.event_id !== lastId)) {
              if (!first && event && isAlertNotifiable(event, quiet)) {
                announce({
                  event_id: event.event_id,
                  event_kind: event.event_kind,
                  onset_utc: event.timestamps.onset_utc,
                  zone_name: event.zone?.name ?? null,
                });
              }
              lastId = event?.event_id || "";
              void reconcile();
            }
            first = false;
          } catch {
            socket?.close();
          }
        };
        socket.onclose = lost;
        socket.onerror = () => socket?.close();
      } catch {
        lost();
      }
    }
    const onStorage = (e: StorageEvent) => {
      if (e.key?.startsWith("childwatch_alerts_enabled:")) {
        restore();
        void reconcile();
      }
    };
    const refresh = () => {
      void reconcile();
    };
    connect();
    void reconcile();
    const interval = window.setInterval(refresh, 12000);
    window.addEventListener("focus", refresh);
    window.addEventListener("online", refresh);
    window.addEventListener("storage", onStorage);
    window.addEventListener("childwatch-reviewed", refresh);
    return () => {
      active = false;
      sync.current = () => {};
      clearTimeout(reconnect);
      clearTimeout(watchdog);
      clearInterval(interval);
      socket?.close();
      window.removeEventListener("focus", refresh);
      window.removeEventListener("online", refresh);
      window.removeEventListener("storage", onStorage);
      window.removeEventListener("childwatch-reviewed", refresh);
    };
  }, [username, camera_access, store]);

  const alertsValue = useMemo<LiveAlertsState>(
    () => ({
      connected,
      enabled,
      desktop,
      soundBlocked,
      pending,
      syncFailed,
      shadowMode,
      streamRunning,
      latestEventId,
      sourceType,
      anonymizeFaces,
      showOverlay,
      tamperOk,
      toggle,
      sourceStopped,
    }),
    [
      connected,
      enabled,
      desktop,
      soundBlocked,
      pending,
      syncFailed,
      shadowMode,
      streamRunning,
      latestEventId,
      sourceType,
      anonymizeFaces,
      showOverlay,
      tamperOk,
      toggle,
      sourceStopped,
    ],
  );

  return (
    <LiveTelemetryStoreContext.Provider value={store}>
      <LiveAlertsContext.Provider value={alertsValue}>
        {camera_access && (pending.length > 0 || (path !== "/" && (syncFailed || soundBlocked))) && (
          <div className="cw-warning m-3 flex flex-wrap items-center justify-between gap-2 print:hidden" role="status">
            {pending.length > 0 && (
              <a className="underline" href={"/events/?id=" + encodeURIComponent(pending[0].event_id)}>
                {pending.length} phiếu khẩn hoặc sự cố thiết bị chờ nhận · Mở phiếu gần nhất
              </a>
            )}
            {path !== "/" && syncFailed && <span>Chưa đối chiếu được phiếu. Đang thử lại.</span>}
            {path !== "/" && soundBlocked && <a href="/">Kiểm tra chuông trên trang Giám sát</a>}
          </div>
        )}
        {children}
      </LiveAlertsContext.Provider>
    </LiveTelemetryStoreContext.Provider>
  );
}
