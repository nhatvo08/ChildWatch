"use client";

/**
 * Client-side browser notification & gentle chime helper for desktop PC & mobile browsers.
 * Requires explicit user click to enable (respects browser autoplay & permission rules).
 */

function storageKey(user: string) { return "childwatch_alerts_enabled:" + user; }

export function isAlertsEnabledSaved(user: string) {
  try { return localStorage.getItem(storageKey(user)) === "1"; } catch { return false; }
}

export function setAlertsEnabledSaved(user: string, enabled: boolean) {
  try { localStorage.setItem(storageKey(user), enabled ? "1" : "0"); } catch { /* Session only */ }
}

export type DesktopState = "unsupported" | "default" | "denied" | "granted" | "failed";

export function desktopState(): DesktopState {
  return window.isSecureContext && "Notification" in window ? Notification.permission : "unsupported";
}

export async function requestAlertPermission(): Promise<DesktopState> {
  const status = desktopState();
  if (status !== "default") return status;
  try { return await Notification.requestPermission(); } catch { return "failed"; }
}

// Serialize tabs of the same origin. Only event identifiers are retained for deduplication.
export async function claimAlert(user: string, id: string, valid: () => boolean, show: () => void) {
  const key = "cw_seen:" + user;
  function claim() {
    if (!valid()) return;
    try {
      const seen: string[] = JSON.parse(localStorage.getItem(key) || "[]");
      if (seen.includes(id)) return;
      localStorage.setItem(key, JSON.stringify([...seen.slice(-511), id]));
    } catch { /* The provider still deduplicates within this tab. */ }
    show();
  }
  if (navigator.locks) await navigator.locks.request(key, claim);
  else claim();
}

export function playGentleAlertChime(urgent: boolean): boolean {
  if (typeof window === "undefined") return false;
  try {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return false;
    const ctx = new AudioCtx();
    const notes = urgent ? [880, 660, 880] : [660, 784];
    notes.forEach((freq, idx) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.value = freq;
      const start = ctx.currentTime + idx * 0.16;
      gain.gain.setValueAtTime(0.001, start);
      gain.gain.exponentialRampToValueAtTime(0.12, start + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, start + 0.14);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(start);
      osc.stop(start + 0.15);
    });
    setTimeout(() => {
      void ctx.close().catch(() => {});
    }, 800);
    return ctx.state === "running";
  } catch {
    return false;
  }
}

export function notifyDesktop(title: string, body: string, eventId: string): DesktopState {
  const state = desktopState();
  if (state === "granted") {
    try {
      const n = new Notification(title, {
        body,
        icon: "/icon.svg",
        tag: "childwatch-" + eventId,
      });
      n.onclick = () => {
        window.focus();
        window.location.assign("/events/?id=" + encodeURIComponent(eventId));
        n.close();
      };
    } catch {
      return "failed";
    }
  }
  return state;
}
