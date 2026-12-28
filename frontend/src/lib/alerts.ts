"use client";

/**
 * Client-side browser notification & gentle chime helper for desktop PC & mobile browsers.
 * Requires explicit user click to enable (respects browser autoplay & permission rules).
 */

const STORAGE_KEY = "childwatch_alerts_enabled";

export function isAlertsEnabledSaved(): boolean {
  if (typeof window === "undefined") return false;
  return window.localStorage.getItem(STORAGE_KEY) === "1";
}

export function setAlertsEnabledSaved(enabled: boolean): void {
  if (typeof window === "undefined") return;
  window.localStorage.setItem(STORAGE_KEY, enabled ? "1" : "0");
}

export async function requestAlertPermission(): Promise<boolean> {
  if (typeof window === "undefined") return false;
  if ("Notification" in window) {
    if (Notification.permission === "granted") {
      return true;
    }
    if (Notification.permission !== "denied") {
      try {
        const res = await Notification.requestPermission();
        return res === "granted";
      } catch {
        return false;
      }
    }
  }
  return false;
}

export function playGentleAlertChime(urgent: boolean): void {
  if (typeof window === "undefined") return;
  try {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;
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
  } catch {
    // ignore audio restrictions
  }
}

export function triggerDesktopOrMobileAlert(title: string, body: string, urgent: boolean, eventId: string): void {
  if (typeof window === "undefined") return;
  playGentleAlertChime(urgent);
  if ("Notification" in window && Notification.permission === "granted") {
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
      // ignore if browser blocks Notification constructor on non-HTTPS LAN
    }
  }
}
