"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { Bell, Eye, Moon, SlidersHorizontal, Sun } from "lucide-react";

const NAV_ITEMS = [
  { href: "/", label: "Giám sát", icon: Eye },
  { href: "/events/", label: "Sự kiện", icon: Bell },
  { href: "/training/", label: "Huấn luyện", icon: SlidersHorizontal },
] as const;

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname() || "/";
  const [dark, setDark] = useState(false);

  useEffect(() => {
    const saved = window.localStorage.getItem("childwatch_theme");
    const prefersDark = saved === "dark";
    setDark(prefersDark);
    document.documentElement.classList.toggle("dark", prefersDark);
  }, []);

  const toggleTheme = () => {
    const next = !dark;
    setDark(next);
    document.documentElement.classList.toggle("dark", next);
    window.localStorage.setItem("childwatch_theme", next ? "dark" : "light");
  };

  const isActive = (href: string) => {
    if (href === "/") return pathname === "/";
    return pathname.startsWith(href.replace(/\/$/, ""));
  };

  return (
    <div className="min-h-screen flex flex-col md:flex-row bg-cream-canvas text-cream-ink dark:bg-graphite-canvas dark:text-graphite-ink">
      {/* Desktop & Tablet Navigation Rail (78px) */}
      <aside className="hidden md:flex w-[78px] shrink-0 border-r border-cream-border dark:border-graphite-border bg-cream-surface dark:bg-graphite-surface flex-col items-center py-5 justify-between">
        <div className="flex flex-col items-center gap-6 w-full">
          <Link
            href="/"
            className="w-10 h-10 rounded-lg border border-cream-border dark:border-graphite-border flex items-center justify-center font-semibold text-sm tracking-tight"
            title="ChildWatch"
          >
            CW
          </Link>

          <nav className="flex flex-col items-center gap-2 w-full px-2" aria-label="Điều hướng chính">
            {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
              const active = isActive(href);
              return (
                <Link
                  key={href}
                  href={href}
                  className={`w-full py-2.5 px-1 rounded-lg flex flex-col items-center gap-1 text-[11px] font-medium transition-colors ${
                    active
                      ? "bg-cream-ink text-cream-surface dark:bg-graphite-ink dark:text-graphite-canvas"
                      : "text-cream-muted hover:text-cream-ink hover:bg-cream-canvas dark:text-graphite-muted dark:hover:text-graphite-ink dark:hover:bg-graphite-canvas"
                  }`}
                >
                  <Icon className="w-4 h-4" strokeWidth={1.75} />
                  <span>{label}</span>
                </Link>
              );
            })}
          </nav>
        </div>

        <button
          type="button"
          onClick={toggleTheme}
          className="w-10 h-10 rounded-lg border border-cream-border dark:border-graphite-border flex items-center justify-center text-cream-muted hover:text-cream-ink dark:text-graphite-muted dark:hover:text-graphite-ink transition-colors"
          aria-label="Đổi chế độ sáng tối"
          title={dark ? "Chuyển nền sáng" : "Chuyển nền tối"}
        >
          {dark ? <Sun className="w-4 h-4" strokeWidth={1.75} /> : <Moon className="w-4 h-4" strokeWidth={1.75} />}
        </button>
      </aside>

      <main className="flex-1 min-w-0 overflow-x-hidden pb-20 md:pb-0">{children}</main>

      {/* Mobile Bottom Bar (Phone / Narrow Screens) */}
      <nav
        className="md:hidden fixed bottom-0 inset-x-0 z-40 border-t border-cream-border dark:border-graphite-border bg-cream-surface/95 dark:bg-graphite-surface/95 backdrop-blur-sm px-2 py-1.5 flex items-center justify-around"
        aria-label="Điều hướng di động"
      >
        {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
          const active = isActive(href);
          return (
            <Link
              key={href}
              href={href}
              className={`flex flex-col items-center gap-0.5 px-3 py-1.5 rounded-lg text-[11px] font-medium transition-colors ${
                active
                  ? "bg-cream-ink text-cream-surface dark:bg-graphite-ink dark:text-graphite-canvas"
                  : "text-cream-muted dark:text-graphite-muted"
              }`}
            >
              <Icon className="w-4 h-4" strokeWidth={1.75} />
              <span>{label}</span>
            </Link>
          );
        })}

        <button
          type="button"
          onClick={toggleTheme}
          className="flex flex-col items-center gap-0.5 px-3 py-1.5 rounded-lg text-[11px] font-medium text-cream-muted dark:text-graphite-muted"
          aria-label="Đổi chế độ sáng tối"
        >
          {dark ? <Sun className="w-4 h-4" strokeWidth={1.75} /> : <Moon className="w-4 h-4" strokeWidth={1.75} />}
          <span>{dark ? "Sáng" : "Tối"}</span>
        </button>
      </nav>
    </div>
  );
}
