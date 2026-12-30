"use client";

import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { Bell, ChartColumn, Eye, Moon, SlidersHorizontal, Sun, Users } from "lucide-react";
import { LiveProvider } from "./LiveProvider";
import { Session, useUser } from "@/components/Session";

function Workspace({ children }: { children: React.ReactNode }) {
  const pathname = usePathname() || "/";
  const user = useUser();
  const router = useRouter();
  const landing = pathname === "/" && !user.camera_access && user.role !== "operator";
  useEffect(() => { if (landing) router.replace("/reports/"); }, [landing, router]);
  const [dark, setDark] = useState(false);
  const admin = user.role === "admin";
  const nav = [
    { href: "/", label: "Giám sát", icon: Eye, allowed: user.camera_access },
    { href: "/events/", label: "Sự kiện", icon: Bell, allowed: user.camera_access },
    { href: "/reports/", label: "Báo cáo", icon: ChartColumn, allowed: admin || user.role === "board" },
    { href: "/accounts/", label: "Tài khoản", icon: Users, allowed: admin },
    { href: "/training/", label: "Huấn luyện", icon: SlidersHorizontal, allowed: admin && user.camera_access },
  ].filter(item => item.allowed);
  const current = nav.find(item => pathname.replace(/\/$/, "") === item.href.replace(/\/$/, ""));

  useEffect(() => {
    const prefersDark = window.localStorage.getItem("childwatch_theme") === "dark";
    setDark(prefersDark);
    document.documentElement.classList.toggle("dark", prefersDark);
  }, []);

  const toggleTheme = () => {
    const next = !dark;
    setDark(next);
    document.documentElement.classList.toggle("dark", next);
    window.localStorage.setItem("childwatch_theme", next ? "dark" : "light");
  };

  return (
    <div className="flex min-h-screen bg-cream-canvas text-cream-ink dark:bg-graphite-canvas dark:text-graphite-ink">
      <nav aria-label="Điều hướng chính"
        className="fixed inset-x-0 bottom-0 z-40 flex items-center justify-around gap-1 border-t border-cream-border bg-cream-surface px-1 py-1.5 dark:border-graphite-border dark:bg-graphite-surface md:sticky md:top-0 md:h-screen md:w-[78px] md:shrink-0 md:flex-col md:justify-start md:gap-2 md:overflow-y-auto md:border-r md:border-t-0 md:p-2 md:py-5 print:hidden">
        <span className="mb-4 hidden h-10 w-10 shrink-0 items-center justify-center rounded-lg border border-cream-border text-sm font-semibold tracking-tight dark:border-graphite-border md:flex" title="ChildWatch">CW</span>
        {nav.map(({ href, label, icon: Icon }) =>
          <Link key={href} href={href} aria-current={current?.href === href ? "page" : undefined}
            className={`flex min-w-0 flex-1 flex-col items-center gap-1 rounded-lg px-0.5 py-2 text-center text-[11px] font-medium transition-colors md:w-full md:flex-none ${current?.href === href ?
              "bg-cream-ink text-cream-surface dark:bg-graphite-ink dark:text-graphite-canvas" :
              "text-cream-muted hover:bg-cream-canvas hover:text-cream-ink dark:text-graphite-muted dark:hover:bg-graphite-canvas dark:hover:text-graphite-ink"}`}>
            <Icon size={17} strokeWidth={1.75} />
            <span>{label}</span>
          </Link>
        )}
        <button onClick={toggleTheme} aria-label="Đổi chế độ sáng tối" title={dark ? "Chuyển nền sáng" : "Chuyển nền tối"}
          className="flex h-10 w-9 shrink-0 items-center justify-center rounded-lg text-cream-muted dark:text-graphite-muted md:mt-auto md:border md:border-cream-border md:dark:border-graphite-border">
          {dark ? <Sun size={17} /> : <Moon size={17} />}
        </button>
      </nav>
      <main className="min-w-0 flex-1 overflow-x-hidden pb-24 md:pb-0">
        <LiveProvider>{current ? children : landing ? <p className="p-4">Đang mở báo cáo…</p> : <div className="cw-card mx-auto mt-10 max-w-sm space-y-4 p-6">
          <h1 className="cw-title">Chưa được cấp quyền</h1>
          <p className="text-sm">{nav.length ? "Liên hệ quản trị viên nếu cần truy cập khu vực này." : "Tài khoản chưa có khu vực được phép xem. Liên hệ quản trị viên để được cấp quyền camera."}</p>
          {nav[0] && <Link className="cw-primary" href={nav[0].href}>Mở {nav[0].label.toLowerCase()}</Link>}
        </div>}</LiveProvider>
      </main>
    </div>
  );
}

export function AppShell({ children }: { children: React.ReactNode }) {
  return <Session><Workspace>{children}</Workspace></Session>;
}
