"use client";

import { LazyMotion, Reorder, m as motion } from "framer-motion";
import type { DashboardSectionKey } from "./Sidebar";

type SidebarItem = {
  key: DashboardSectionKey;
  label: string;
  icon: React.ReactNode;
  badge?: string;
};

type SidebarCustomOrderProps = {
  items: SidebarItem[];
  activeSection: DashboardSectionKey;
  collapsed: boolean;
  onSectionChange: (key: DashboardSectionKey) => void;
  onReorder: (keys: DashboardSectionKey[]) => void;
};

const loadDragFeatures = () =>
  import("@/lib/motion-drag-features").then((module) => module.default);

export function SidebarCustomOrder({
  items,
  activeSection,
  collapsed,
  onSectionChange,
  onReorder,
}: SidebarCustomOrderProps) {
  return (
    <LazyMotion features={loadDragFeatures}>
      <div className="mt-2">
        {!collapsed && (
          <div className="mb-2 flex items-center justify-between px-2">
            <p className="text-[10px] font-semibold uppercase tracking-widest text-slate-300">
              Your Top Views
            </p>
          </div>
        )}
        <Reorder.Group
          axis="y"
          values={items.map((item) => item.key)}
          onReorder={onReorder}
          className="space-y-0.5"
        >
          {items.map((item) => {
            const active = activeSection === item.key;
            return (
              <Reorder.Item
                key={item.key}
                value={item.key}
                className="relative"
              >
                <button
                  type="button"
                  onClick={() => onSectionChange(item.key)}
                  className={[
                    "group relative flex min-h-[44px] w-full items-center gap-2.5 rounded-md px-2 text-left text-[13px] cursor-pointer md:min-h-0 md:py-1.5",
                    "transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-neural/50",
                    active
                      ? "bg-neural/[0.08] text-neural"
                      : "text-slate-400 hover:bg-white/[0.04] hover:text-slate-200",
                  ].join(" ")}
                  aria-label={collapsed ? item.label : undefined}
                  aria-current={active ? "page" : undefined}
                  title={collapsed ? item.label : undefined}
                >
                  {active && (
                    <motion.span
                      layoutId="sidebar-active"
                      className="absolute left-0 top-1.5 h-5 w-0.5 rounded-r bg-neural shadow-glow-sm-neural"
                    />
                  )}
                  <span className="flex h-5 w-5 items-center justify-center">
                    {item.icon}
                  </span>
                  {!collapsed && (
                    <>
                      <span className="flex-1 truncate">{item.label}</span>
                      {item.badge && (
                        <span className="rounded-full bg-white/[0.06] px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                          {item.badge}
                        </span>
                      )}
                    </>
                  )}
                </button>
              </Reorder.Item>
            );
          })}
        </Reorder.Group>
      </div>
    </LazyMotion>
  );
}
