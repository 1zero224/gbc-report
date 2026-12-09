import { getCurrentWebviewWindow } from "@tauri-apps/api/webviewWindow";
import { useEffect, useState, type ReactNode } from "react";

import { hasTauriRuntime } from "@/lib/tauri";
import { cn } from "@/lib/utils";

type WindowFrameProps = {
  titleBar: ReactNode;
  children: ReactNode;
  className?: string;
};

export function WindowFrame({ titleBar, children, className }: WindowFrameProps) {
  const [isMaximized, setIsMaximized] = useState(false);

  useEffect(() => {
    if (!hasTauriRuntime()) return;

    const appWindow = getCurrentWebviewWindow();
    void appWindow.isMaximized().then(setIsMaximized);

    const unlisten = appWindow.onResized(async () => {
      setIsMaximized(await appWindow.isMaximized());
    });

    return () => {
      void unlisten.then((fn) => fn());
    };
  }, []);

  return (
    <div
      className={cn(
        "h-screen w-screen overflow-hidden bg-transparent",
        isMaximized ? "p-0" : "p-3",
      )}
    >
      <div
        className={cn(
          "flex h-full w-full flex-col overflow-hidden bg-background text-foreground",
          isMaximized
            ? "rounded-none border-0 shadow-none"
            : "rounded-xl border border-border shadow-xl shadow-slate-900/12",
          className,
        )}
      >
        {titleBar}
        {children}
      </div>
    </div>
  );
}
