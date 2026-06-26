import { getCurrentWebviewWindow } from "@tauri-apps/api/webviewWindow";
import { Maximize2, Minimize2, Minus, X } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";

import { Button } from "@/components/ui/button";
import { hasTauriRuntime } from "@/lib/tauri";
import { cn } from "@/lib/utils";

type TitleBarProps = {
  title?: string;
  subtitle?: string;
  leftSlot?: ReactNode;
  rightSlot?: ReactNode;
  className?: string;
};

export function TitleBar({ title, subtitle, leftSlot, rightSlot, className }: TitleBarProps) {
  const [isMaximized, setIsMaximized] = useState(false);
  const hasTitleContent = Boolean(leftSlot || title || subtitle);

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

  const toggleMaximize = async () => {
    if (!hasTauriRuntime()) return;

    const appWindow = getCurrentWebviewWindow();
    await appWindow.toggleMaximize();
    setIsMaximized(await appWindow.isMaximized());
  };

  return (
    <header
      className={cn(
        "flex h-11 shrink-0 items-center justify-between border-b border-border/80 bg-background/86 pl-3 pr-2 select-none backdrop-blur",
        className,
      )}
    >
      <div
        data-tauri-drag-region
        className="flex h-full min-w-0 flex-1 items-center gap-3"
        onDoubleClick={() => void toggleMaximize()}
      >
        {hasTitleContent ? (
          <>
            {leftSlot}
            <div data-tauri-drag-region className="min-w-0 leading-tight">
              {title ? (
                <div data-tauri-drag-region className="truncate text-sm font-semibold text-foreground">
                  {title}
                </div>
              ) : null}
              {subtitle ? (
                <div data-tauri-drag-region className="truncate text-[11px] text-muted-foreground">
                  {subtitle}
                </div>
              ) : null}
            </div>
          </>
        ) : null}
      </div>

      <div className="flex items-center gap-1">
        {rightSlot}
        <WindowButton
          label="最小化"
          onClick={() => {
            if (hasTauriRuntime()) return getCurrentWebviewWindow().minimize();
          }}
        >
          <Minus className="size-4" />
        </WindowButton>
        <WindowButton label={isMaximized ? "还原" : "最大化"} onClick={toggleMaximize}>
          {isMaximized ? <Minimize2 className="size-4" /> : <Maximize2 className="size-4" />}
        </WindowButton>
        <WindowButton
          label="关闭"
          className="hover:bg-destructive hover:text-destructive-foreground"
          onClick={() => {
            if (hasTauriRuntime()) return getCurrentWebviewWindow().close();
          }}
        >
          <X className="size-4" />
        </WindowButton>
      </div>
    </header>
  );
}

function WindowButton({
  label,
  className,
  onClick,
  children,
}: {
  label: string;
  className?: string;
  onClick: () => void | Promise<void>;
  children: ReactNode;
}) {
  return (
    <Button
      aria-label={label}
      title={label}
      className={cn("size-8 rounded-md text-muted-foreground", className)}
      size="icon-sm"
      variant="ghost"
      type="button"
      tabIndex={-1}
      onClick={() => void onClick()}
    >
      {children}
    </Button>
  );
}
