import { isTauri } from "@tauri-apps/api/core";

export function hasTauriRuntime() {
  try {
    return (
      isTauri() ||
      (typeof window !== "undefined" && "__TAURI_INTERNALS__" in window)
    );
  } catch {
    return false;
  }
}
