import { useCallback, useEffect, useRef, useState } from "react";
import type { NavigateWorkspace, WorkspaceRouteRequest } from "./workspaceRoutes";

type Selection = { id: string | null; cleared?: "deleted" | "unavailable" };

// Agents and Watches each fetch the entire retained owner catalog. An explicit
// history target must survive pending polls, and a missing target must never
// silently open an unrelated record under the requested URL.
export function useCatalogSelection(
  page: "agents" | "watches",
  active: boolean,
  request?: WorkspaceRouteRequest,
  onNavigate?: NavigateWorkspace,
) {
  const [selection, setSelection] = useState<Selection>({ id: null });
  const lastCleared = useRef<Selection | null>(null);
  const [serial, setSerial] = useState<number>();
  const restoring = request?.page === page && request.serial !== serial;
  if (restoring) {
    setSerial(request.serial);
    if (request.id && request.id !== "new") setSelection({ id: request.id });
    else if (selection.cleared) setSelection({ id: null });
  }

  const reconcile = useCallback((items: { id: string }[]) => {
    setSelection((current) => {
      if (current.id) {
        return items.some((item) => item.id === current.id) ? current : { id: null, cleared: "unavailable" };
      }
      if (current.cleared === "unavailable" || !items.length) return current;
      return { id: items[0].id };
    });
  }, []);
  const select = useCallback((id: string) => setSelection({ id }), []);
  const invalidate = useCallback(() => setSelection({ id: null, cleared: "unavailable" }), []);
  const remove = useCallback((id: string) => {
    setSelection((current) => current.id === id ? { id: null, cleared: "deleted" } : current);
  }, []);

  useEffect(() => {
    if (!active) return;
    if (selection.cleared && lastCleared.current !== selection) {
      // Do this once. Reopening via a Project link can make a hidden section
      // visible before its new, already validated request has applied.
      lastCleared.current = selection;
      onNavigate?.({ page }, "replace");
    } else if (selection.id) onNavigate?.({ page, id: selection.id }, "default");
  }, [page, active, selection, serial, onNavigate]);

  return { selectedId: selection.id, unavailable: selection.cleared === "unavailable", restoring, serial, reconcile, select, remove, invalidate };
}
