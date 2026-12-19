import { useCallback, useRef, useState } from "react";

export type WorkspaceRoute = { page: "chat" | "agents" | "watches" | "projects"; id?: string };
export type WorkspaceRouteRequest = WorkspaceRoute & { serial: number };
export type NavigateWorkspace = (route: WorkspaceRoute, mode?: "push" | "replace" | "default") => void;
type Workspace = Exclude<WorkspaceRoute["page"], "watches">;
type Panel = "files" | "settings" | "admin";

function workspaceOf({ page }: WorkspaceRoute): Workspace {
  return page === "watches" ? "agents" : page;
}

// Only opaque resource IDs belong in a path. Drafts, search terms and file
// upload requests stay in the mounted UI, including across history traversal.
function parseWorkspace(path: string): WorkspaceRoute | null {
  const match = /^\/(chat|agents|watches|projects)(?:\/([a-zA-Z0-9_-]{1,200}))?\/?$/u.exec(path);
  if (!match) return null;
  const page = match[1] as WorkspaceRoute["page"];
  const id = match[2];
  if (id === "new" && (page === "chat" || page === "projects")) return null;
  return id ? { page, id } : { page };
}

function pathOf({ page, id }: WorkspaceRoute) {
  return id ? `/${page}/${encodeURIComponent(id)}` : `/${page}`;
}

function panelParent() {
  const path = window.history.state?.audreyReturnTo;
  return typeof path === "string" ? parseWorkspace(path) : null;
}

function initialRoutes(): Record<Workspace, WorkspaceRoute> {
  return { chat: { page: "chat" }, agents: { page: "agents" }, projects: { page: "projects" } };
}

export function useWorkspaceNavigation() {
  const [activeWorkspace, setActiveWorkspace] = useState<Workspace>("chat");
  const [panel, setPanel] = useState<Panel | null>(null);
  const [routeRequest, setRouteRequest] = useState<WorkspaceRouteRequest>();
  const serial = useRef(0);
  const [routes, setRoutes] = useState(initialRoutes);

  // Read browser paths only after the authenticated user's role is known.
  const restoreLocation = useCallback((isAdmin: boolean) => {
    const path = window.location.pathname;
    const name = path.replace(/\/$/u, "");
    const dialog = name === "/files" ? "files" : name === "/settings" ? "settings"
      : name === "/admin" && isAdmin ? "admin" : null;
    const route = (dialog ? panelParent() : parseWorkspace(path)) ?? { page: "chat" };
    const canonical = dialog ? `/${dialog}` : pathOf(route);
    if (path !== canonical) {
      window.history.replaceState(window.history.state, "", canonical + window.location.search + window.location.hash);
    }
    const workspace = workspaceOf(route);
    setRoutes((previous) => ({ ...previous, [workspace]: route }));
    setActiveWorkspace(workspace);
    setPanel(dialog);
    setRouteRequest({ ...route, serial: ++serial.current });
  }, []);

  function openWorkspace(target: Workspace | WorkspaceRoute) {
    const route = typeof target === "string" ? routes[target] : target;
    const workspace = workspaceOf(route);
    const path = pathOf(route);
    if (window.location.pathname !== path) window.history.pushState(null, "", path);
    setActiveWorkspace(workspace);
    setPanel(null);
    if (typeof target !== "string") {
      // A validated Project or Search link carries its own fresh open request.
      setRoutes((previous) => ({ ...previous, [workspace]: route }));
      setRouteRequest(undefined);
    } else if (workspace !== activeWorkspace && route.id) {
      // Re-entering a workspace can resume an interrupted deep link.
      setRouteRequest({ ...route, serial: ++serial.current });
    }
  }

  const onNavigate = useCallback<NavigateWorkspace>((route, mode = "push") => {
    const current = parseWorkspace(window.location.pathname);
    if (!current || workspaceOf(current) !== workspaceOf(route)) return;
    if (mode !== "push" && current.page !== route.page) return;
    if (mode === "default" && current.id) return;
    const path = pathOf(route);
    if (path === window.location.pathname) return;
    setRoutes((previous) => ({ ...previous, [workspaceOf(route)]: route }));
    if (mode === "push") window.history.pushState(null, "", path);
    else window.history.replaceState(null, "", path + window.location.search + window.location.hash);
  }, []);

  const openPanel = useCallback((next: Panel) => {
    const path = `/${next}`;
    if (window.location.pathname !== path) {
      window.history.pushState({ audreyReturnTo: pathOf(routes[activeWorkspace]) }, "", path);
    }
    setPanel(next);
  }, [activeWorkspace, routes]);

  function closePanel() {
    if (panelParent()) {
      window.history.back();
    } else {
      // A bookmark has no in-app entry to return to.
      window.history.replaceState(null, "", pathOf(routes[activeWorkspace]));
      setPanel(null);
    }
  }

  function resetWorkspaces() {
    setRoutes(initialRoutes());
    setActiveWorkspace("chat");
    setRouteRequest(undefined);
    window.history.replaceState(null, "", panel ? `/${panel}` : "/chat");
  }

  const href = { chat: pathOf(routes.chat), agents: pathOf(routes.agents), projects: pathOf(routes.projects) };
  return { activeWorkspace, href, panel, routeRequest, restoreLocation, openWorkspace, onNavigate, openPanel, closePanel, resetWorkspaces };
}
