import type { ComponentPropsWithRef } from "react";

import { ActionButton } from "./ActionButton";
import "./SidebarCreateButton.css";

/** The shared entry point for creating work from a sidebar. */
export function SidebarCreateButton({ children, className, type = "button", ...props }: ComponentPropsWithRef<"button">) {
  return <ActionButton {...props} type={type} variant="create" className={`sidebar-create-button${className ? ` ${className}` : ""}`}>
    <span>{children}</span>
  </ActionButton>;
}
