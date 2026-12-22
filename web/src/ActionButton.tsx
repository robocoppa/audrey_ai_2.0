import type { ComponentPropsWithRef } from "react";

import "./ActionButton.css";

type ActionButtonProps = ComponentPropsWithRef<"button"> & {
  variant?: "create" | "primary" | "secondary" | "danger" | "confirm";
  size?: "sm" | "md";
  plus?: boolean;
};

export function PlusIcon() {
  return (
    <svg className="action-plus" viewBox="0 0 24 24" width="17" height="17" fill="none"
      stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden="true">
      <path d="M12 5v14M5 12h14" />
    </svg>
  );
}

/** Only submit when requested, including inside nested project and agent forms. */
export function ActionButton({
  children, className = "", type = "button", variant = "secondary", size = "sm",
  plus = variant === "create", ...props
}: ActionButtonProps) {
  return (
    <button {...props} type={type} className={`action-button action-${variant} action-${size} ${className}`.trim()}>
      {plus && <PlusIcon />}
      {children}
    </button>
  );
}
