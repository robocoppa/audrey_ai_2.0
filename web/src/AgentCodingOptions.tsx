import type { CodingPermission } from "./api";

const modes: { label: string; permissions: CodingPermission[]; help: string }[] = [
  { label: "Edit and test", permissions: ["edit", "test", "export"], help: "The agent can change the Project’s code and run Python unit tests in isolation." },
  { label: "Edit only", permissions: ["edit", "export"], help: "The agent can edit the Project’s code. Test execution is disabled." },
  { label: "Test only", permissions: ["test"], help: "Audrey runs the saved Python tests when Work begins. The source stays unchanged." },
  { label: "Inspect only", permissions: [], help: "The agent can read the Project’s code. Edits and test execution are disabled." },
];

function modeFor(permissions: CodingPermission[]) {
  return modes.find((mode) => mode.permissions.includes("edit") === permissions.includes("edit")
    && mode.permissions.includes("test") === permissions.includes("test"))!;
}

export function AgentCodingBadge({ permissions }: { permissions?: CodingPermission[] }) {
  const restricted = permissions && permissions.length < 3;
  return <span className="agents-status agents-coding-badge">
    Coding workspace{restricted ? ` · ${modeFor(permissions).label} · Exports ${permissions.includes("export") ? "on" : "off"}` : ""}
  </span>;
}

export function AgentCodingOptions({ permissions, disabled, onChange }: {
  permissions: CodingPermission[] | null;
  disabled: boolean;
  onChange: (permissions: CodingPermission[] | null) => void;
}) {
  const mode = permissions && modeFor(permissions);
  return <div className="agents-coding-workspace">
    <label>
      <input type="checkbox" checked={permissions !== null} disabled={disabled} aria-describedby="agent-coding-workspace-help"
        onChange={(event) => onChange(event.target.checked ? modes[0].permissions : null)} />
      Coding workspace
    </label>
    {permissions && mode ? <div className="agents-coding-options">
      <label>Workspace mode
        <select value={mode.label} disabled={disabled} aria-describedby="agent-coding-workspace-help"
          onChange={(event) => onChange(modes[event.target.selectedIndex].permissions)}>
          {modes.map(({ label }) => <option key={label}>{label}</option>)}
        </select>
      </label>
      <label title="Allow the agent to save output files in My Files">
        <input type="checkbox" checked={permissions.includes("export")} disabled={disabled}
          onChange={(event) => onChange(event.target.checked ? [...permissions, "export"] : permissions.filter((item) => item !== "export"))} />
        Allow file exports
      </label>
    </div> : null}
    <p id="agent-coding-workspace-help">{mode?.help ?? "Choose how the agent uses your Project’s code. It can run Python unit tests in an isolated environment without internet access or extra packages."}</p>
  </div>;
}
