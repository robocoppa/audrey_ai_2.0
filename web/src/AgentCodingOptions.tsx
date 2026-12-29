import { validPythonReleaseFilename, type CodingPermission } from "./api";

export interface AgentCodingDraft {
  permissions: CodingPermission[];
  pythonRelease?: string;
  requireReleaseApproval?: true;
  allowFixtureRepairs?: true;
}

const classRepairHelp = "Only a literal input in a failing class’s setUp can be corrected after testing. Assertions stay locked.";
const repairHelp = "Existing test modules are protected. Audrey can correct one literal input in a failing class’s setUp or at the start of a failing test method. Assertions stay locked.";

const modes: { label: string; permissions: CodingPermission[]; help: string }[] = [
  { label: "Edit and test", permissions: ["edit", "test", "export"], help: "Audrey runs existing Python tests in isolation before the first edit and checks the edited code before Review ends." },
  { label: "Edit only", permissions: ["edit", "export"], help: "The agent can edit the Project’s code. Test execution is disabled." },
  { label: "Test only", permissions: ["test"], help: "Audrey runs the saved Python tests when Work begins. The source stays unchanged." },
  { label: "Inspect only", permissions: [], help: "The agent can read the Project’s code. Edits and test execution are disabled." },
];

function modeFor(permissions: CodingPermission[]) {
  return modes.find((mode) => mode.permissions.includes("edit") === permissions.includes("edit")
    && mode.permissions.includes("test") === permissions.includes("test"))!;
}

export function AgentCodingBadge({ permissions, pythonRelease, allowFixtureRepairs, allowInlineFixtureRepairs }:
  Partial<AgentCodingDraft> & { allowInlineFixtureRepairs?: true }) {
  const restricted = permissions && permissions.length < 3;
  return <>
    <span className="agents-status agents-coding-badge">
      Coding workspace{restricted ? ` · ${modeFor(permissions).label} · Exports ${permissions.includes("export") ? "on" : "off"}` : ""}
      {pythonRelease && <span className="agents-release-request" title={pythonRelease}>· Verify {pythonRelease}</span>}
    </span>
    {pythonRelease && allowFixtureRepairs && <span className="agents-status" title={allowInlineFixtureRepairs ? repairHelp : classRepairHelp}>Test setup repairs allowed</span>}
  </>;
}

export function AgentCodingOptions({ value, disabled, onChange }: {
  value: AgentCodingDraft | null;
  disabled: boolean;
  onChange: (value: AgentCodingDraft | null) => void;
}) {
  const mode = value && modeFor(value.permissions);
  const release = value?.pythonRelease;
  const invalid = release !== undefined && !validPythonReleaseFilename(release);
  return <div className="agents-coding-workspace">
    <label>
      <input type="checkbox" checked={value !== null} disabled={disabled} aria-describedby="agent-coding-workspace-help"
        onChange={(event) => onChange(event.target.checked ? { permissions: modes[0].permissions } : null)} />
      Coding workspace
    </label>
    {value && mode ? <div className="agents-coding-options">
      <label>Workspace mode
        <select value={mode.label} disabled={disabled} aria-describedby="agent-coding-workspace-help"
          onChange={(event) => onChange({ permissions: modes[event.target.selectedIndex].permissions })}>
          {modes.map(({ label }) => <option key={label}>{label}</option>)}
        </select>
      </label>
      <label title="Allow the agent to save output files in My Files">
        <input type="checkbox" checked={value.permissions.includes("export")} disabled={disabled}
          onChange={(event) => onChange({ permissions: event.target.checked
            ? [...value.permissions, "export"] : value.permissions.filter((item) => item !== "export") })} />
        Allow file exports
      </label>
      {value.permissions.length === 3 && <label>
        <input type="checkbox" checked={release !== undefined} disabled={disabled} aria-describedby="agent-coding-workspace-help"
          onChange={(event) => onChange({ permissions: value.permissions, ...(event.target.checked ? { pythonRelease: "release.zip" } : {}) })} />
        Verify Python ZIP
      </label>}
      {release !== undefined && <div className="agents-release-options">
        <label className="agents-release-name">ZIP filename
          <input type="text" value={release} required spellCheck={false} disabled={disabled}
            aria-invalid={invalid} aria-describedby={invalid ? "agent-release-error" : "agent-coding-workspace-help"}
            onChange={(event) => onChange({ ...value, pythonRelease: event.target.value })} />
        </label>
        <label>
          <input type="checkbox" disabled={disabled} checked={Boolean(value.requireReleaseApproval)} aria-describedby="agent-coding-workspace-help"
            onChange={(event) => onChange({ ...value, requireReleaseApproval: event.target.checked || undefined })} />
          Ask before publishing
        </label>
        <label title={repairHelp}>
          <input type="checkbox" disabled={disabled} checked={Boolean(value.allowFixtureRepairs)} aria-describedby="agent-test-setup-help"
            onChange={(event) => onChange({ ...value, allowFixtureRepairs: event.target.checked || undefined })} />
          Allow test setup repairs
        </label>
      </div>}
    </div> : null}
    {invalid && <p id="agent-release-error" role="alert">Use a filename ending in .zip, up to 180 characters, without folders or reserved names.</p>}
    <p id="agent-coding-workspace-help">{release !== undefined
      ? <>Audrey runs the suite, replays <code>test_acceptance.py</code> from the project root and runs a local reviewer’s independent checks. All three must finish with no failures or skips. {value?.requireReleaseApproval && "Only the approved ZIP can be saved to My Files."}</>
      : mode?.help ?? "Choose how the agent uses your Project’s code. It can run Python unit tests in an isolated environment without internet access or extra packages."}</p>
    {release !== undefined && <p id="agent-test-setup-help" hidden={!value?.allowFixtureRepairs}>{repairHelp}</p>}
  </div>;
}
