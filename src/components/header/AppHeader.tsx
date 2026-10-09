"use client";
/** Header: identity, camera control, and the three secondary surfaces (Settings · Console · Diagnostics). */
type Panels = { settings: boolean; diagnostics: boolean; console: boolean };

export function AppHeader({ status, onStart, onStop, devices, deviceId, onDevice, panels, onToggleSettings, onToggleDiagnostics, onToggleConsole, error }: {
  status: "idle" | "starting" | "running" | "error"; onStart: () => void; onStop: () => void;
  devices: MediaDeviceInfo[]; deviceId: string; onDevice: (id: string) => void;
  panels: Panels; onToggleSettings: () => void; onToggleDiagnostics: () => void; onToggleConsole: () => void; error: string | null;
}) {
  return <header className="app-header">
    <div className="brand"><strong>Motion Puppet</strong><span>dev</span></div>
    <div className="header-camera">
      {status !== "running"
        ? <button type="button" className="primary" onClick={onStart} disabled={status === "starting"}>{status === "starting" ? "Starting…" : "Start camera"}</button>
        : <button type="button" onClick={onStop}>Stop camera</button>}
      {devices.length > 1 && <select aria-label="Camera device" value={deviceId} onChange={e => onDevice(e.target.value)}>
        {devices.map((d, i) => <option key={d.deviceId || i} value={d.deviceId}>{d.label || `Camera ${i + 1}`}</option>)}
      </select>}
      {error && <span className="header-error" role="alert">{error}</span>}
    </div>
    <nav className="header-panels" aria-label="Panels">
      <button type="button" aria-pressed={panels.settings} onClick={onToggleSettings}>Settings</button>
      <button type="button" aria-pressed={panels.console} onClick={onToggleConsole}>Console</button>
      <button type="button" aria-pressed={panels.diagnostics} onClick={onToggleDiagnostics}>Diagnostics</button>
    </nav>
  </header>;
}
