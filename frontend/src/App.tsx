import { useEffect, useState } from "react";

interface HealthStatus {
  status: string;
  service: string;
  version: string;
  verifier_version: string;
  environment: string;
  llm_mode: string;
  python_version: string;
  timestamp_utc: string;
}

export default function App() {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/health")
      .then((res) => {
        if (!res.ok) {
          throw new Error(`HTTP ${res.status}`);
        }
        return res.json();
      })
      .then((data: HealthStatus) => setHealth(data))
      .catch((err: Error) => setError(err.message));
  }, []);

  return (
    <div className="pvfic-shell">
      <header className="pvfic-header">
        <div className="pvfic-brand">
          <div className="pvfic-brand-mark">PV</div>
          <div>
            <h1 className="pvfic-title">
              Provenance-Verified Fraud Investigation Copilot
            </h1>
            <p className="pvfic-subtitle">
              Verification-First Financial Crime Investigation Platform
            </p>
          </div>
        </div>
        <div>
          {health ? (
            <span className="pvfic-pill pvfic-pill--sage">
              Backend {health.status.toUpperCase()} · v{health.version} · LLM:{" "}
              {health.llm_mode}
            </span>
          ) : error ? (
            <span className="pvfic-pill pvfic-pill--amber">
              Backend unreachable ({error})
            </span>
          ) : (
            <span className="pvfic-pill pvfic-pill--amber">
              Connecting to backend...
            </span>
          )}
        </div>
      </header>

      <main className="pvfic-main">
        <section className="pvfic-card">
          <h2 style={{ marginTop: 0, fontSize: "1.05rem" }}>
            System Pipeline Architecture
          </h2>
          <p style={{ color: "var(--text-secondary)", marginBottom: "0.75rem" }}>
            <strong>INVESTIGATE</strong> →{" "}
            <strong>GENERATE STRUCTURED CLAIMS</strong> →{" "}
            <strong>VERIFY CLAIMS</strong> → <strong>GATE</strong> →{" "}
            <strong>COMPILE REPORT</strong>
          </p>
          <p style={{ color: "var(--text-muted)", fontSize: "0.9rem", margin: 0 }}>
            Phase 1 foundation initialized. Investigation screens (Overview,
            Case Queue, Transaction Graph, Claim Verification, Report, Evaluation,
            Provenance Ledger) will be connected in Phases 2–7 as backend
            modules come online.
          </p>
        </section>
      </main>
    </div>
  );
}
