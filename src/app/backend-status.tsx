"use client";

import { useEffect, useState } from "react";
import { getBackendHealth, type BackendHealth } from "@/lib/backend";

type Status =
  | { kind: "loading" }
  | { kind: "healthy"; health: BackendHealth }
  | { kind: "unavailable"; message: string };

export function BackendStatus() {
  const [status, setStatus] = useState<Status>({ kind: "loading" });

  useEffect(() => {
    let active = true;
    getBackendHealth()
      .then((health) => {
        if (active) setStatus({ kind: "healthy", health });
      })
      .catch((error: unknown) => {
        if (active) {
          setStatus({
            kind: "unavailable",
            message: error instanceof Error ? error.message : "Backend unavailable",
          });
        }
      });

    return () => {
      active = false;
    };
  }, []);

  if (status.kind === "loading") {
    return (
      <div className="backend-status" data-state="loading" role="status" aria-live="polite">
        <span className="backend-status-dot" />
        Checking API
      </div>
    );
  }

  if (status.kind === "unavailable") {
    return (
      <div
        className="backend-status"
        data-state="unavailable"
        role="status"
        aria-live="polite"
        title={status.message}
      >
        <span className="backend-status-dot" />
        API unavailable
      </div>
    );
  }

  return (
    <div className="backend-status" data-state="healthy">
      <span className="backend-status-dot" />
      <details>
        <summary>API connected</summary>
        <div className="backend-details">
          <strong>
            {status.health.api.name} v{status.health.api.version}
          </strong>
          {Object.entries(status.health.dependencies).map(([name, dependency]) => (
            <p key={name}>
              {name}: {dependency.available ? "available" : "unavailable"}
              {dependency.version ? ` · ${dependency.version}` : ""}
              {dependency.error ? ` · ${dependency.error}` : ""}
            </p>
          ))}
          <p>IPOPT: {status.health.solvers.ipopt ? "available" : "unavailable"}</p>
        </div>
      </details>
    </div>
  );
}
