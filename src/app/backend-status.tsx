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
      .then((health) => active && setStatus({ kind: "healthy", health }))
      .catch((error: unknown) =>
        active &&
        setStatus({
          kind: "unavailable",
          message: error instanceof Error ? error.message : "Backend unavailable",
        }),
      );
    return () => {
      active = false;
    };
  }, []);

  if (status.kind === "loading") {
    return <p className="rounded-md border border-zinc-200 px-4 py-3 text-sm text-zinc-600">Checking backend…</p>;
  }
  if (status.kind === "unavailable") {
    return <p className="rounded-md border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700">Backend unavailable: {status.message}</p>;
  }
  return (
    <div className="w-full rounded-md border border-emerald-200 bg-emerald-50 px-4 py-3 text-sm text-emerald-800">
      <p className="font-medium">Backend healthy — {status.health.api.name} v{status.health.api.version}</p>
      <ul className="mt-2 grid gap-1 sm:grid-cols-3">
        {Object.entries(status.health.dependencies).map(([name, dependency]) => (
          <li key={name}>{name}: {dependency.available ? "available" : "missing"}{dependency.version ? ` (${dependency.version})` : ""}</li>
        ))}
      </ul>
    </div>
  );
}
