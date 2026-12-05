export type BackendHealth = {
  status: "ok";
  api: { name: string; version: string };
  dependencies: Record<
    string,
    { available: boolean; version?: string | null; error?: string }
  >;
  solvers: Record<string, boolean>;
};

export function getBackendBaseUrl() {
  const configuredUrl = process.env.NEXT_PUBLIC_BACKEND_URL?.trim();
  const fallbackUrl =
    process.env.NODE_ENV === "production"
      ? "https://interplanetary-transfer-solver-production.up.railway.app"
      : "http://localhost:8000";
  return (configuredUrl || fallbackUrl).replace(/\/+$/, "");
}

export async function getBackendHealth(timeoutMs = 3000): Promise<BackendHealth> {
  const baseUrl = getBackendBaseUrl();
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${baseUrl}/health`, {
      cache: "no-store",
      signal: controller.signal,
    });
    if (!response.ok) {
      throw new Error(`Backend returned HTTP ${response.status}`);
    }
    return (await response.json()) as BackendHealth;
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new Error("Backend health request timed out");
    }
    if (error instanceof TypeError) {
      throw new Error(
        `Could not reach the API at ${baseUrl}. Check that FastAPI is running, NEXT_PUBLIC_BACKEND_URL is correct, and BACKEND_CORS_ORIGINS includes this site.`,
      );
    }
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}
