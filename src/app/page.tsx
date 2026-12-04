import { BackendStatus } from "./backend-status";

export default function Home() {
  return (
    <main className="mx-auto flex min-h-screen w-full max-w-4xl flex-col gap-8 px-6 py-16">
      <header className="space-y-3">
        <p className="text-sm font-semibold uppercase tracking-[0.2em] text-emerald-700">
          Mission design workspace
        </p>
        <h1 className="text-4xl font-semibold tracking-tight">
          Interplanetary Transfer Solver
        </h1>
        <p className="max-w-2xl text-lg leading-8 text-zinc-600">
          A finite-thrust trajectory design application for planning transfers
          through an n-body solar-system environment.
        </p>
      </header>
      <section className="space-y-3" aria-label="System status">
        <h2 className="text-lg font-semibold">System status</h2>
        <BackendStatus />
      </section>
      <section className="grid gap-4 sm:grid-cols-3">
        {["Mission configuration", "Porkchop analysis", "3D trajectory view"].map(
          (label) => (
            <div key={label} className="min-h-32 rounded-lg border border-zinc-200 p-5">
              <p className="font-medium">{label}</p>
              <p className="mt-2 text-sm text-zinc-500">Available in later milestones</p>
            </div>
          ),
        )}
      </section>
    </main>
  );
}
