export type GridPointStatus =
  | "pending"
  | "running"
  | "verified"
  | "unverified"
  | "infeasible"
  | "failed";

export type TrajectorySample = {
  elapsed_seconds: number;
  position_km: number[];
  velocity_km_s: number[];
  mass_kg: number;
};

export type StoredOptimizationResult = {
  departure_body: string;
  arrival_body: string;
  departure_utc: string;
  arrival_utc: string;
  trajectory: TrajectorySample[];
  control_history: Array<Record<string, unknown>>;
  metrics: {
    initial_mass_kg: number;
    dry_mass_kg: number;
    final_mass_kg: number;
    propellant_consumed_kg: number;
  };
};

export type PorkchopGridCell = {
  flatIndex: number;
  departureIndex: number;
  arrivalIndex: number;
  departureUtc: string;
  arrivalUtc: string;
  status: GridPointStatus;
  optimizationStatus: string;
  verificationStatus: string;
  feasible: boolean;
  finalMassKg?: number;
  propellantConsumedKg?: number;
  reason?: string;
  solverDiagnostics?: Record<string, unknown>;
  optimizationResult?: StoredOptimizationResult;
  verificationResult?: Record<string, unknown>;
};

export type PorkchopBatchResult = {
  grid_size: number;
  total_points: number;
  batch_offset: number;
  next_offset: number;
  complete: boolean;
  points: Array<{
    flat_index: number;
    departure_index: number;
    arrival_index: number;
    departure_utc: string;
    arrival_utc: string;
    status: Exclude<GridPointStatus, "pending" | "running">;
    optimization_status: string;
    verification_status: string;
    feasible: boolean;
    final_mass_kg?: number;
    propellant_consumed_kg?: number;
    reason?: string;
    solver_diagnostics?: Record<string, unknown>;
    optimization_result?: StoredOptimizationResult;
    verification_result?: Record<string, unknown>;
  }>;
};
