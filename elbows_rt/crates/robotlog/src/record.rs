//! File representations are JSON with embedded schemas, independent of Rust's memory layout.
use rt_core::diagnostics::{DiagnosticEvent, diagnostic_schema};
use rt_core::msgs::{JointState, LaserScan, MAX_SCAN_POINTS, Plan, Status};
use rt_core::policy_prediction::{PolicyPrediction, policy_prediction_schema};
use serde_json::{Value, json};

pub(crate) enum Payload {
    State(Box<JointState>),
    Plan(Box<Plan>),
    Status(Box<Status>),
    Diagnostic(Box<DiagnosticEvent>),
    PolicyPrediction(Box<PolicyPrediction>),
    Scan {
        device: String,
        scan: Box<LaserScan>,
    },
}

pub(crate) struct Record {
    pub received_ns: u64,
    pub payload: Payload,
}

impl Payload {
    pub fn topic(&self) -> String {
        match self {
            Self::PolicyPrediction(_) => "policy_prediction".into(),
            Self::Scan { device, .. } => format!("scan/{device}"),
            Self::State(_) => "state".into(),
            Self::Plan(_) => "plan".into(),
            Self::Status(_) => "status".into(),
            Self::Diagnostic(event) => format!("diagnostics/{}/{}", event.node, event.instance),
        }
    }

    pub fn sequence(&self) -> u64 {
        match self {
            Self::PolicyPrediction(e) => e.seq,
            Self::Scan { scan, .. } => scan.seq,
            Self::State(s) => s.cycle,
            Self::Plan(p) => p.seq,
            Self::Status(s) => s.last.cycle,
            Self::Diagnostic(e) => e.sequence,
        }
    }

    pub fn value(&self) -> Value {
        match self {
            Self::PolicyPrediction(e) => e.value(),
            Self::Scan { scan, .. } => scan_value(scan),
            Self::State(s) => state_value(s),
            Self::Plan(p) => json!({
                "seq": p.seq, "t0_ns": p.t0_ns, "obs_stamp_ns": p.obs_stamp_ns,
                "dt_ns": p.dt_ns, "n": p.n, "n_joints": p.n_joints,
                // Keep all slots, including malformed/unused entries, for diagnosis.
                "q_ref":p.reference_waypoints().map(|rows|rows.iter().map(|q|q.to_vec()).collect::<Vec<_>>()),
                "q": p.q.iter().map(|q| q.to_vec()).collect::<Vec<_>>()
            }),
            Self::Status(s) => json!({
                "last": state_value(&s.last),
                "cycles": s.stats.cycles, "missed": s.stats.missed,
                "latency": s.stats.latency.counts.to_vec(), "exec": s.stats.exec.counts.to_vec()
            }),
            Self::Diagnostic(e) => serde_json::to_value(e).expect("diagnostic values serialize"),
        }
    }

    pub fn schema(&self) -> (&'static str, Value) {
        let integer = || json!({"type": "integer", "minimum": 0});
        let numbers = || json!({"type": "array", "items": {"type": ["number", "null"]}});
        match self {
            Self::PolicyPrediction(_) => ("elbows.PolicyPrediction/2", policy_prediction_schema()),
            Self::Scan { .. } => (
                "elbows.recording.LaserScan/1",
                object_schema(json!({
                    "stamp_ns": integer(), "duration_ns": integer(), "seq": integer(),
                    "speed_rad_s": {"type": ["number", "null"]}, "n": integer(),
                    "angle": numbers(), "range": numbers(), "intensity": numbers()
                })),
            ),
            Self::State(_) => ("elbows.recording.JointState/2", state_schema()),
            Self::Plan(_) => (
                "elbows.recording.Plan/2",
                object_schema(json!({
                    "seq": integer(), "t0_ns": integer(), "obs_stamp_ns": integer(),
                    "dt_ns": integer(), "n": integer(), "n_joints": integer(),
                    "q_ref": {"type":["array","null"],"items":numbers()},
                    "q": {"type": "array", "items": numbers()}
                })),
            ),
            Self::Status(_) => (
                "elbows.recording.Status/2",
                object_schema(json!({
                    "last": state_schema(), "cycles": integer(), "missed": integer(),
                    "latency": {"type": "array", "items": integer()},
                    "exec": {"type": "array", "items": integer()}
                })),
            ),
            Self::Diagnostic(_) => ("elbows.DiagnosticEvent/1", diagnostic_schema()),
        }
    }
}

fn state_value(s: &JointState) -> Value {
    json!({
        "stamp_ns": s.stamp_ns, "cycle": s.cycle, "plan_seq": s.plan_seq,
        "mode": s.mode, "plans_rejected": s.plans_rejected, "n_joints": s.n_joints,
        "q_ref": s.q_ref.to_vec(), "q_cmd": s.q_cmd.to_vec(), "q_meas": s.q_meas.to_vec(), "qd_meas": s.qd_meas.to_vec()
    })
}

/// Only the points in use: most slots are empty.
fn scan_value(scan: &LaserScan) -> Value {
    let used = ..(scan.n as usize).min(MAX_SCAN_POINTS);
    json!({
        "stamp_ns": scan.stamp_ns, "duration_ns": scan.duration_ns, "seq": scan.seq,
        "speed_rad_s": scan.speed_rad_s, "n": scan.n,
        "angle": scan.angle[used].to_vec(), "range": scan.range[used].to_vec(),
        "intensity": scan.intensity[used].to_vec()
    })
}

fn state_schema() -> Value {
    let integer = || json!({"type": "integer", "minimum": 0});
    let numbers = || json!({"type": "array", "items": {"type": ["number", "null"]}});
    object_schema(json!({
        "stamp_ns": integer(), "cycle": integer(), "plan_seq": integer(),
        "mode": integer(), "plans_rejected": integer(), "n_joints": integer(),
        "q_ref": numbers(), "q_cmd": numbers(), "q_meas": numbers(), "qd_meas": numbers()
    }))
}

fn object_schema(properties: Value) -> Value {
    let required: Vec<_> = properties.as_object().unwrap().keys().cloned().collect();
    json!({"$schema": "http://json-schema.org/draft-07/schema#", "type": "object", "required": required, "properties": properties})
}
