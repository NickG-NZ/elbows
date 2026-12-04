//! Versioned, non-RT diagnostic events. JSON on the network and in recordings.
//! Monotonic timestamps belong to the emitting host; Unix timestamps permit cross-host alignment
//! only to the accuracy of the machines' clock synchronization.

use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

pub const DIAGNOSTIC_VERSION: u32 = 1;
pub const MAX_DIAGNOSTIC_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Trace,
    Debug,
    Info,
    Warn,
    Error,
}

impl std::str::FromStr for Severity {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "trace" => Ok(Self::Trace),
            "debug" => Ok(Self::Debug),
            "info" => Ok(Self::Info),
            "warn" | "warning" => Ok(Self::Warn),
            "error" | "critical" => Ok(Self::Error),
            _ => Err("severity must be trace, debug, info, warn or error"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiagnosticEvent {
    pub version: u32,
    pub robot: String,
    pub node: String,
    /// Zenoh session ID, shared with this node's presence announcement.
    pub instance: String,
    /// Starts at 1; increases for every attempted publication. Gaps reveal missed events.
    pub sequence: u64,
    pub unix_ns: u64,
    pub monotonic_ns: u64,
    pub severity: Severity,
    pub target: String,
    pub message: String,
    pub fields: Map<String, Value>,
}

pub fn unix_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
        .min(u64::MAX as u128) as u64
}

/// Embedded in MCAP so readers do not need the elbows source tree to decode diagnostics.
pub fn diagnostic_schema() -> Value {
    json!({
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": "elbows.DiagnosticEvent/1", "type": "object",
        "required": ["version", "robot", "node", "instance", "sequence", "unix_ns", "monotonic_ns", "severity", "target", "message", "fields"],
        "properties": {
            "version": {"const": 1},
            "robot": {"type": "string"}, "node": {"type": "string"},
            "instance": {"type": "string"}, "sequence": {"type": "integer", "minimum": 1},
            "unix_ns": {"type": "integer", "minimum": 0},
            "monotonic_ns": {"type": "integer", "minimum": 0},
            "severity": {"enum": ["trace", "debug", "info", "warn", "error"]},
            "target": {"type": "string"}, "message": {"type": "string"},
            "fields": {"type": "object"}
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_round_trip_preserves_structured_fields() {
        let event = DiagnosticEvent {
            version: DIAGNOSTIC_VERSION,
            robot: "arm".into(),
            node: "policy".into(),
            instance: "abc".into(),
            sequence: 1,
            unix_ns: 123,
            monotonic_ns: 45,
            severity: Severity::Warn,
            target: "inference".into(),
            message: "late".into(),
            fields: json!({"duration_ms": 182, "retry": false, "labels": ["a", "b"]})
                .as_object()
                .unwrap()
                .clone(),
        };
        let bytes = serde_json::to_vec(&event).unwrap();
        assert_eq!(
            serde_json::from_slice::<DiagnosticEvent>(&bytes).unwrap(),
            event
        );
        assert_eq!("WARNING".parse::<Severity>().unwrap(), Severity::Warn);
        assert!("oops".parse::<Severity>().is_err());
    }
}
