//! Non-RT diagnostics, independent of the fixed-layout shared-memory topics.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, sync_channel};

use rt_core::diagnostics::{
    DIAGNOSTIC_VERSION, DiagnosticEvent, MAX_DIAGNOSTIC_BYTES, Severity, unix_ns,
};
use rt_core::time::monotonic_ns;
use serde_json::{Map, Value};
use zenoh::qos::CongestionControl;
use zenoh::sample::Sample;
use zenoh::{Session, Wait};

use crate::{NetError, zerr};

pub struct DiagnosticPublisher {
    publisher: zenoh::pubsub::Publisher<'static>,
    robot: String,
    node: String,
    instance: String,
    sequence: AtomicU64,
}

impl DiagnosticPublisher {
    pub fn new(session: &Session, robot: &str, node: &str) -> Result<Self, NetError> {
        let instance = session.zid().to_string();
        let publisher = session
            .declare_publisher(format!("elbows/{robot}/diagnostics/{node}/{instance}"))
            .congestion_control(CongestionControl::Drop)
            .wait()
            .map_err(zerr)?;
        Ok(Self {
            publisher,
            robot: robot.into(),
            node: node.into(),
            instance,
            sequence: AtomicU64::new(0),
        })
    }

    /// Serialize and publish a diagnostic. Non-RT only; no disk access and no wait for a recorder.
    /// Success means accepted by the transport, not durable delivery. Congestion can drop events.
    pub fn log(
        &self,
        severity: Severity,
        target: &str,
        message: &str,
        fields: Map<String, Value>,
    ) -> Result<(), NetError> {
        let event = DiagnosticEvent {
            version: DIAGNOSTIC_VERSION,
            robot: self.robot.clone(),
            node: self.node.clone(),
            instance: self.instance.clone(),
            sequence: self.sequence.fetch_add(1, Ordering::Relaxed) + 1,
            unix_ns: unix_ns(),
            monotonic_ns: monotonic_ns(),
            severity,
            target: target.into(),
            message: message.into(),
            fields,
        };
        let bytes = serde_json::to_vec(&event).map_err(zerr)?;
        if bytes.len() > MAX_DIAGNOSTIC_BYTES {
            return Err(NetError::Decode(format!(
                "diagnostic exceeds {MAX_DIAGNOSTIC_BYTES} bytes"
            )));
        }
        self.publisher.put(bytes).wait().map_err(zerr)
    }
}

pub struct DiagnosticSubscriber {
    _subscriber: zenoh::pubsub::Subscriber<()>,
    receiver: Receiver<(Sample, u64)>,
    dropped: Arc<AtomicU64>,
    robot: String,
}

impl DiagnosticSubscriber {
    pub fn new(session: &Session, robot: &str, capacity: usize) -> Result<Self, NetError> {
        if capacity == 0 {
            return Err(NetError::Decode(
                "diagnostic buffer must be positive".into(),
            ));
        }
        let (sender, receiver) = sync_channel(capacity);
        let dropped = Arc::new(AtomicU64::new(0));
        let losses = dropped.clone();
        let subscriber = session
            .declare_subscriber(format!("elbows/{robot}/diagnostics/**"))
            .callback(move |sample: Sample| {
                if sample.payload().len() > MAX_DIAGNOSTIC_BYTES
                    || sender.try_send((sample, unix_ns())).is_err()
                {
                    losses.fetch_add(1, Ordering::Relaxed);
                }
            })
            .wait()
            .map_err(zerr)?;
        Ok(Self {
            _subscriber: subscriber,
            receiver,
            dropped,
            robot: robot.into(),
        })
    }

    /// Receive one event and its local Unix receipt time. Invalid versions/identities are errors.
    pub fn try_recv(&self) -> Option<Result<(DiagnosticEvent, u64), NetError>> {
        let (sample, received_ns) = self.receiver.try_recv().ok()?;
        Some((|| {
            let event: DiagnosticEvent =
                serde_json::from_slice(&sample.payload().to_bytes()).map_err(zerr)?;
            let expected = format!(
                "elbows/{}/diagnostics/{}/{}",
                self.robot, event.node, event.instance
            );
            if event.version != DIAGNOSTIC_VERSION
                || event.robot != self.robot
                || event.sequence == 0
                || sample.key_expr().as_str() != expected
            {
                return Err(NetError::Decode(
                    "unsupported diagnostic version or mismatched identity".into(),
                ));
            }
            Ok((event, received_ns))
        })())
    }

    /// Events rejected by the local bounded callback queue (including oversized payloads).
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NetConfig, open};

    #[test]
    fn bounded_diagnostics_validate_identity_version_and_size() {
        let session = open(&NetConfig::default()).unwrap();
        let subscriber = DiagnosticSubscriber::new(&session, "diagnostics_test", 1).unwrap();
        let publisher = DiagnosticPublisher::new(&session, "diagnostics_test", "policy").unwrap();
        for _ in 0..3 {
            publisher
                .log(Severity::Info, "test", "hello", Map::new())
                .unwrap();
        }
        assert_eq!(subscriber.dropped(), 2);
        let (event, received_ns) = subscriber.try_recv().unwrap().unwrap();
        assert_eq!(event.sequence, 1);
        assert_eq!(event.instance, session.zid().to_string());
        assert!(received_ns >= event.unix_ns);
        assert!(subscriber.try_recv().is_none());
        assert!(
            publisher
                .log(
                    Severity::Info,
                    "test",
                    &"x".repeat(MAX_DIAGNOSTIC_BYTES),
                    Map::new()
                )
                .is_err()
        );
        let mut invalid = event.clone();
        invalid.version = 999;
        let key = format!(
            "elbows/diagnostics_test/diagnostics/policy/{}",
            session.zid()
        );
        session
            .put(key.clone(), serde_json::to_vec(&invalid).unwrap())
            .wait()
            .unwrap();
        assert!(subscriber.try_recv().unwrap().is_err());
        invalid = event;
        invalid.node = "forged".into();
        session
            .put(key, serde_json::to_vec(&invalid).unwrap())
            .wait()
            .unwrap();
        assert!(subscriber.try_recv().unwrap().is_err());
    }
}
