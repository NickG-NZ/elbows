//! Every topic, declared once. The name, message type and pattern travel together, so a wrong name
//! or type is a compile error. Deployment details (the robot namespace, device instance names) come
//! from the setup file at runtime.

use std::marker::PhantomData;

use crate::Message;
use crate::msgs::{Image, JointState, LaserScan, Plan, Status};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pattern {
    /// Each subscriber sees only the newest value; a late subscriber gets the last one.
    Latest,
    /// Each subscriber sees every value in order, up to `depth` unread (then the oldest drops).
    Queue { depth: usize },
}

#[derive(Debug)]
pub struct Topic<T> {
    pub name: &'static str,
    pub pattern: Pattern,
    /// Maximum per-subscriber buffer, reserved when the shared-memory service is created.
    pub max_buffer: usize,
    _msg: PhantomData<fn() -> T>,
}

impl<T> Topic<T> {
    pub const fn latest(name: &'static str) -> Self {
        Self {
            name,
            pattern: Pattern::Latest,
            max_buffer: 1,
            _msg: PhantomData,
        }
    }

    /// Latest by default, with room for recorders to request their own deeper buffers.
    pub const fn recordable(name: &'static str, max_buffer: usize) -> Self {
        assert!(max_buffer > 0);
        Self {
            name,
            pattern: Pattern::Latest,
            max_buffer,
            _msg: PhantomData,
        }
    }

    pub const fn default_buffer(&self) -> usize {
        match self.pattern {
            Pattern::Latest => 1,
            Pattern::Queue { depth } => depth,
        }
    }

    pub const fn queue(name: &'static str, depth: usize) -> Self {
        assert!(depth > 0);
        Self {
            name,
            pattern: Pattern::Queue { depth },
            max_buffer: depth,
            _msg: PhantomData,
        }
    }
}

/// Action chunks: policy → robotd's RT thread.
pub const PLAN: Topic<Plan> = Topic::recordable("plan", 64);
/// Robot state every cycle: RT thread → policies, loggers, viewers.
pub const STATE: Topic<JointState> = Topic::recordable("state", 256);
/// Cycle timing and mode, ~10 Hz: RT thread → supervisor, `robotctl`.
pub const STATUS: Topic<Status> = Topic::recordable("status", 64);

/// Raw policy outputs, including discarded predictions and dry-run plans.
pub const POLICY_PREDICTION: Topic<crate::policy_prediction::PolicyPrediction> =
    Topic::recordable("policy_prediction", 64);

/// Frames from the camera whose setup table is `device`: `camera/<device>`, one topic per camera.
/// Built at run time, so the name is leaked: call once per camera, during setup. Not bridged to the
/// network (a frame is megabytes; compress first).
pub fn camera(device: &str) -> Topic<Image> {
    Topic::latest(Box::leak(format!("camera/{device}").into_boxed_str()))
}

/// Deepest buffer a scan subscriber can ask for: seconds of turns, for recorders.
pub const SCAN_MAX_BUFFER: usize = 32;

/// Scans from the lidar whose setup table is `device`: `scan/<device>`, one topic per lidar. Like
/// [`camera`], call once per lidar, during setup; not bridged to the network.
pub fn scan(device: &str) -> Topic<LaserScan> {
    Topic::recordable(
        Box::leak(format!("scan/{device}").into_boxed_str()),
        SCAN_MAX_BUFFER,
    )
}

/// Something that wants to see every declared topic with its type, e.g. to bridge the ones a setup
/// file names.
pub trait TopicVisitor {
    fn visit<T: Message>(&mut self, topic: &'static Topic<T>);
}

/// Visit every topic declared above. A new topic must be added here too.
pub fn visit_all(v: &mut impl TopicVisitor) {
    v.visit(&PLAN);
    v.visit(&STATE);
    v.visit(&STATUS);
    v.visit(&POLICY_PREDICTION);
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Names(Vec<&'static str>);
    impl TopicVisitor for Names {
        fn visit<T: Message>(&mut self, topic: &'static Topic<T>) {
            self.0.push(topic.name);
        }
    }

    #[test]
    fn topic_names_are_unique() {
        let mut names = Names(Vec::new());
        visit_all(&mut names);
        let mut sorted = names.0.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(
            sorted.len(),
            names.0.len(),
            "duplicate topic name in {:?}",
            names.0
        );
    }
}
