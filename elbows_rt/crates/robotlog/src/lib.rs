//! A recorder node's capture loop and bounded background MCAP writer.
//! Data subscriptions have independent buffers; diagnostics use wildcard Zenoh subscriptions.

pub mod config;
mod record;
mod writer;

use std::collections::BTreeMap;
use std::path::Path;

use rt_core::diagnostics::unix_ns;
use rt_core::msgs::{JointState, LaserScan, Plan, Status};
use rt_core::time::monotonic_ns;
use rt_core::topics::{PLAN, STATE, STATUS, scan};
use rt_node::{DiagnosticSubscriber, Node, Subscriber};
use serde::{Deserialize, Serialize};

use config::Config;
use record::{Payload, Record};
use writer::WriterThread;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Stats {
    pub received: u64,
    pub writer_dropped: BTreeMap<String, u64>,
    pub diagnostic_queue_dropped: u64,
    pub invalid_diagnostics: u64,
    /// Observed gaps only, not proof of complete capture. Status is intentionally decimated.
    pub sequence_gaps: BTreeMap<String, u64>,
    pub sequence_resets: BTreeMap<String, u64>,
}

pub struct Recorder {
    states: Option<Subscriber<JointState>>,
    plans: Option<Subscriber<Plan>>,
    status: Option<Subscriber<Status>>,
    diagnostics: Option<DiagnosticSubscriber>,
    policy_predictions: Option<Subscriber<rt_core::policy_prediction::PolicyPrediction>>,
    /// By device name.
    scans: Vec<(String, Subscriber<LaserScan>)>,
    config: Config,
    writer: WriterThread,
    stats: Stats,
    sequences: BTreeMap<String, u64>,
}

impl Recorder {
    /// Subscribe before opening the file. Existing output files are never overwritten.
    /// Record on the robot host to avoid latest-value loss at robotd's network bridge.
    pub fn start(
        node: &Node,
        path: &Path,
        config: &Config,
        mut metadata: BTreeMap<String, String>,
    ) -> Result<Self, String> {
        config.validate()?;
        if node.link() != &rt_node::Link::Local {
            return Err(
                "record on the robot host with Link::Local; the remote bridge can skip samples"
                    .into(),
            );
        }
        let states = config
            .records("state")
            .then(|| node.subscriber(&STATE, Some(config.buffers.state)))
            .transpose()
            .map_err(|e| e.to_string())?;
        let plans = config
            .records("plan")
            .then(|| node.subscriber(&PLAN, Some(config.buffers.plan)))
            .transpose()
            .map_err(|e| e.to_string())?;
        let status = config
            .records("status")
            .then(|| node.subscriber(&STATUS, Some(config.buffers.status)))
            .transpose()
            .map_err(|e| e.to_string())?;
        let policy_predictions = config
            .records("policy_prediction")
            .then(|| {
                node.subscriber(
                    &rt_core::topics::POLICY_PREDICTION,
                    Some(config.buffers.policy_prediction),
                )
            })
            .transpose()
            .map_err(|e| e.to_string())?;
        let scans = config
            .lidars
            .iter()
            .map(|name| {
                let scans = node.subscriber(&scan(name), Some(config.buffers.scan))?;
                Ok((name.clone(), scans))
            })
            .collect::<Result<Vec<_>, rt_node::NodeError>>()
            .map_err(|e| e.to_string())?;
        let diagnostics = config
            .diagnostics
            .then(|| node.diagnostic_subscriber(config.diagnostic_queue_capacity))
            .transpose()
            .map_err(|e| e.to_string())?;
        metadata.insert(
            "recorder_config".into(),
            serde_json::to_string(config).map_err(|e| e.to_string())?,
        );
        let started_unix_ns = unix_ns();
        metadata.insert("robot".into(), node.robot().into());
        metadata.insert(
            "run_id".into(),
            format!("{}-{started_unix_ns}-{}", node.robot(), std::process::id()),
        );
        metadata.insert("started_unix_ns".into(), started_unix_ns.to_string());
        metadata.insert("started_monotonic_ns".into(), monotonic_ns().to_string());
        metadata.insert("format_version".into(), "1".into());
        metadata.insert("clock".into(), "MCAP times are Unix ns; telemetry payload timestamps use the robot host CLOCK_MONOTONIC; diagnostic monotonic_ns uses the emitting host clock".into());
        metadata.insert("loss_accounting".into(), "bounded queues; observed sequence gaps only; initial and trailing transport loss may be unobservable; status is decimated".into());
        let writer = WriterThread::start(path, config, metadata)?;
        Ok(Self {
            states,
            plans,
            status,
            diagnostics,
            policy_predictions,
            scans,
            writer,
            config: config.clone(),
            stats: Stats::default(),
            sequences: BTreeMap::new(),
        })
    }

    /// Capture available messages without waiting for disk. Call regularly (e.g. every 1 ms).
    pub fn poll(&mut self) -> Result<usize, String> {
        self.writer.check_running()?;
        let mut records = Vec::new();
        if let Some(states) = &self.states {
            states
                .drain_up_to(self.config.buffers.state, |state| {
                    records.push(Record {
                        received_ns: unix_ns(),
                        payload: Payload::State(Box::new(state)),
                    });
                })
                .map_err(|e| e.to_string())?;
        }
        if let Some(plans) = &self.plans {
            plans
                .drain_up_to(self.config.buffers.plan, |plan| {
                    records.push(Record {
                        received_ns: unix_ns(),
                        payload: Payload::Plan(Box::new(plan)),
                    });
                })
                .map_err(|e| e.to_string())?;
        }
        if let Some(status) = &self.status {
            status
                .drain_up_to(self.config.buffers.status, |status| {
                    records.push(Record {
                        received_ns: unix_ns(),
                        payload: Payload::Status(Box::new(status)),
                    });
                })
                .map_err(|e| e.to_string())?;
        }
        if let Some(diagnostics) = &self.diagnostics {
            for _ in 0..self.config.diagnostic_queue_capacity {
                let Some(event) = diagnostics.try_recv() else {
                    break;
                };
                match event {
                    Ok((event, received_ns)) => records.push(Record {
                        received_ns,
                        payload: Payload::Diagnostic(Box::new(event)),
                    }),
                    Err(_) => self.stats.invalid_diagnostics += 1,
                }
            }
            self.stats.diagnostic_queue_dropped = diagnostics.dropped();
        }
        if let Some(predictions) = &self.policy_predictions {
            predictions
                .drain_up_to(self.config.buffers.policy_prediction, |event| {
                    records.push(Record {
                        received_ns: unix_ns(),
                        payload: Payload::PolicyPrediction(Box::new(event)),
                    })
                })
                .map_err(|e| e.to_string())?;
        }
        for (device, scans) in &self.scans {
            scans
                .drain_up_to(self.config.buffers.scan, |scan| {
                    records.push(Record {
                        received_ns: unix_ns(),
                        payload: Payload::Scan {
                            device: device.clone(),
                            scan: Box::new(scan),
                        },
                    });
                })
                .map_err(|e| e.to_string())?;
        }
        let count = records.len();
        for record in records {
            let topic = record.payload.topic();
            let sequence_key = match &record.payload {
                Payload::PolicyPrediction(p) => format!("{topic}/{}", p.run_id),
                _ => topic.clone(),
            };
            let sequence = record.payload.sequence();
            if !matches!(record.payload, Payload::Status(_))
                && let Some(previous) = self.sequences.insert(sequence_key.clone(), sequence)
            {
                if sequence > previous.saturating_add(1) {
                    *self
                        .stats
                        .sequence_gaps
                        .entry(sequence_key.clone())
                        .or_default() += sequence - previous - 1;
                } else if sequence <= previous {
                    *self
                        .stats
                        .sequence_resets
                        .entry(sequence_key.clone())
                        .or_default() += 1;
                }
            }
            self.stats.received += 1;
            if !self.writer.enqueue(record)? {
                *self.stats.writer_dropped.entry(topic).or_default() += 1;
            }
        }
        Ok(count)
    }

    pub fn stats(&self) -> &Stats {
        &self.stats
    }

    /// Drain once more, finish the MCAP indexes, flush and sync the file, then join the writer.
    /// Returns captured statistics and the number of messages written.
    pub fn finish(mut self) -> Result<(Stats, u64), String> {
        let capture = self.poll();
        let stats = self.stats;
        let written = self.writer.finish(stats.clone())?;
        capture?;
        Ok((stats, written))
    }
}
