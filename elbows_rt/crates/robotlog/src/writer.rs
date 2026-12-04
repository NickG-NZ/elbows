use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError, sync_channel};
use std::thread::JoinHandle;
use std::time::Instant;

use mcap::records::{MessageHeader, Metadata};

use crate::Stats;
use crate::config::{Compression, Config};
use crate::record::{Payload, Record};

pub(crate) enum WriteRequest {
    Record(Box<Record>),
    Finish(Stats),
}

pub(crate) struct WriterThread {
    sender: SyncSender<WriteRequest>,
    thread: JoinHandle<Result<u64, String>>,
}

impl WriterThread {
    pub fn start(
        path: &Path,
        config: &Config,
        metadata: BTreeMap<String, String>,
    ) -> Result<Self, String> {
        config.validate()?;
        let config = config.clone();
        // Refuse overwriting a recording. Parent directories must already exist.
        let file = File::options()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let (sender, receiver) = sync_channel(config.writer_queue_capacity);
        let (ready_tx, ready_rx) = sync_channel(1);
        let thread = std::thread::Builder::new()
            .name("mcap-writer".into())
            .spawn(move || {
                let result = run(file, receiver, metadata, ready_tx, config);
                result.map_err(|e| e.to_string())
            })
            .map_err(|e| e.to_string())?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self { sender, thread }),
            _ => match thread.join() {
                Ok(Err(error)) => Err(error),
                _ => Err("MCAP writer failed during startup".into()),
            },
        }
    }

    pub fn check_running(&self) -> Result<(), String> {
        if self.thread.is_finished() {
            Err("MCAP writer stopped; finish the recorder to retrieve its error".into())
        } else {
            Ok(())
        }
    }

    pub fn enqueue(&self, record: Record) -> Result<bool, String> {
        match self.sender.try_send(WriteRequest::Record(Box::new(record))) {
            Ok(()) => Ok(true),
            Err(TrySendError::Full(_)) => Ok(false),
            Err(TrySendError::Disconnected(_)) => Err("MCAP writer stopped".into()),
        }
    }

    pub fn finish(self, stats: Stats) -> Result<u64, String> {
        // Shutdown may wait for disk: this is the recorder, never robotd or an RT thread.
        let _ = self.sender.send(WriteRequest::Finish(stats));
        drop(self.sender);
        self.thread
            .join()
            .map_err(|_| "MCAP writer panicked".to_string())?
    }
}

fn run(
    file: File,
    receiver: Receiver<WriteRequest>,
    metadata: BTreeMap<String, String>,
    ready: SyncSender<Result<(), String>>,
    config: Config,
) -> Result<u64, Box<dyn std::error::Error>> {
    let mut writer = mcap::WriteOptions::new()
        .compression(match config.compression {
            Compression::Zstd => Some(mcap::Compression::Zstd),
            Compression::None => None,
        })
        .chunk_size(Some(config.chunk_size_bytes))
        .create(BufWriter::new(file))?;
    writer.write_metadata(&Metadata {
        name: "elbows.run".into(),
        metadata,
    })?;
    writer.flush()?;
    let _ = ready.send(Ok(()));
    let mut channels = BTreeMap::new();
    let mut count = 0;
    let mut last_flush = Instant::now();
    loop {
        match receiver.recv_timeout(config.flush_interval().saturating_sub(last_flush.elapsed())) {
            Ok(WriteRequest::Record(record)) => {
                let topic = record.payload.topic();
                let channel = match channels.get(&topic) {
                    Some(&id) => id,
                    None => {
                        let (name, schema) = record.payload.schema();
                        let schema_id =
                            writer.add_schema(name, "jsonschema", &serde_json::to_vec(&schema)?)?;
                        let metadata = BTreeMap::from([
                            ("publish_time_basis".into(), if matches!(record.payload, Payload::Diagnostic(_)) { "source_unix" } else { "recorder_receipt; robot monotonic timestamps are in the payload" }.into()),
                            ("nonfinite_floats".into(), "null".into()),
                        ]);
                        let id = writer.add_channel(schema_id, &topic, "json", &metadata)?;
                        channels.insert(topic, id);
                        id
                    }
                };
                let publish_time = match &record.payload {
                    Payload::Diagnostic(event) => event.unix_ns,
                    _ => record.received_ns,
                };
                writer.write_to_known_channel(
                    &MessageHeader {
                        channel_id: channel,
                        sequence: record.payload.sequence() as u32,
                        log_time: record.received_ns,
                        publish_time,
                    },
                    &serde_json::to_vec(&record.payload.value())?,
                )?;
                count += 1;
            }
            Ok(WriteRequest::Finish(stats)) => {
                writer.write_metadata(&Metadata {
                    name: "elbows.recording_stats".into(),
                    metadata: BTreeMap::from([
                        ("json".into(), serde_json::to_string(&stats)?),
                        ("written".into(), count.to_string()),
                    ]),
                })?;
                break;
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
        if last_flush.elapsed() >= config.flush_interval() {
            writer.flush()?;
            last_flush = Instant::now();
        }
    }
    writer.finish()?;
    let mut output = writer.into_inner();
    output.flush()?;
    output.get_ref().sync_all()?;
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;
    use rt_core::msgs::JointState;

    fn record() -> Record {
        Record {
            received_ns: 123,
            payload: Payload::State(Box::new(JointState::zeroed())),
        }
    }

    #[test]
    fn bounded_writer_reports_overflow_and_failure() {
        let (sender, receiver) = sync_channel(1);
        let writer = WriterThread {
            sender,
            thread: std::thread::spawn(|| Ok(0)),
        };
        assert!(writer.enqueue(record()).unwrap());
        assert!(!writer.enqueue(record()).unwrap());
        drop(receiver);
        assert!(writer.enqueue(record()).is_err());
        writer.finish(Stats::default()).unwrap();
    }

    #[test]
    fn file_creation_errors_are_reported() {
        let directory = std::env::temp_dir();
        assert!(WriterThread::start(&directory, &Config::default(), BTreeMap::new()).is_err());
        assert!(
            WriterThread::start(
                &directory.join("unused.mcap"),
                &Config {
                    writer_queue_capacity: 0,
                    ..Config::default()
                },
                BTreeMap::new()
            )
            .is_err()
        );
    }
}
