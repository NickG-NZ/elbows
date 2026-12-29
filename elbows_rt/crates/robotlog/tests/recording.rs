use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use bytemuck::Zeroable;
use robotlog::Recorder;
use robotlog::config::{Buffers, Compression, Config};
use rt_core::diagnostics::unix_ns;
use rt_core::msgs::{JointState, Plan, Status};
use rt_core::topics::{PLAN, STATE, STATUS};
use rt_node::{Link, Node, Severity};
use serde_json::json;

#[test]
fn records_buffered_data_and_late_diagnostic_nodes_with_schemas() {
    let robot = format!("recording_{}", std::process::id());
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("tcp/{}", listener.local_addr().unwrap());
    drop(listener);
    let node = Node::new(&robot, "recorder", Link::Local)
        .unwrap()
        .listen(std::slice::from_ref(&endpoint));
    let state_publisher = node.publisher(&STATE).unwrap();
    let plan_publisher = node.publisher(&PLAN).unwrap();
    let status_publisher = node.publisher(&STATUS).unwrap();
    let viewer = node.subscriber(&STATE, None).unwrap();
    let path = std::env::temp_dir().join(format!(
        "elbows-recording-{}-{}.mcap",
        std::process::id(),
        unix_ns()
    ));
    let mut recorder = Recorder::start(
        &node,
        &path,
        &Config::default(),
        BTreeMap::from([("test".into(), "synthetic".into())]),
    )
    .unwrap();
    for cycle in 1..=20 {
        let mut state = JointState {
            cycle,
            stamp_ns: cycle * 10_000_000,
            n_joints: 2,
            ..JointState::zeroed()
        };
        state.q_meas[0] = cycle as f32 / 100.0;
        state_publisher.publish(&state).unwrap();
    }
    for seq in 1..=5 {
        let plan = Plan {
            seq,
            n: 1,
            n_joints: 2,
            dt_ns: 20_000_000,
            ..Plan::zeroed()
        };
        plan_publisher.publish(&plan).unwrap();
    }
    status_publisher.publish(&Status::zeroed()).unwrap();
    assert_eq!(viewer.latest().unwrap().unwrap().cycle, 20);
    assert_eq!(recorder.poll().unwrap(), 26);

    // Publishers appear after recording starts; no manually enumerated node subscriptions.
    for name in ["policy", "vision"] {
        let source = if name == "vision" {
            Node::new(&robot, name, Link::Local)
                .unwrap()
                .local_endpoint(&endpoint)
        } else {
            Node::new(&robot, name, Link::Remote(endpoint.clone())).unwrap()
        };
        let before = recorder.stats().received;
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            source
                .log(
                    Severity::Warn,
                    "test.inference",
                    "Inference late",
                    json!({"duration_ms": 182, "retry": false})
                        .as_object()
                        .unwrap()
                        .clone(),
                )
                .unwrap();
            std::thread::sleep(Duration::from_millis(20));
            recorder.poll().unwrap();
            if recorder.stats().received > before {
                break;
            }
            assert!(Instant::now() < deadline, "diagnostics were not delivered");
        }
    }
    // Force shared-memory overflow without consuming; known cycle numbers expose the gap.
    for cycle in 21..=320 {
        state_publisher
            .publish(&JointState {
                cycle,
                ..JointState::zeroed()
            })
            .unwrap();
    }
    recorder.poll().unwrap();
    let (stats, written) = recorder.finish().unwrap();
    assert_eq!(stats.sequence_gaps.get("state"), Some(&44));
    assert!(stats.writer_dropped.is_empty());
    let bytes = std::fs::read(&path).unwrap();
    let messages: Vec<_> = mcap::MessageStream::new(&bytes)
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(messages.len() as u64, written);
    let mut states = Vec::new();
    let mut plans = Vec::new();
    let mut sources = BTreeMap::new();
    for message in &messages {
        assert_eq!(message.channel.message_encoding, "json");
        let schema = message.channel.schema.as_ref().unwrap();
        assert_eq!(schema.encoding, "jsonschema");
        let schema_json: serde_json::Value = serde_json::from_slice(&schema.data).unwrap();
        let value: serde_json::Value = serde_json::from_slice(&message.data).unwrap();
        for required in schema_json["required"].as_array().unwrap() {
            assert!(value.get(required.as_str().unwrap()).is_some());
        }
        match message.channel.topic.as_str() {
            "state" => states.push(value["cycle"].as_u64().unwrap()),
            "plan" => plans.push(value["seq"].as_u64().unwrap()),
            topic if topic.starts_with("diagnostics/") => {
                assert_eq!(value["fields"]["duration_ms"], 182);
                assert_eq!(message.publish_time, value["unix_ns"].as_u64().unwrap());
                sources.insert(value["node"].as_str().unwrap().to_owned(), true);
            }
            "status" => {}
            other => panic!("unexpected channel {other}"),
        }
    }
    assert_eq!(&states[..20], &(1..=20).collect::<Vec<_>>());
    assert_eq!(&states[20..], &(65..=320).collect::<Vec<_>>());
    assert_eq!(plans, [1, 2, 3, 4, 5]);
    assert_eq!(
        sources.keys().cloned().collect::<Vec<_>>(),
        ["policy", "vision"]
    );
    let summary = mcap::Summary::read(&bytes).unwrap().unwrap();
    assert!(!summary.chunk_indexes.is_empty());
    let metadata: BTreeMap<_, _> = summary
        .metadata_indexes
        .iter()
        .map(|index| {
            let data = mcap::read::metadata(&bytes, index).unwrap();
            (data.name, data.metadata)
        })
        .collect();
    assert_eq!(metadata["elbows.run"]["robot"], robot);
    assert_eq!(
        metadata["elbows.recording_stats"]["written"],
        written.to_string()
    );
    let previous = bytes;
    assert!(Recorder::start(&node, &path, &Config::default(), BTreeMap::new()).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), previous);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn configured_selection_buffer_and_compression_reach_the_file() {
    let robot = format!("recording_options_{}", std::process::id());
    let node = Node::new(&robot, "recorder", Link::Local).unwrap();
    let state_publisher = node.publisher(&STATE).unwrap();
    let plan_publisher = node.publisher(&PLAN).unwrap();
    let path = std::env::temp_dir().join(format!(
        "elbows-options-{}-{}.mcap",
        std::process::id(),
        unix_ns()
    ));
    let config = Config {
        topics: vec!["state".into()],
        diagnostics: false,
        buffers: Buffers {
            state: 2,
            ..Buffers::default()
        },
        writer_queue_capacity: 8,
        diagnostic_queue_capacity: 8,
        compression: Compression::None,
        chunk_size_bytes: 128,
        flush_interval_ms: 10,
        ..Config::default()
    };
    let mut recorder = Recorder::start(&node, &path, &config, BTreeMap::new()).unwrap();
    for cycle in 1..=5 {
        state_publisher
            .publish(&JointState {
                cycle,
                ..JointState::zeroed()
            })
            .unwrap();
    }
    plan_publisher.publish(&Plan::zeroed()).unwrap();
    assert_eq!(recorder.poll().unwrap(), 2);
    assert_eq!(recorder.finish().unwrap().1, 2);
    let bytes = std::fs::read(&path).unwrap();
    let messages: Vec<_> = mcap::MessageStream::new(&bytes)
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert!(
        messages
            .iter()
            .all(|message| message.channel.topic == "state")
    );
    assert_eq!(
        messages
            .iter()
            .map(|message| message.sequence)
            .collect::<Vec<_>>(),
        [4, 5]
    );
    let summary = mcap::Summary::read(&bytes).unwrap().unwrap();
    assert!(
        summary.chunk_indexes.len() >= 2,
        "small chunk size should split these messages"
    );
    assert!(
        summary
            .chunk_indexes
            .iter()
            .all(|chunk| chunk.compression.is_empty())
    );
    let index = summary
        .metadata_indexes
        .iter()
        .find(|index| index.name == "elbows.run")
        .unwrap();
    let metadata = mcap::read::metadata(&bytes, index).unwrap();
    let stored: serde_json::Value =
        serde_json::from_str(&metadata.metadata["recorder_config"]).unwrap();
    assert_eq!(stored["buffers"]["state"], 2);
    assert_eq!(stored["compression"], "none");
    assert_eq!(stored["diagnostics"], false);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn policy_prediction_records_fixed_arrays_and_dry_run_plan_without_command_publication() {
    use rt_core::{policy_prediction::PolicyPrediction, topics::POLICY_PREDICTION};
    let node = Node::new(
        &format!("prediction_recording_{}", std::process::id()),
        "policy",
        Link::Local,
    )
    .unwrap();
    let path = std::env::temp_dir().join(format!("policy-prediction-{}.mcap", unix_ns()));
    let commands = node.subscriber(&PLAN, None).unwrap();
    let publisher = node.publisher(&POLICY_PREDICTION).unwrap();
    let config = Config {
        topics: vec!["policy_prediction".into()],
        diagnostics: false,
        buffers: Buffers {
            policy_prediction: 2,
            ..Buffers::default()
        },
        ..Config::default()
    };
    let mut recorder = Recorder::start(&node, &path, &config, BTreeMap::new()).unwrap();
    for seq in 1..=3 {
        let mut p = PolicyPrediction {
            run_id: 1,
            seq,
            n: 2,
            n_model_joints: 1,
            n_robot_joints: 1,
            dt_ns: 5,
            outcome: 3,
            ..PolicyPrediction::zeroed()
        };
        p.actions[0][0] = 0.5;
        p.actions[1][0] = 0.75;
        p.plan.seq = 99;
        p.plan.n = 2;
        p.plan.n_joints = 1;
        publisher.publish(&p).unwrap();
    }
    assert_eq!(recorder.poll().unwrap(), 2);
    let (_, written) = recorder.finish().unwrap();
    assert_eq!(written, 2);
    assert!(commands.latest().unwrap().is_none());
    let bytes = std::fs::read(&path).unwrap();
    let mut sequences = Vec::new();
    for message in mcap::MessageStream::new(&bytes).unwrap() {
        let message = message.unwrap();
        assert_eq!(message.channel.topic, "policy_prediction");
        assert_eq!(
            message.channel.schema.as_ref().unwrap().name,
            "elbows.PolicyPrediction/2"
        );
        let value: serde_json::Value = serde_json::from_slice(&message.data).unwrap();
        assert_eq!(value["actions"][0][0], 0.5);
        assert_eq!(value["actions"][1][0], 0.75);
        assert_eq!(value["plan"]["seq"], 99);
        assert_eq!(value["n"], 2);
        assert_eq!(message.publish_time, message.log_time);
        sequences.push(value["seq"].as_u64().unwrap());
    }
    assert_eq!(sequences, [2, 3]);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn records_every_turn_of_the_selected_lidars_only() {
    use rt_core::msgs::LaserScan;
    use rt_core::topics;
    let node = Node::new(
        &format!("scan_recording_{}", std::process::id()),
        "lidars",
        Link::Local,
    )
    .unwrap();
    let path = std::env::temp_dir().join(format!("scan-recording-{}.mcap", unix_ns()));
    let front = node.publisher(&topics::scan("front")).unwrap();
    let rear = node.publisher(&topics::scan("rear")).unwrap();
    let config = Config {
        topics: Vec::new(),
        diagnostics: false,
        lidars: vec!["front".into()],
        ..Config::default()
    };
    let mut recorder = Recorder::start(&node, &path, &config, BTreeMap::new()).unwrap();
    for seq in 1..=5 {
        let mut scan = LaserScan {
            seq,
            n: 2,
            duration_ns: 100,
            speed_rad_s: -6.0,
            ..LaserScan::zeroed()
        };
        scan.angle[..2].copy_from_slice(&[0.5, 0.25]);
        scan.range[..2].copy_from_slice(&[1.5, f32::NAN]);
        scan.intensity[..2].copy_from_slice(&[200.0, 0.0]);
        front.publish(&scan).unwrap();
        rear.publish(&scan).unwrap();
    }
    assert_eq!(recorder.poll().unwrap(), 5);
    let (stats, written) = recorder.finish().unwrap();
    assert_eq!(written, 5);
    assert!(stats.sequence_gaps.is_empty());
    let bytes = std::fs::read(&path).unwrap();
    let mut sequences = Vec::new();
    for message in mcap::MessageStream::new(&bytes).unwrap() {
        let message = message.unwrap();
        assert_eq!(message.channel.topic, "scan/front");
        assert_eq!(
            message.channel.schema.as_ref().unwrap().name,
            "elbows.recording.LaserScan/1"
        );
        let value: serde_json::Value = serde_json::from_slice(&message.data).unwrap();
        assert_eq!(value["angle"], json!([0.5, 0.25]));
        assert_eq!(value["range"], json!([1.5, null]));
        assert_eq!(value["intensity"], json!([200.0, 0.0]));
        assert_eq!(value["speed_rad_s"], -6.0);
        sequences.push(value["seq"].as_u64().unwrap());
    }
    assert_eq!(sequences, [1, 2, 3, 4, 5]);
    std::fs::remove_file(path).unwrap();
}
