//! Python adapters for the bounded policy prediction topic.
use crate::{runtime_error, wait_without_gil};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rt_core::msgs::{Joints, MAX_JOINTS, MAX_WAYPOINTS};
use rt_core::policy_prediction::{MAX_PREDICTION_CAMERAS, PolicyPrediction};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
struct Input {
    run_id: u64,
    prediction_seq: u64,
    obs_stamp_ns: u64,
    received_ns: u64,
    dt_ns: u32,
    actions: Vec<Vec<f32>>,
    context: Context,
}
#[derive(Deserialize)]
struct Context {
    state_stamp_ns: u64,
    q_meas: Vec<f32>,
    q_cmd: Vec<f32>,
    camera_stamps: BTreeMap<String, u64>,
    outcome: String,
    robot_targets: Option<Vec<Vec<f32>>>,
    plan: Option<PlanInput>,
}
#[derive(Deserialize)]
struct PlanInput {
    seq: u64,
    t0_ns: u64,
    obs_stamp_ns: u64,
    dt_ns: u32,
    waypoints: Vec<Vec<f32>>,
    state_targets: Option<Vec<Vec<f32>>>,
}
fn chunk(rows: &[Vec<f32>], out: &mut [Joints; MAX_WAYPOINTS]) -> PyResult<usize> {
    if rows.is_empty() || rows.len() > MAX_WAYPOINTS {
        return Err(PyValueError::new_err(
            "prediction length exceeds fixed capacity or is empty",
        ));
    }
    let width = rows[0].len();
    if width == 0
        || width > MAX_JOINTS
        || rows
            .iter()
            .any(|r| r.len() != width || r.iter().any(|v| !v.is_finite()))
    {
        return Err(PyValueError::new_err(
            "expected finite rectangular actions within MAX_JOINTS",
        ));
    }
    for (target, row) in out.iter_mut().zip(rows) {
        target[..width].copy_from_slice(row);
    }
    Ok(width)
}
fn decode(py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Box<PolicyPrediction>> {
    let json = py
        .import("json")?
        .call_method1("dumps", (value,))?
        .extract::<String>()?;
    let input: Input =
        serde_json::from_str(&json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    if input.prediction_seq == 0 || input.dt_ns == 0 || input.run_id == 0 {
        return Err(PyValueError::new_err(
            "run_id, sequence and dt must be positive",
        ));
    }
    let c = input.context;
    let mut out: Box<PolicyPrediction> = bytemuck::zeroed_box();
    out.run_id = input.run_id;
    out.seq = input.prediction_seq;
    out.obs_stamp_ns = input.obs_stamp_ns;
    out.received_ns = input.received_ns;
    out.state_stamp_ns = c.state_stamp_ns;
    out.dt_ns = input.dt_ns;
    out.n_model_joints = chunk(&input.actions, &mut out.actions)? as u32;
    out.n = input.actions.len() as u32;
    let nj = c.q_meas.len();
    if nj == 0
        || nj > MAX_JOINTS
        || c.q_cmd.len() != nj
        || c.q_meas.iter().chain(&c.q_cmd).any(|v| !v.is_finite())
    {
        return Err(PyValueError::new_err("invalid observation joint arrays"));
    }
    out.n_robot_joints = nj as u32;
    out.q_meas[..nj].copy_from_slice(&c.q_meas);
    out.q_cmd[..nj].copy_from_slice(&c.q_cmd);
    if c.camera_stamps.len() > MAX_PREDICTION_CAMERAS {
        return Err(PyValueError::new_err("too many prediction cameras"));
    }
    out.n_cameras = c.camera_stamps.len() as u32;
    for (slot, stamp) in out.camera_stamps.iter_mut().zip(c.camera_stamps.values()) {
        *slot = *stamp;
    }
    out.outcome = match c.outcome.as_str() {
        "invalid" => 0,
        "stale" => 1,
        "chunk_elapsed" => 2,
        "dry_run" => 3,
        "published" => 4,
        _ => return Err(PyValueError::new_err("unknown prediction outcome")),
    };
    if let Some(targets) = c.robot_targets
        && (targets.len() != input.actions.len() || chunk(&targets, &mut out.targets)? != nj)
    {
        return Err(PyValueError::new_err("mapped target shape mismatch"));
    }
    if let Some(plan) = c.plan {
        if chunk(&plan.waypoints, &mut out.plan.q)? != nj || plan.dt_ns == 0 {
            return Err(PyValueError::new_err("invalid prediction plan"));
        }
        if let Some(reference) = plan.state_targets {
            if reference.len() != plan.waypoints.len()
                || chunk(&reference, &mut out.plan.q_ref)? != nj
            {
                return Err(PyValueError::new_err("invalid prediction state targets"));
            }
            out.plan.has_reference = 1;
        }
        out.plan.seq = plan.seq;
        out.plan.t0_ns = plan.t0_ns;
        out.plan.obs_stamp_ns = plan.obs_stamp_ns;
        out.plan.dt_ns = plan.dt_ns;
        out.plan.n = plan.waypoints.len() as u32;
        out.plan.n_joints = nj as u32;
    }
    Ok(out)
}
fn encode(py: Python<'_>, value: PolicyPrediction) -> PyResult<Py<PyAny>> {
    Ok(py
        .import("json")?
        .call_method1("loads", (value.value().to_string(),))?
        .unbind())
}

#[pyclass(unsendable, module = "elbows_rt")]
pub struct PolicyPredictionPublisher {
    pub inner: rt_node::Publisher<PolicyPrediction>,
}
#[pymethods]
impl PolicyPredictionPublisher {
    fn publish(&self, py: Python<'_>, prediction: &Bound<'_, PyAny>) -> PyResult<()> {
        self.inner
            .publish(&*decode(py, prediction)?)
            .map_err(runtime_error)
    }
}
#[pyclass(unsendable, module = "elbows_rt")]
pub struct PolicyPredictionSubscriber {
    pub inner: rt_node::Subscriber<PolicyPrediction>,
}
#[pymethods]
impl PolicyPredictionSubscriber {
    fn latest(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.inner
            .latest()
            .map_err(runtime_error)?
            .map(|v| encode(py, v))
            .transpose()
    }
    fn wait(&self, py: Python<'_>, timeout: f64) -> PyResult<Option<Py<PyAny>>> {
        wait_without_gil(py, &self.inner, timeout)?
            .map(|v| encode(py, v))
            .transpose()
    }
    fn drain(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        let mut items = Vec::new();
        self.inner.drain(|v| items.push(v)).map_err(runtime_error)?;
        items.into_iter().map(|v| encode(py, v)).collect()
    }
}
