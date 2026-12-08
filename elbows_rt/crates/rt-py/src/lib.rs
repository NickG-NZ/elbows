//! Python bindings for `rt-node`: Python processes take part in a robot's messaging through the
//! same `Node` as Rust ones, with the same topics, messages and services. Built by maturin as
//! `elbows_rt._rt` (see `elbows_rt/python/`).
//!
//! ```python
//! from elbows_rt import Node, Plan
//!
//! node = Node("so101", "policy")                       # on the robot's host: shared memory
//! node = Node("so101", "policy", remote="tcp/10.0.0.5:7447")  # another machine: Zenoh via robotd
//! states = node.subscriber("state")
//! plans = node.publisher("plan")
//! state = states.latest()                              # JointState or None
//! state = states.wait(0.5)                             # sleeps until one arrives; None after 0.5 s
//! node.subscribe("state", on_state)                    # or callbacks: on_state(JointState)
//! node.spin()                                          # runs them until Ctrl-C or one raises
//! plans.publish(Plan(seq, t0_ns=state.stamp_ns, obs_stamp_ns=state.stamp_ns, dt_ns=20_000_000,
//!                    waypoints=waypoints))             # [n, joints] array, rad
//! node.call("enable")                                  # robotd's reply, as a dict
//! ```
//!
//! Topics are picked by name; each name has one message type, as in `rt_core::topics`. Ports are
//! bound to the thread that made them (iceoryx2 ports aren't `Send`).

use std::cell::RefCell;
use std::rc::Rc;
use std::time::{Duration, Instant};

use bytemuck::Zeroable;
use numpy::{
    AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayLike2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use rt_core::Message;
use rt_core::msgs::{self, MAX_JOINTS, MAX_WAYPOINTS, Mode};
use rt_core::services::{COMMANDS, DESCRIBE};
use rt_core::topics::{PLAN, POLICY_PREDICTION, STATE};
mod policy_prediction;
use policy_prediction::{PolicyPredictionPublisher, PolicyPredictionSubscriber};
use rt_node::{Link, NodeError, SPIN_PERIOD};

fn runtime_error(error: NodeError) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

/// How often a waiting subscriber takes the GIL back to check for Ctrl-C.
const SIGNAL_CHECK: Duration = Duration::from_millis(100);

/// `subscriber.wait(timeout)` without holding the GIL, so other Python threads run meanwhile, and
/// interruptible by Ctrl-C.
fn wait_without_gil<T: Message>(
    py: Python<'_>,
    subscriber: &rt_node::Subscriber<T>,
    timeout_s: f64,
) -> PyResult<Option<T>> {
    let timeout = Duration::try_from_secs_f64(timeout_s)
        .map_err(|e| PyValueError::new_err(format!("timeout {timeout_s}: {e}")))?;
    let deadline = Instant::now() + timeout;
    loop {
        let slice = deadline
            .saturating_duration_since(Instant::now())
            .min(SIGNAL_CHECK);
        let on_this_thread = OnThisThread(subscriber);
        let got = py
            .detach(move || on_this_thread.wait(slice))
            .map_err(runtime_error)?;
        if got.is_some() {
            return Ok(got);
        }
        py.check_signals()?;
        if Instant::now() >= deadline {
            return Ok(None);
        }
    }
}

/// A subscriber borrowed into `Python::detach`, which wants its closure `Send`.
struct OnThisThread<'a, T: Message>(&'a rt_node::Subscriber<T>);

// SAFETY: `detach` runs the closure synchronously on the calling thread, so the subscriber (whose
// iceoryx2 ports aren't `Send`) is only ever used on the thread that owns it.
unsafe impl<T: Message> Send for OnThisThread<'_, T> {}

impl<T: Message> OnThisThread<'_, T> {
    fn wait(self, timeout: Duration) -> Result<Option<T>, NodeError> {
        self.0.wait(timeout)
    }
}

/// The first exception a Python callback raised during a spin, re-raised by the spin.
type CallbackError = Rc<RefCell<Option<PyErr>>>;

/// A Rust callback that wraps each message for Python (`wrap`) and calls `callback` with it. After
/// one raises, the rest of that spin's messages are dropped, so the exception surfaces promptly.
fn python_callback<T, W>(
    callback: Py<PyAny>,
    error: CallbackError,
    wrap: impl Fn(T) -> W + 'static,
) -> impl FnMut(T) + 'static
where
    T: Message,
    W: pyo3::PyClass + Into<pyo3::PyClassInitializer<W>>,
{
    move |message| {
        if error.borrow().is_some() {
            return;
        }
        // Callbacks run inside `spin_once`, which holds the GIL: attaching just gets its token.
        let result = Python::attach(|py| {
            let message = Py::new(py, wrap(message))?;
            callback.call1(py, (message,)).map(drop)
        });
        if let Err(raised) = result {
            *error.borrow_mut() = Some(raised);
        }
    }
}

/// One participant in a robot's messaging: publishes and subscribes to topics and calls services.
#[pyclass(unsendable, module = "elbows_rt")]
struct Node {
    inner: rt_node::Node,
    callback_error: CallbackError,
}

#[pymethods]
impl Node {
    /// A node named `name` on robot `robot`. Without `remote` it is on the robot's host (topics in
    /// shared memory); with `remote` (a Zenoh endpoint such as `tcp/10.0.0.5:7447`) it reaches
    /// the robot through robotd over the network.
    #[new]
    #[pyo3(signature = (robot, name, remote = None))]
    fn new(robot: &str, name: &str, remote: Option<String>) -> PyResult<Self> {
        let link = remote.map_or(Link::Local, Link::Remote);
        let inner = rt_node::Node::new(robot, name, link).map_err(runtime_error)?;
        Ok(Self {
            inner,
            callback_error: CallbackError::default(),
        })
    }

    #[getter]
    fn robot(&self) -> &str {
        self.inner.robot()
    }

    #[getter]
    fn name(&self) -> &str {
        self.inner.name()
    }

    /// Publish a structured diagnostic through this node. Non-RT; fields must be JSON-compatible.
    #[pyo3(signature = (severity, message, *, target = "", fields = None))]
    fn log(
        &self,
        py: Python<'_>,
        severity: &str,
        message: &str,
        target: &str,
        fields: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let severity = severity
            .parse::<rt_node::Severity>()
            .map_err(PyValueError::new_err)?;
        let fields = if let Some(fields) = fields {
            let json = py
                .import("json")?
                .call_method1("dumps", (fields,))?
                .extract::<String>()?;
            serde_json::from_str::<serde_json::Map<String, serde_json::Value>>(&json)
                .map_err(|e| PyValueError::new_err(format!("fields must be a JSON object: {e}")))?
        } else {
            serde_json::Map::new()
        };
        self.inner
            .log(severity, target, message, fields)
            .map_err(runtime_error)
    }

    /// Publish `topic` ("plan"). A topic has one publisher: this fails if another holds it.
    fn publisher(&self, py: Python<'_>, topic: &str) -> PyResult<Py<PyAny>> {
        match topic {
            "policy_prediction" => Ok(Py::new(
                py,
                PolicyPredictionPublisher {
                    inner: self
                        .inner
                        .publisher(&POLICY_PREDICTION)
                        .map_err(runtime_error)?,
                },
            )?
            .into_any()),
            "plan" => {
                let inner = self.inner.publisher(&PLAN).map_err(runtime_error)?;
                Ok(Py::new(py, PlanPublisher { inner })?.into_any())
            }
            other => Err(PyValueError::new_err(format!(
                "no Python publisher for topic {other:?} (have: \"plan\")"
            ))),
        }
    }

    /// Subscribe to `topic` ("state", "plan", or local-only "camera/<device>").
    /// With `max_buffer`, `wait()` returns queued samples in order; `latest()` still skips to newest.
    #[pyo3(signature = (topic, *, max_buffer = None))]
    fn subscriber(
        &self,
        py: Python<'_>,
        topic: &str,
        max_buffer: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        match topic {
            "policy_prediction" => Ok(Py::new(
                py,
                PolicyPredictionSubscriber {
                    inner: self
                        .inner
                        .subscriber(&POLICY_PREDICTION, max_buffer)
                        .map_err(runtime_error)?,
                },
            )?
            .into_any()),
            "state" => {
                let inner = self
                    .inner
                    .subscriber(&STATE, max_buffer)
                    .map_err(runtime_error)?;
                Ok(Py::new(py, StateSubscriber { inner })?.into_any())
            }
            "plan" => {
                let inner = self
                    .inner
                    .subscriber(&PLAN, max_buffer)
                    .map_err(runtime_error)?;
                Ok(Py::new(py, PlanSubscriber { inner })?.into_any())
            }
            camera if camera.starts_with("camera/") => {
                let device = &camera["camera/".len()..];
                if device.is_empty() || device.contains('/') {
                    return Err(PyValueError::new_err("expected camera/<device>"));
                }
                if !matches!(self.inner.link(), Link::Local) {
                    return Err(PyValueError::new_err("camera topics are local-only"));
                }
                let inner = self
                    .inner
                    .subscriber(&rt_core::topics::camera(device), max_buffer)
                    .map_err(runtime_error)?;
                Ok(Py::new(py, ImageSubscriber { inner })?.into_any())
            }
            other => Err(PyValueError::new_err(format!(
                "no Python subscriber for topic {other:?} (have: \"state\", \"plan\", \"camera/<device>\")"
            ))),
        }
    }

    /// Call `callback` with each new message on `topic` ("state" or "plan") while the node spins
    /// (`spin`, `spin_once`): the newest, since both are latest-value topics. Callbacks run one at a
    /// time on the spinning thread; one that raises stops the spin with its exception.
    fn subscribe(&self, py: Python<'_>, topic: &str, callback: Py<PyAny>) -> PyResult<()> {
        if !callback.bind(py).is_callable() {
            return Err(PyTypeError::new_err("callback must be callable"));
        }
        let error = Rc::clone(&self.callback_error);
        match topic {
            "state" => {
                let deliver = python_callback(callback, error, |inner| JointState { inner });
                self.inner.subscribe(&STATE, deliver)
            }
            "plan" => {
                let deliver = python_callback(callback, error, |plan| Plan {
                    inner: Box::new(plan),
                });
                self.inner.subscribe(&PLAN, deliver)
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "no Python subscriber for topic {other:?} (have: \"state\", \"plan\")"
                )));
            }
        }
        .map_err(runtime_error)
    }

    /// Run the callbacks of every subscription with something new, without waiting. How many
    /// messages were handled. For callers with their own loop.
    fn spin_once(&self) -> PyResult<usize> {
        let handled = self.inner.spin_once().map_err(runtime_error)?;
        match self.callback_error.borrow_mut().take() {
            Some(raised) => Err(raised),
            None => Ok(handled),
        }
    }

    /// Run callbacks until Ctrl-C or a callback raises. Between checks it sleeps without holding
    /// the GIL, so other Python threads run meanwhile.
    fn spin(&self, py: Python<'_>) -> PyResult<()> {
        loop {
            if self.spin_once()? == 0 {
                py.detach(|| std::thread::sleep(SPIN_PERIOD));
            }
            py.check_signals()?;
        }
    }

    /// Call robotd's service `service` ("status", "enable", "hold", "stop" or "describe") and
    /// return its reply as a dict. Commands that were refused come back with `ok` false.
    fn call<'py>(&self, py: Python<'py>, service: &str) -> PyResult<Bound<'py, PyAny>> {
        let reply = if service == DESCRIBE.name {
            let description = self.inner.call(&DESCRIBE, &()).map_err(runtime_error)?;
            serde_json::to_string(&description)
        } else {
            let command = COMMANDS
                .iter()
                .find(|command| command.name == service)
                .ok_or_else(|| PyValueError::new_err(format!("no service {service:?}")))?;
            let reply = self.inner.call(command, &()).map_err(runtime_error)?;
            serde_json::to_string(&reply)
        };
        let json = reply.map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        py.import("json")?.call_method1("loads", (json,))
    }

    fn __repr__(&self) -> String {
        format!("Node({:?}, {:?})", self.inner.robot(), self.inner.name())
    }
}

/// The robot's state, every RT cycle: measured and commanded joint positions, mode, plan progress.
#[pyclass(frozen, module = "elbows_rt")]
struct JointState {
    inner: msgs::JointState,
}

impl JointState {
    fn joints<'py>(&self, py: Python<'py>, values: &msgs::Joints) -> Bound<'py, PyArray1<f32>> {
        let n = (self.inner.n_joints as usize).min(MAX_JOINTS);
        PyArray1::from_slice(py, &values[..n])
    }
}

#[pymethods]
impl JointState {
    /// The robot's `CLOCK_MONOTONIC` time of the cycle; plans echo it as `obs_stamp_ns`.
    #[getter]
    fn stamp_ns(&self) -> u64 {
        self.inner.stamp_ns
    }

    #[getter]
    fn cycle(&self) -> u64 {
        self.inner.cycle
    }

    /// `seq` of the plan being followed, 0 if none.
    #[getter]
    fn plan_seq(&self) -> u64 {
        self.inner.plan_seq
    }

    /// "disabled", "hold", "running" or "fault".
    #[getter]
    fn mode(&self) -> &'static str {
        Mode::from_u32(self.inner.mode).map_or("unknown", Mode::name)
    }

    #[getter]
    fn plans_rejected(&self) -> u32 {
        self.inner.plans_rejected
    }

    #[getter]
    fn n_joints(&self) -> u32 {
        self.inner.n_joints
    }

    /// Commanded positions (rad), one per joint.
    #[getter]
    fn q_cmd<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.joints(py, &self.inner.q_cmd)
    }

    /// Desired state used by tracking supervision (rad).
    #[getter]
    fn q_ref<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.joints(py, &self.inner.q_ref)
    }

    /// Measured positions (rad), one per joint.
    #[getter]
    fn q_meas<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.joints(py, &self.inner.q_meas)
    }

    /// Joint velocities (rad/s), one per joint: measured by the device where it can, else
    /// estimated by robotd.
    #[getter]
    fn qd_meas<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.joints(py, &self.inner.qd_meas)
    }

    fn __repr__(&self) -> String {
        format!(
            "JointState(stamp_ns={}, mode={:?}, plan_seq={}, n_joints={})",
            self.inner.stamp_ns,
            self.mode(),
            self.inner.plan_seq,
            self.inner.n_joints
        )
    }
}

/// A timed chunk of joint position targets: waypoint k applies at `t0_ns + k * dt_ns` on the
/// robot's clock (see `docs/realtime-control.md`).
#[pyclass(frozen, module = "elbows_rt")]
struct Plan {
    inner: Box<msgs::Plan>,
}

#[pymethods]
impl Plan {
    /// `waypoints` is [n, joints] positions (rad) in the robot's joint order, n from 1 to
    /// MAX_WAYPOINTS; its width sets `n_joints`.
    #[new]
    #[pyo3(signature = (seq, t0_ns, obs_stamp_ns, dt_ns, waypoints, *, state_targets=None))]
    fn new(
        seq: u64,
        t0_ns: u64,
        obs_stamp_ns: u64,
        dt_ns: u32,
        waypoints: PyArrayLike2<'_, f32, AllowTypeChange>,
        state_targets: Option<PyArrayLike2<'_, f32, AllowTypeChange>>,
    ) -> PyResult<Self> {
        let n = waypoints.shape()[0];
        let joints = waypoints.shape()[1];
        if !(1..=MAX_WAYPOINTS).contains(&n) || joints == 0 || joints > MAX_JOINTS {
            return Err(PyValueError::new_err(format!(
                "waypoints must be [1..={MAX_WAYPOINTS}, 1..={MAX_JOINTS}], got [{n}, {joints}]"
            )));
        }
        let mut plan = Box::new(msgs::Plan::zeroed());
        plan.seq = seq;
        plan.t0_ns = t0_ns;
        plan.obs_stamp_ns = obs_stamp_ns;
        plan.dt_ns = dt_ns;
        plan.n = n as u32;
        plan.n_joints = joints as u32;
        let values = waypoints.as_array();
        for (k, row) in values.rows().into_iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                plan.q[k][j] = *value;
            }
        }
        if let Some(reference) = state_targets {
            if reference.shape() != waypoints.shape() {
                return Err(PyValueError::new_err(
                    "state_targets must have the same shape as waypoints",
                ));
            }
            plan.has_reference = 1;
            for (k, row) in reference.as_array().rows().into_iter().enumerate() {
                for (j, value) in row.iter().enumerate() {
                    plan.q_ref[k][j] = *value;
                }
            }
        }
        Ok(Self { inner: plan })
    }

    #[getter]
    fn seq(&self) -> u64 {
        self.inner.seq
    }

    #[getter]
    fn t0_ns(&self) -> u64 {
        self.inner.t0_ns
    }

    #[getter]
    fn obs_stamp_ns(&self) -> u64 {
        self.inner.obs_stamp_ns
    }

    #[getter]
    fn dt_ns(&self) -> u32 {
        self.inner.dt_ns
    }

    /// [n, n_joints] positions (rad).
    #[getter]
    fn waypoints<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        self.array(py, self.inner.waypoints())
    }

    #[getter]
    fn state_targets<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f32>>>> {
        self.inner
            .reference_waypoints()
            .map(|rows| self.array(py, rows))
            .transpose()
    }

    fn __repr__(&self) -> String {
        format!(
            "Plan(seq={}, t0_ns={}, n={}, n_joints={})",
            self.inner.seq, self.inner.t0_ns, self.inner.n, self.inner.n_joints
        )
    }
}

impl Plan {
    fn array<'py>(
        &self,
        py: Python<'py>,
        points: &[msgs::Joints],
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let joints = (self.inner.n_joints as usize).min(MAX_JOINTS);
        let rows: Vec<_> = points.iter().map(|q| q[..joints].to_vec()).collect();
        PyArray2::from_vec2(py, &rows).map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

#[pyclass(unsendable, module = "elbows_rt")]
struct PlanPublisher {
    inner: rt_node::Publisher<msgs::Plan>,
}

#[pymethods]
impl PlanPublisher {
    fn publish(&self, plan: &Plan) -> PyResult<()> {
        self.inner.publish(&plan.inner).map_err(runtime_error)
    }
}

#[pyclass(unsendable, module = "elbows_rt")]
struct PlanSubscriber {
    inner: rt_node::Subscriber<msgs::Plan>,
}

#[pymethods]
impl PlanSubscriber {
    /// The newest plan, or None if none arrived.
    fn latest(&self) -> PyResult<Option<Plan>> {
        let plan = self.inner.latest().map_err(runtime_error)?;
        Ok(plan.map(|plan| Plan {
            inner: Box::new(plan),
        }))
    }

    /// Wait for the next unread plan: newest by default, oldest with an explicit buffer capacity.
    /// None on timeout. Releases the GIL while sleeping; Ctrl-C interrupts it.
    fn wait(&self, py: Python<'_>, timeout: f64) -> PyResult<Option<Plan>> {
        let plan = wait_without_gil(py, &self.inner, timeout)?;
        Ok(plan.map(|plan| Plan {
            inner: Box::new(plan),
        }))
    }
}

#[pyclass(unsendable, module = "elbows_rt")]
struct StateSubscriber {
    inner: rt_node::Subscriber<msgs::JointState>,
}

#[pymethods]
impl StateSubscriber {
    /// The newest state, or None if none arrived.
    fn latest(&self) -> PyResult<Option<JointState>> {
        let state = self.inner.latest().map_err(runtime_error)?;
        Ok(state.map(|inner| JointState { inner }))
    }

    /// Wait for the next unread state: newest by default, oldest with an explicit buffer capacity.
    /// None on timeout. Releases the GIL while sleeping; Ctrl-C interrupts it.
    fn wait(&self, py: Python<'_>, timeout: f64) -> PyResult<Option<JointState>> {
        let state = wait_without_gil(py, &self.inner, timeout)?;
        Ok(state.map(|inner| JointState { inner }))
    }
}

/// An owned RGB copy: no shared-memory sample survives into Python.
#[pyclass(frozen, module = "elbows_rt")]
struct ImageFrame {
    #[pyo3(get)]
    stamp_ns: u64,
    #[pyo3(get)]
    seq: u64,
    rgb: numpy::ndarray::Array3<u8>,
}

impl ImageFrame {
    fn from_image(image: &msgs::Image) -> PyResult<Self> {
        let shape = (image.height as usize, image.width as usize, 3);
        let expected = shape.0.checked_mul(shape.1).and_then(|n| n.checked_mul(3));
        if image.format != msgs::PixelFormat::Rgb8 as u32
            || shape.0 == 0
            || shape.1 == 0
            || expected != Some(image.len as usize)
            || image.len as usize > msgs::MAX_IMAGE_BYTES
        {
            return Err(PyValueError::new_err("invalid RGB8 camera frame"));
        }
        let rgb = numpy::ndarray::Array3::from_shape_vec(shape, image.pixels().to_vec())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            stamp_ns: image.stamp_ns,
            seq: image.seq,
            rgb,
        })
    }
}

#[pymethods]
impl ImageFrame {
    /// HWC RGB uint8 pixels, copied independently of the shared-memory publisher.
    #[getter]
    fn rgb<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<u8>> {
        self.rgb.clone().into_pyarray(py)
    }
}

#[pyclass(unsendable, module = "elbows_rt")]
struct ImageSubscriber {
    inner: rt_node::Subscriber<msgs::Image>,
}

#[pymethods]
impl ImageSubscriber {
    fn latest(&self) -> PyResult<Option<ImageFrame>> {
        self.inner
            .latest_with(ImageFrame::from_image)
            .map_err(runtime_error)?
            .transpose()
    }
}

#[pymodule]
fn _rt(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Node>()?;
    module.add_class::<PolicyPredictionPublisher>()?;
    module.add_class::<PolicyPredictionSubscriber>()?;
    module.add_class::<ImageFrame>()?;
    module.add_class::<ImageSubscriber>()?;
    module.add_class::<JointState>()?;
    module.add_class::<Plan>()?;
    module.add_class::<PlanPublisher>()?;
    module.add_class::<PlanSubscriber>()?;
    module.add_class::<StateSubscriber>()?;
    module.add("MAX_JOINTS", MAX_JOINTS)?;
    module.add("MAX_WAYPOINTS", MAX_WAYPOINTS)?;
    module.add("DEFAULT_ENDPOINT", rt_node::DEFAULT_ENDPOINT)?;
    Ok(())
}

#[cfg(test)]
mod image_tests {
    use super::*;

    #[test]
    fn camera_frame_owns_pixels_after_publisher_drops() {
        let robot = format!("py-image-{}", std::process::id());
        let node = rt_node::Node::new(&robot, "test", Link::Local).unwrap();
        let topic = rt_core::topics::camera("wrist");
        let publisher = node.publisher(&topic).unwrap();
        let subscriber = node.subscriber(&topic, None).unwrap();
        publisher
            .publish_with(|image| {
                image.stamp_ns = 123;
                image.seq = 7;
                image.width = 2;
                image.height = 1;
                image.format = msgs::PixelFormat::Rgb8 as u32;
                image.len = 6;
                image.data[..6].copy_from_slice(&[1, 2, 3, 4, 5, 6]);
            })
            .unwrap();
        let frame = subscriber
            .latest_with(ImageFrame::from_image)
            .unwrap()
            .unwrap()
            .unwrap();
        drop(publisher);
        assert_eq!(frame.stamp_ns, 123);
        assert_eq!(frame.seq, 7);
        assert_eq!(frame.rgb.shape(), &[1, 2, 3]);
        assert_eq!(frame.rgb.as_slice().unwrap(), &[1, 2, 3, 4, 5, 6]);
        assert!(subscriber.latest_with(|_| ()).unwrap().is_none());
    }

    #[test]
    fn malformed_camera_metadata_is_rejected() {
        let mut image: Box<msgs::Image> = bytemuck::zeroed_box();
        image.width = u32::MAX;
        image.height = u32::MAX;
        assert!(ImageFrame::from_image(&image).is_err());
        image.width = 1;
        image.height = 1;
        image.format = msgs::PixelFormat::Rgb8 as u32;
        image.len = 2;
        assert!(ImageFrame::from_image(&image).is_err());
    }
}
