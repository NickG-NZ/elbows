//! Bounded policy outputs. Arrays use the same compiled capacities as command plans.
use crate::msgs::{Joints, MAX_JOINTS, MAX_WAYPOINTS, Plan};
use bytemuck::{Pod, Zeroable};
use iceoryx2_bb_derive_macros::ZeroCopySend;
use iceoryx2_bb_elementary_traits::zero_copy_send::ZeroCopySend;
use serde_json::{Value, json};

pub const MAX_PREDICTION_CAMERAS: usize = 8;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, ZeroCopySend)]
#[type_name("elbows.PolicyPrediction/2")]
pub struct PolicyPrediction {
    pub run_id: u64,
    pub seq: u64,
    pub obs_stamp_ns: u64,
    pub received_ns: u64,
    pub state_stamp_ns: u64,
    pub dt_ns: u32,
    pub n: u32,
    pub n_model_joints: u32,
    pub n_robot_joints: u32,
    pub n_cameras: u32,
    /// 0 invalid, 1 stale, 2 elapsed, 3 dry-run, 4 published.
    pub outcome: u32,
    pub camera_stamps: [u64; MAX_PREDICTION_CAMERAS],
    pub q_meas: Joints,
    pub q_cmd: Joints,
    /// Model coordinates and order (declared in the policy's configuration diagnostic).
    pub actions: [Joints; MAX_WAYPOINTS],
    /// Robot coordinates/order, before elapsed-step removal and motion limiting.
    pub targets: [Joints; MAX_WAYPOINTS],
    /// n == 0 when no plan was constructed. Dry runs never publish this on `plan`.
    pub plan: Plan,
}

impl PolicyPrediction {
    pub fn value(&self) -> Value {
        json!({"run_id":self.run_id, "seq":self.seq, "obs_stamp_ns":self.obs_stamp_ns,
            "received_ns":self.received_ns, "state_stamp_ns":self.state_stamp_ns,
            "dt_ns":self.dt_ns, "n":self.n, "n_model_joints":self.n_model_joints,
            "n_robot_joints":self.n_robot_joints, "n_cameras":self.n_cameras,
            "outcome":self.outcome, "camera_stamps":self.camera_stamps,
            "q_meas":self.q_meas.to_vec(), "q_cmd":self.q_cmd.to_vec(),
            "actions":self.actions.iter().map(|r|r.to_vec()).collect::<Vec<_>>(),
            "targets":self.targets.iter().map(|r|r.to_vec()).collect::<Vec<_>>(),
            "plan":{"seq":self.plan.seq,"t0_ns":self.plan.t0_ns,"obs_stamp_ns":self.plan.obs_stamp_ns,
                "dt_ns":self.plan.dt_ns,"n":self.plan.n,"n_joints":self.plan.n_joints,
                "q_ref":self.plan.reference_waypoints().map(|rows| rows.iter().map(|q|q.to_vec()).collect::<Vec<_>>()),
                "q":self.plan.q.iter().map(|r|r.to_vec()).collect::<Vec<_>>()}})
    }
}

pub fn policy_prediction_schema() -> Value {
    let integer = json!({"type":"integer","minimum":0});
    let joints = json!({"type":"array","minItems":MAX_JOINTS,"maxItems":MAX_JOINTS,"items":{"type":["number","null"]}});
    let chunk =
        json!({"type":"array","minItems":MAX_WAYPOINTS,"maxItems":MAX_WAYPOINTS,"items":joints});
    let props = json!({"run_id":integer,"seq":integer,"obs_stamp_ns":integer,"received_ns":integer,
        "state_stamp_ns":integer,"dt_ns":integer,"n":integer,"n_model_joints":integer,
        "n_robot_joints":integer,"n_cameras":integer,"outcome":integer,
        "camera_stamps":{"type":"array","items":integer,"minItems":MAX_PREDICTION_CAMERAS,"maxItems":MAX_PREDICTION_CAMERAS},
        "q_meas":joints,"q_cmd":joints,"actions":chunk,"targets":chunk,
        "plan":{"type":"object","required":["seq","t0_ns","obs_stamp_ns","dt_ns","n","n_joints","q"],
            "properties":{"seq":integer,"t0_ns":integer,"obs_stamp_ns":integer,"dt_ns":integer,"n":integer,"n_joints":integer,"q":chunk,"q_ref":{"type":["array","null"],"items":joints}}}});
    json!({"$schema":"http://json-schema.org/draft-07/schema#","title":"elbows.PolicyPrediction/2",
        "type":"object","required":props.as_object().unwrap().keys().collect::<Vec<_>>(),"properties":props})
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wire_layout_is_fixed_and_versioned() {
        use std::mem::offset_of;
        assert_eq!(
            crate::type_name::<PolicyPrediction>(),
            "elbows.PolicyPrediction/2"
        );
        assert_eq!(
            (
                size_of::<PolicyPrediction>(),
                offset_of!(PolicyPrediction, actions),
                offset_of!(PolicyPrediction, targets),
                offset_of!(PolicyPrediction, plan)
            ),
            (66216, 640, 17024, 33408)
        );
    }
}
