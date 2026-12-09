//! What runs inside the app. The models themselves are in the `inference` crate; this is
//! their entry in the registry.
use crate::registry::{EngineInfo, ModelInfo};
use smriti_core::roles::Role;

const fn local(id: &'static str, label: &'static str, roles: &'static [Role], available: bool, note: &'static str) -> ModelInfo {
    ModelInfo { id, label, roles, usd_in: 0.0, usd_out: 0.0, image_tokens: 0, files: &[], available, note }
}

pub static INFO: EngineInfo = EngineInfo {
    id: "local",
    name: "On this PC",
    api: false,
    models: &[
        local("florence-2-base", "Florence-2", &[Role::Describe, Role::Ground], true, "Runs inside the app; nothing leaves this PC. Describing uses Florence-2; pointing uses the objects already found in each picture."),
        local("rules", "Rules", &[Role::Understand], true, "Dates, places and kinds of picture are picked out by fixed rules."),
        local("off", "Off", &[Role::Rerank], true, "Results stay in the order search gave them."),
    ],
    retention: "",
};
