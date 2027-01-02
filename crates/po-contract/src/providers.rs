//! The engines that a person plugs in, as whoever sets them reads and writes them. What everybody sees of them is in
//! [`crate::engines`].
//!
//! No key is in any of it: an instance names where its key is.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::engines::{Health, Model};

/// One of them, whole: `GET /api/chat/providers/{id}`. Claude Code is not one of those that are kept.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct Instance {
    pub id: String,
    pub kind: String,
    /// The dialect that it was made from, or the name of the agent that the server declares.
    pub preset: Option<String>,
    pub label: String,
    /// Empty: a program answers, and not an address.
    pub base_url: String,
    /// Where what is said goes: what a project consents to.
    pub origin: String,
    pub default_model: Option<String>,
    /// What somebody said that it takes, in tokens.
    pub context_window: Option<u64>,
    pub cost_source: String,
    /// `vault:<name>`, `env:<VAR>`, `none`.
    pub credential_ref: String,
    pub vision: Option<bool>,
    pub vision_probe: bool,
    pub host: Option<String>,
    pub ssh_user: Option<String>,
    pub ssh_port: Option<u16>,
    pub host_key: Option<String>,
    pub host_key_fingerprint: Option<String>,
    pub remote_cwd: Option<String>,
    pub allow_trust: bool,
}

/// `POST /api/chat/providers`, and `/test`, which tries it without keeping it.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Draft {
    pub id: String,
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preset: Option<String>,
    pub label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
    pub cost_source: String,
    pub credential_ref: String,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub machine: Option<Machine>,
}

/// Where Claude Code runs, when it is on another machine.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Machine {
    pub host: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ssh_user: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ssh_port: Option<u16>,
    /// What it shows of itself, `<type> <base64>`: somebody compared it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host_key: Option<String>,
    pub remote_cwd: String,
    /// Its tools may run there without asking.
    pub allow_trust: bool,
}

/// `PATCH /api/chat/providers/{id}`: what is not said stays as it is.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Patch {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    /// Empty: none any more.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost_source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub credential_ref: Option<String>,
    /// `Some(None)`: nobody says any more.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context_window: Option<Option<u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vision: Option<Option<bool>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vision_probe: Option<bool>,
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    pub machine: Option<Machine>,
}

impl Patch {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }
}

/// What came of a try. It is said even when it failed.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Tried {
    pub ok: bool,
    pub health: Health,
    #[serde(default)]
    pub models: Vec<Model>,
    /// None: it did not come to that.
    #[serde(default)]
    pub probe: Option<Probe>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Probe {
    /// Its model called the tool that it was given.
    pub tools: bool,
    #[serde(default)]
    pub context_window: Option<u64>,
}

/// `POST /api/chat/providers/ssh-host-key`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WhichMachine<'a> {
    pub host: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ssh_port: Option<u16>,
}

/// The key that a machine shows. It is whatever the network answered: whoever asks compares it with that of the machine.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct HostKey {
    pub host_key: String,
    pub host_key_fingerprint: String,
}

/// Who lets their content go to one of them: `GET /api/chat/providers/{id}/consents`.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Consents {
    pub origin: String,
    /// All may use it, and nobody is asked.
    pub asks_nobody: bool,
    /// What is outside of any project.
    pub outside: Option<Consent>,
    /// All the projects, whether they gave one or not.
    pub projects: Vec<OfAProject>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct OfAProject {
    pub slug: String,
    /// None: the project is gone.
    pub name: Option<String>,
    pub consent: Option<Consent>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct Consent {
    /// Where it went when it was given.
    pub origin: String,
    pub consented_by: String,
    pub consented_at: DateTime<Utc>,
    /// False: it went elsewhere since, or goes there with another key.
    pub valid: bool,
}

/// `PUT /api/chat/providers/{id}/consents`: several at once. What is not named stays as it is.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ChangeConsents {
    /// Where it was said to go.
    pub origin: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub allow: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub withdraw: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outside: Option<bool>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, to_value};

    #[test]
    fn what_is_not_said_is_not_sent() {
        let draft = Draft {
            id: "deepseek".into(),
            kind: "openai_compatible".into(),
            label: "DeepSeek".into(),
            base_url: Some("https://api.deepseek.com".into()),
            cost_source: "priced".into(),
            credential_ref: "vault:deepseek".into(),
            ..Draft::default()
        };
        assert_eq!(
            to_value(&draft).unwrap(),
            json!({"id": "deepseek", "kind": "openai_compatible", "label": "DeepSeek", "base_url": "https://api.deepseek.com",
                "cost_source": "priced", "credential_ref": "vault:deepseek"})
        );
        // The server refuses the fields of a machine on what is not one.
        let there = Draft {
            machine: Some(Machine {
                host: "gpu".into(),
                remote_cwd: "/work".into(),
                ..Machine::default()
            }),
            ..Draft::default()
        };
        let there = to_value(there).unwrap();
        assert_eq!(
            (&there["host"], &there["allow_trust"]),
            (&json!("gpu"), &json!(false))
        );
        assert!(there.get("ssh_port").is_none());

        assert!(Patch::default().is_empty());
        let patch = Patch {
            context_window: Some(None),
            vision: Some(Some(true)),
            default_model: Some(String::new()),
            ..Patch::default()
        };
        assert_eq!(
            to_value(patch).unwrap(),
            json!({"context_window": null, "vision": true, "default_model": ""})
        );
        let less = ChangeConsents {
            origin: "https://x".into(),
            withdraw: vec!["p".into()],
            ..ChangeConsents::default()
        };
        assert_eq!(
            to_value(less).unwrap(),
            json!({"origin": "https://x", "withdraw": ["p"]})
        );
    }
}
