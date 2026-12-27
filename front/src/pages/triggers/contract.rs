//! #87 and #88. The create and update contracts do not share their defaults.
//! On PUT, a missing field is preserved and a JSON null clears a filter.
use gloo_net::http::Method;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use uuid::Uuid;

use crate::api::{self, Asked};

pub(super) const AT: &str = "/api/event-triggers";
pub(super) const GLOBAL: &str = "*";

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub(super) struct Trigger {
    pub id: Uuid,
    pub created_at: chrono::DateTime<chrono::Utc>,
    #[serde(flatten)]
    pub fields: Fields,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub(super) struct Fields {
    pub name: String,
    pub protocol_id: Uuid,
    pub entity_type_pattern: Option<String>,
    pub action_pattern: Option<String>,
    pub payload_conditions: Option<Value>,
    pub cooldown_secs: u32,
    pub enabled: bool,
    pub project_scope: Option<Uuid>,
}

#[derive(Default)]
pub(super) struct Draft {
    pub name: String,
    pub protocol: String,
    pub entity: String,
    pub action: String,
    pub conditions: String,
    pub cooldown: String,
    pub enabled: bool,
    pub scope: String,
}

#[derive(Debug, PartialEq)]
pub(super) enum Invalid {
    Name,
    Required,
    Conditions,
    Cooldown,
    Confirmation,
}

fn pattern(text: String, previous: Option<&String>) -> Option<String> {
    if previous == Some(&text) {
        return Some(text);
    }
    let text = text.trim();
    (!text.is_empty()).then(|| text.to_owned())
}

impl Draft {
    pub fn from_fields(old: Option<&Fields>) -> Self {
        match old {
            None => Self {
                cooldown: "0".into(),
                ..Self::default()
            },
            Some(f) => Self {
                name: f.name.clone(),
                protocol: f.protocol_id.to_string(),
                entity: f.entity_type_pattern.clone().unwrap_or_default(),
                action: f.action_pattern.clone().unwrap_or_default(),
                conditions: f
                    .payload_conditions
                    .as_ref()
                    .map(Value::to_string)
                    .unwrap_or_default(),
                cooldown: f.cooldown_secs.to_string(),
                enabled: f.enabled,
                scope: f
                    .project_scope
                    .map(|id| id.to_string())
                    .unwrap_or_else(|| GLOBAL.into()),
            },
        }
    }

    pub fn validate(self, old: Option<&Fields>, confirmed: bool) -> Result<Fields, Invalid> {
        if self.name.trim().is_empty() {
            return Err(Invalid::Name);
        }
        let name = if old.is_some_and(|f| f.name == self.name) {
            self.name
        } else {
            self.name.trim().to_owned()
        };
        let protocol_id = match old {
            Some(f) => f.protocol_id, // immutable on PUT
            None => self.protocol.parse().map_err(|_| Invalid::Required)?,
        };
        let project_scope = match self.scope.as_str() {
            GLOBAL => None,
            scope => Some(scope.parse().map_err(|_| Invalid::Required)?),
        };
        let cooldown_secs = self
            .cooldown
            .trim()
            .parse::<u32>()
            .map_err(|_| Invalid::Cooldown)?;
        let payload_conditions = match self.conditions.trim() {
            "" => None,
            text => {
                let value = serde_json::from_str::<Value>(text).map_err(|_| Invalid::Conditions)?;
                // React accepts an object. Leave legacy server values of other
                // shapes untouched when editing unrelated fields.
                if !value.is_object()
                    && old.and_then(|f| f.payload_conditions.as_ref()) != Some(&value)
                {
                    return Err(Invalid::Conditions);
                }
                Some(value)
            }
        };
        if self.enabled && !confirmed {
            return Err(Invalid::Confirmation);
        }
        Ok(Fields {
            name,
            protocol_id,
            project_scope,
            cooldown_secs,
            payload_conditions,
            enabled: self.enabled,
            entity_type_pattern: pattern(
                self.entity,
                old.and_then(|f| f.entity_type_pattern.as_ref()),
            ),
            action_pattern: pattern(self.action, old.and_then(|f| f.action_pattern.as_ref())),
        })
    }
}

impl Fields {
    pub fn body(&self, old: Option<&Self>) -> Value {
        let mut body = serde_json::to_value(self).expect("serializable trigger fields");
        let fields = body.as_object_mut().unwrap();
        if let Some(old) = old {
            let previous = serde_json::to_value(old).expect("serializable trigger fields");
            fields.retain(|key, value| key != "protocol_id" && previous[key.as_str()] != *value);
        } else {
            // enabled must be explicit, since a missing value activates the trigger.
            fields.retain(|_, value| !value.is_null());
        }
        body
    }
}

#[derive(Deserialize)]
struct Updated {
    ok: bool,
}

pub(super) enum Saved {
    Verified,
    Unverified,
    Stale,
}

/// Only saves the configuration. The result comes from a separate GET, never
/// from the creation echo or the update acknowledgement.
pub(super) async fn save(before: Option<&Trigger>, wanted: Fields) -> Asked<Saved> {
    let body = wanted.body(before.map(|it| &it.fields));
    let id = match before {
        Some(known) => {
            let at = format!("{AT}/{}", known.id);
            if &api::get::<Trigger>(&at).await? != known {
                return Ok(Saved::Stale);
            }
            if !body.as_object().unwrap().is_empty() {
                let updated: Updated = api::write(Method::PUT, &at, &body).await?;
                if !updated.ok {
                    return Ok(Saved::Unverified);
                }
            }
            known.id
        }
        None => api::write::<Trigger>(Method::POST, AT, &body).await?.id,
    };
    let found = api::get::<Trigger>(&format!("{AT}/{id}")).await;
    Ok(
        if found.is_ok_and(|it| it.id == id && it.fields == wanted) {
            Saved::Verified
        } else {
            Saved::Unverified
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn configured() -> Fields {
        Fields {
            name: "Synthetic only".into(),
            protocol_id: Uuid::from_u128(71),
            project_scope: Some(Uuid::from_u128(24)),
            entity_type_pattern: Some("task".into()),
            action_pattern: Some("updated".into()),
            payload_conditions: Some(json!({"status":["completed"]})),
            cooldown_secs: 60,
            enabled: false,
        }
    }

    #[test]
    fn new_forms_are_off_even_when_the_server_default_is_on() {
        let mut draft = Draft::from_fields(None);
        draft.name = "  Example  ".into();
        draft.protocol = Uuid::from_u128(71).to_string();
        draft.scope = GLOBAL.into();
        let wanted = draft.validate(None, false).unwrap();
        assert_eq!(
            wanted.body(None),
            json!({
                "name":"Example","protocol_id":Uuid::from_u128(71),"cooldown_secs":0,"enabled":false
            })
        );
    }

    #[test]
    fn put_preserves_omitted_values_and_cannot_change_protocol() {
        let old = configured();
        let draft = Draft::from_fields(Some(&old));
        let same = draft.validate(Some(&old), false).unwrap();
        assert_eq!(same.body(Some(&old)), json!({}));
        let mut change = Draft::from_fields(Some(&old));
        change.protocol = Uuid::from_u128(8).to_string();
        change.cooldown = "0".into();
        change.name = "Renamed".into();
        let wanted = change.validate(Some(&old), false).unwrap();
        assert_eq!(wanted.protocol_id, old.protocol_id);
        assert_eq!(
            wanted.body(Some(&old)),
            json!({"name":"Renamed","cooldown_secs":0})
        );
    }

    #[test]
    fn clearing_each_optional_field_sends_null() {
        let old = configured();
        let mut draft = Draft::from_fields(Some(&old));
        draft.entity.clear();
        draft.action.clear();
        draft.conditions = " ".into();
        draft.scope = GLOBAL.into();
        let wanted = draft.validate(Some(&old), false).unwrap();
        assert_eq!(
            wanted.body(Some(&old)),
            json!({
                "entity_type_pattern":null,"action_pattern":null,"payload_conditions":null,"project_scope":null
            })
        );
        let restored = configured().body(Some(&wanted));
        assert_eq!(restored["project_scope"], json!(Uuid::from_u128(24)));
        assert_eq!(
            restored["payload_conditions"],
            json!({"status":["completed"]})
        );
    }

    #[test]
    fn activation_needs_consent_and_can_be_reversed() {
        let old = configured();
        let draft = || Draft {
            enabled: true,
            ..Draft::from_fields(Some(&old))
        };
        assert_eq!(
            draft().validate(Some(&old), false),
            Err(Invalid::Confirmation)
        );
        let active = draft().validate(Some(&old), true).unwrap();
        assert_eq!(active.body(Some(&old)), json!({"enabled":true}));
        assert_eq!(old.body(Some(&active)), json!({"enabled":false}));
    }

    #[test]
    fn invalid_input_cannot_become_a_wildcard_or_zero_delay() {
        let old = configured();
        for bad in ["null", "[]", "true", "{"] {
            let draft = Draft {
                conditions: bad.into(),
                ..Draft::from_fields(Some(&old))
            };
            assert_eq!(draft.validate(Some(&old), false), Err(Invalid::Conditions));
        }
        for bad in ["", "-1", "3.5", "4294967296"] {
            let draft = Draft {
                cooldown: bad.into(),
                ..Draft::from_fields(Some(&old))
            };
            assert_eq!(draft.validate(Some(&old), false), Err(Invalid::Cooldown));
        }
        let draft = Draft {
            scope: String::new(),
            ..Draft::from_fields(Some(&old))
        };
        assert_eq!(draft.validate(None, false), Err(Invalid::Required));
    }
}
