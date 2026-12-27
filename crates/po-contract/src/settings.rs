//! Public model choices and provider metadata. Credential references, private paths,
//! CLI configuration and authentication details are deliberately outside these forms.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct ProvidersSeen {
    pub providers: Vec<ProviderSeen>,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct ProviderSeen {
    pub id: String,
    pub kind: String,
    pub label: String,
    pub builtin: bool,
    pub is_default: bool,
    pub allowed_for_project: Option<bool>,
    pub endpoint_origin: Option<String>,
    pub health: Health,
    pub models: Vec<ModelSeen>,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Health {
    pub state: String,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct ModelSeen {
    pub id: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct Selection {
    pub provider: String,
    pub model: String,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct AutoModels {
    pub models: Vec<Selection>,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct DelegationLimits {
    pub max_live_children: usize,
    pub min_live_children: usize,
    pub max_live_children_ceiling: usize,
}

#[derive(Debug, Serialize)]
pub struct SetLimit {
    pub max_live_children: usize,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct Role {
    pub provider: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alias: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct Roles {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pilot: Option<Role>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub executor: Option<Role>,
}

#[derive(Debug, Serialize)]
pub struct NewProvider {
    pub id: String,
    pub kind: &'static str,
    pub base_url: String,
    #[serde(flatten)]
    pub fields: ProviderFields,
}

#[derive(Debug, Serialize)]
pub struct ProviderFields {
    pub label: String,
    pub default_model: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{from_value, json, to_value};

    #[test]
    fn changing_the_model_cannot_retarget_an_endpoint_or_change_its_permissions() {
        let fields = ProviderFields {
            label: "Local".into(),
            default_model: "sample".into(),
        };
        assert_eq!(
            to_value(&fields).unwrap(),
            json!({"label":"Local","default_model":"sample"})
        );
        let provider = NewProvider {
            id: "local".into(),
            kind: "openai_compatible",
            base_url: "http://127.0.0.1:8080/v1".into(),
            fields,
        };
        assert_eq!(
            to_value(provider).unwrap(),
            json!({
                "id":"local","kind":"openai_compatible","label":"Local",
                "base_url":"http://127.0.0.1:8080/v1","default_model":"sample"
            })
        );
    }

    #[test]
    fn only_the_personal_pool_is_written_back() {
        let pool: AutoModels = from_value(json!({"all_available":true,"models":[]})).unwrap();
        assert_eq!(to_value(pool).unwrap(), json!({"models":[]}));
    }
}
