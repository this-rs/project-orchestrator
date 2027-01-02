//! What a person chooses for themselves, and who is asked first for everybody. The engines themselves are in
//! [`crate::engines`] and [`crate::providers`].

use serde::{Deserialize, Serialize};

use crate::engines::Pick;

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct AutoModels {
    /// None: all those that there are.
    pub models: Vec<Pick>,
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

#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
pub struct Roles {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pilot: Option<Role>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub executor: Option<Role>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{from_value, json, to_value};

    #[test]
    fn only_the_personal_pool_is_written_back() {
        let pool: AutoModels = from_value(json!({"all_available":true,"models":[]})).unwrap();
        assert_eq!(to_value(pool).unwrap(), json!({"models":[]}));
    }
}
