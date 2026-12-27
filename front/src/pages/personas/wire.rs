//! HTTP inputs for personas. Removing a relationship uses a JSON body even for DELETE.
use gloo_net::http::Method;
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub(super) struct Persona {
    pub id: Uuid,
    pub project_id: Option<Uuid>,
    pub name: String,
    pub description: String,
    pub status: String,
    pub complexity_default: Option<String>,
    pub timeout_secs: Option<u64>,
    pub max_cost_usd: Option<f64>,
    pub model_preference: Option<String>,
    pub system_prompt_override: Option<String>,
    pub energy: f64,
    pub cohesion: f64,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub(super) struct Relation {
    pub entity_id: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub(super) struct Links {
    pub files: Vec<Relation>,
    pub functions: Vec<Relation>,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Kind {
    File,
    Function,
}

impl Kind {
    pub fn all(self, graph: &Links) -> &[Relation] {
        match self {
            Self::File => &graph.files,
            Self::Function => &graph.functions,
        }
    }

    pub fn remove(self, id: Uuid, name: &str) -> Request {
        let (part, body) = match self {
            Self::File => ("files", json!({"file_path": name})),
            Self::Function => ("functions", json!({"function_name": name})),
        };
        request(Method::DELETE, &format!("/{id}/{part}"), body)
    }
}

#[derive(Debug)]
pub(super) struct Request {
    pub method: Method,
    pub path: String,
    pub body: Value,
}

fn request(method: Method, suffix: &str, body: Value) -> Request {
    Request {
        method,
        path: format!("/api/personas{suffix}"),
        body,
    }
}

#[derive(Debug, PartialEq)]
pub(super) enum Problem {
    Name,
    Required,
    Number,
    ClearNumber,
    Package,
}

pub(super) fn create(
    project: Uuid,
    mode: &str,
    name: &str,
    description: &str,
    source: &str,
    depth: &str,
    replace: bool,
) -> Result<Request, Problem> {
    if mode == "import" {
        let package: Value = serde_json::from_str(source).map_err(|_| Problem::Package)?;
        if package["persona"]["name"]
            .as_str()
            .is_none_or(|name| name.trim().is_empty())
        {
            return Err(Problem::Package);
        }
        let strategy = if replace { "replace" } else { "skip" };
        return Ok(request(
            Method::POST,
            "/import",
            json!({
                "project_id": project, "package": package, "conflict_strategy": strategy
            }),
        ));
    }
    if name.trim().is_empty() {
        return Err(Problem::Name);
    }
    let mut body = json!({"project_id":project, "name":name, "description":description});
    if mode == "manual" {
        return Ok(request(Method::POST, "", body));
    }
    if source.trim().is_empty() {
        return Err(Problem::Required);
    }
    match mode {
        "pattern" => body["file_pattern"] = json!(source),
        "entry" => {
            body["entry_function"] = json!(source);
            let depth = depth.trim().parse::<u32>().map_err(|_| Problem::Number)?;
            if !(1..=10).contains(&depth) {
                return Err(Problem::Number);
            }
            body["depth"] = json!(depth);
        }
        _ => return Err(Problem::Required),
    }
    Ok(request(Method::POST, "/auto-build", body))
}

#[derive(Default)]
pub(super) struct Edited {
    pub name: String,
    pub description: String,
    pub status: String,
    pub model: String,
    pub complexity: String,
    pub timeout: String,
    pub cost: String,
    pub prompt: String,
    pub energy: String,
    pub cohesion: String,
}

impl From<&Persona> for Edited {
    fn from(it: &Persona) -> Self {
        Self {
            name: it.name.clone(),
            description: it.description.clone(),
            status: it.status.clone(),
            model: it.model_preference.clone().unwrap_or_default(),
            complexity: it.complexity_default.clone().unwrap_or_default(),
            timeout: it
                .timeout_secs
                .map(|value| value.to_string())
                .unwrap_or_default(),
            cost: it
                .max_cost_usd
                .map(|value| value.to_string())
                .unwrap_or_default(),
            prompt: it.system_prompt_override.clone().unwrap_or_default(),
            energy: it.energy.to_string(),
            cohesion: it.cohesion.to_string(),
        }
    }
}

impl Edited {
    /// PUT merges supplied fields. JSON null does not clear an existing number.
    pub fn update(&self, before: &Persona) -> Result<Option<Request>, Problem> {
        if self.name.trim().is_empty() {
            return Err(Problem::Name);
        }
        let initial = Edited::from(before);
        let mut body = json!({});
        for (key, value, was) in [
            ("name", &self.name, &initial.name),
            ("description", &self.description, &initial.description),
            ("status", &self.status, &initial.status),
            ("model_preference", &self.model, &initial.model),
            ("complexity_default", &self.complexity, &initial.complexity),
            ("system_prompt_override", &self.prompt, &initial.prompt),
        ] {
            if value != was {
                body[key] = json!(value.trim());
            }
        }
        if self.timeout != initial.timeout {
            if self.timeout.trim().is_empty() {
                return Err(Problem::ClearNumber);
            }
            let secs = self
                .timeout
                .trim()
                .parse::<u64>()
                .map_err(|_| Problem::Number)?;
            if secs == 0 {
                return Err(Problem::Number);
            }
            body["timeout_secs"] = json!(secs);
        }
        for (key, value, was) in [
            ("max_cost_usd", &self.cost, &initial.cost),
            ("energy", &self.energy, &initial.energy),
            ("cohesion", &self.cohesion, &initial.cohesion),
        ] {
            if value == was {
                continue;
            }
            if value.trim().is_empty() {
                return Err(Problem::ClearNumber);
            }
            let value = value.trim().parse::<f64>().map_err(|_| Problem::Number)?;
            let valid = if key == "max_cost_usd" {
                value.is_finite() && value > 0.0
            } else {
                (0.0..=1.0).contains(&value)
            };
            if !valid {
                return Err(Problem::Number);
            }
            body[key] = json!(value);
        }
        if body == json!({}) {
            return Ok(None);
        }
        Ok(Some(request(Method::PUT, &format!("/{}", before.id), body)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn existing() -> Persona {
        serde_json::from_value(json!({
            "id":Uuid::nil(),"project_id":Uuid::nil(),"name":"Reader","description":"Code",
            "model_preference":"old","status":"emerging","timeout_secs":20,"max_cost_usd":2.5,
            "energy":0.5,"cohesion":0.1
        }))
        .unwrap()
    }

    #[test]
    fn manual_create_uses_project_and_no_build_options() {
        let project = Uuid::nil();
        let sent = create(project, "manual", "Reader", "Code", "unused", "3", false).unwrap();
        assert_eq!(sent.method, Method::POST);
        assert_eq!(sent.path, "/api/personas");
        assert_eq!(
            sent.body,
            json!({"project_id":project,"name":"Reader","description":"Code"})
        );
        assert_eq!(
            create(project, "manual", " ", "", "", "", false).unwrap_err(),
            Problem::Name
        );
    }

    #[test]
    fn edit_put_only_supplies_changed_fields() {
        let it = existing();
        let mut edit = Edited::from(&it);
        assert!(edit.update(&it).unwrap().is_none());
        edit.name = "  Worker ".into();
        edit.description.clear();
        edit.status = "active".into();
        edit.model = "other".into();
        edit.complexity = "complex".into();
        edit.timeout = "90".into();
        edit.cost = "1.25".into();
        edit.prompt = "Check scope".into();
        edit.cohesion = "0.8".into();
        let sent = edit.update(&it).unwrap().unwrap();
        assert_eq!(sent.method, Method::PUT);
        assert_eq!(sent.path, format!("/api/personas/{}", it.id));
        assert_eq!(
            sent.body,
            json!({
                "name":"Worker","description":"","status":"active","model_preference":"other",
                "complexity_default":"complex","timeout_secs":90,"max_cost_usd":1.25,
                "system_prompt_override":"Check scope","cohesion":0.8
            })
        );
    }

    #[test]
    fn edit_rejects_lost_or_invalid_numbers() {
        let it = existing();
        let mut edit = Edited::from(&it);
        edit.timeout.clear();
        assert_eq!(edit.update(&it).unwrap_err(), Problem::ClearNumber);
        edit.timeout = "1.5".into();
        assert_eq!(edit.update(&it).unwrap_err(), Problem::Number);
        edit.timeout = "1".into();
        edit.cost = "NaN".into();
        assert_eq!(edit.update(&it).unwrap_err(), Problem::Number);
        edit.cost = "3.5".into();
        edit.energy = "1.1".into();
        assert_eq!(edit.update(&it).unwrap_err(), Problem::Number);
    }

    #[test]
    fn unlink_preserves_exact_identifier_in_delete_body() {
        let id = Uuid::nil();
        for (kind, key, path) in [
            (Kind::File, "file_path", "files"),
            (Kind::Function, "function_name", "functions"),
        ] {
            let code = "src/é #1.rs::read<T>?";
            let sent = kind.remove(id, code);
            assert_eq!(sent.method, Method::DELETE);
            assert_eq!(sent.path, format!("/api/personas/{id}/{path}"));
            assert_eq!(sent.body, json!({(key):code}));
        }
    }

    #[test]
    fn package_preserves_nested_data_and_only_replaces_when_asked() {
        let project = Uuid::nil();
        let package =
            json!({"schema_version":1,"persona":{"name":"Expert"},"notes":[{"weight":0.7}]});
        for (replace, strategy) in [(false, "skip"), (true, "replace")] {
            let sent =
                create(project, "import", "", "", &package.to_string(), "", replace).unwrap();
            assert_eq!(sent.method, Method::POST);
            assert_eq!(sent.path, "/api/personas/import");
            assert_eq!(
                sent.body,
                json!({"project_id":project,"package":package,"conflict_strategy":strategy})
            );
        }
        assert_eq!(
            create(project, "import", "", "", "[]", "", false).unwrap_err(),
            Problem::Package
        );
    }

    #[test]
    fn auto_build_sends_a_pattern_or_a_function_and_depth() {
        let project = Uuid::nil();
        let send =
            |mode, source, depth| create(project, mode, "Reader", "Code", source, depth, false);
        let sent = send("entry", "run", "3").unwrap();
        assert_eq!(sent.method, Method::POST);
        assert_eq!(sent.path, "/api/personas/auto-build");
        assert_eq!(
            sent.body,
            json!({"project_id":project,"name":"Reader","description":"Code","entry_function":"run","depth":3})
        );
        let sent = send("pattern", "src/*.rs", "").unwrap();
        assert_eq!(
            sent.body,
            json!({"project_id":project,"name":"Reader","description":"Code","file_pattern":"src/*.rs"})
        );
        assert_eq!(send("pattern", "", "").unwrap_err(), Problem::Required);
        assert_eq!(send("entry", "run", "11").unwrap_err(), Problem::Number);
    }
}
