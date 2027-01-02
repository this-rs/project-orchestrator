//! The engines that one can plug in, and what the server takes of what is typed for one. The server has the last word: what
//! is said here is said before it is asked.

use crate::tr;

/// How Claude Code is called when it runs on another machine: `claude-code@build`.
const ELSEWHERE: &str = "claude-code@";

/// Where the key of an engine is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyAt {
    /// It is typed, and goes in the safe.
    New,
    /// In the safe already.
    Safe,
    /// In a variable of the server.
    Variable,
    Nowhere,
}

impl KeyAt {
    pub const ALL: [Self; 4] = [Self::New, Self::Safe, Self::Variable, Self::Nowhere];

    pub fn wire(self) -> &'static str {
        match self {
            Self::New => "new",
            Self::Safe => "vault",
            Self::Variable => "env",
            Self::Nowhere => "none",
        }
    }

    pub fn of(wire: &str) -> Self {
        let mut all = Self::ALL.into_iter();
        all.find(|it| it.wire() == wire).unwrap_or(Self::Nowhere)
    }

    pub fn says(self) -> String {
        match self {
            Self::New => tr!("providerWizard.step2.newTitle"),
            Self::Safe => tr!("providerWizard.step2.existingTitle"),
            Self::Variable => tr!("providerAdmin.form.credEnv"),
            Self::Nowhere => tr!("providerWizard.step2.noneTitle"),
        }
    }

    pub fn hint(self) -> String {
        match self {
            Self::New => tr!("providerWizard.step2.newDesc"),
            Self::Safe => tr!("providerAdmin.form.namesOnly"),
            Self::Variable => tr!("providerWizard.step2.envDesc"),
            Self::Nowhere => tr!("providerWizard.step2.noneLocal"),
        }
    }
}

/// What a kind of engine is reached by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum By {
    Address,
    /// A program of the server.
    Program,
    /// Claude Code, on another machine.
    Machine,
}

pub fn by(kind: &str) -> By {
    match kind {
        "codex" | "acp" | "claude_code" => By::Program,
        "claude_code_remote" => By::Machine,
        _ => By::Address,
    }
}

/// The places where the key of this kind can be. An agent signs in by itself, a machine opens to a key of the safe, and
/// the API of Anthropic answers nobody without one.
pub fn keys_of(kind: &str) -> &'static [KeyAt] {
    use KeyAt::*;
    match kind {
        "acp" => &[Nowhere],
        "claude_code_remote" => &[New, Safe],
        "anthropic" => &[New, Safe],
        "codex" => &[Nowhere, New, Safe, Variable],
        _ => &[New, Safe, Variable, Nowhere],
    }
}

/// One that is known: what is typed for it is little.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Preset {
    pub key: &'static str,
    pub kind: &'static str,
    /// What the server is told of it.
    pub preset: Option<&'static str>,
    pub id: &'static str,
    pub at: &'static str,
    pub model: &'static str,
    /// One of its models, to show what is expected.
    pub such_as: &'static str,
    pub key_at: KeyAt,
    pub cost: &'static str,
}

const ADDRESS: Preset = Preset {
    key: "",
    kind: "openai_compatible",
    preset: None,
    id: "",
    at: "",
    model: "",
    such_as: "",
    key_at: KeyAt::New,
    cost: "priced",
};
const HERE: Preset = Preset {
    key_at: KeyAt::Nowhere,
    cost: "free",
    ..ADDRESS
};

pub const PRESETS: [Preset; 10] = [
    Preset {
        key: "anthropic",
        kind: "anthropic",
        id: "anthropic",
        at: "https://api.anthropic.com",
        such_as: "claude-opus-5-5",
        ..ADDRESS
    },
    Preset {
        key: "deepseek",
        preset: Some("deepseek"),
        id: "deepseek",
        at: "https://api.deepseek.com",
        model: "deepseek-chat",
        ..ADDRESS
    },
    Preset {
        key: "nim",
        preset: Some("nim"),
        id: "nim",
        at: "https://integrate.api.nvidia.com/v1",
        such_as: "meta/llama-3.3-70b-instruct",
        ..ADDRESS
    },
    Preset {
        key: "custom",
        cost: "unknown",
        ..ADDRESS
    },
    Preset {
        key: "ollama",
        preset: Some("ollama"),
        id: "ollama",
        at: "http://localhost:11434/v1",
        such_as: "qwen3",
        ..HERE
    },
    Preset {
        key: "llama_server",
        preset: Some("llama_server"),
        id: "llama-server",
        at: "http://localhost:8080/v1",
        ..HERE
    },
    Preset {
        key: "vllm",
        preset: Some("vllm"),
        id: "vllm",
        at: "http://localhost:8000/v1",
        ..HERE
    },
    Preset {
        key: "codex",
        kind: "codex",
        id: "codex",
        key_at: KeyAt::Nowhere,
        cost: "subscription",
        ..ADDRESS
    },
    Preset {
        key: "opencode",
        kind: "acp",
        preset: Some("opencode"),
        id: "opencode",
        key_at: KeyAt::Nowhere,
        cost: "unknown",
        ..ADDRESS
    },
    Preset {
        key: "claude_code_remote",
        kind: "claude_code_remote",
        key_at: KeyAt::Safe,
        cost: "subscription",
        ..ADDRESS
    },
];

impl Preset {
    pub fn name(&self) -> String {
        match self.key {
            "anthropic" => "Anthropic".into(),
            "deepseek" => "DeepSeek".into(),
            "nim" => "NVIDIA NIM".into(),
            "ollama" => "Ollama".into(),
            "llama_server" => "llama-server".into(),
            "vllm" => "vLLM".into(),
            "codex" => "Codex".into(),
            "opencode" => "opencode".into(),
            "claude_code_remote" => tr!("providerWizard.presets.labelRemote"),
            _ => tr!("providerWizard.presets.labelCustom"),
        }
    }

    pub fn says(&self) -> String {
        match self.key {
            "anthropic" => tr!("front.engines.anthropic"),
            "deepseek" => tr!("providerWizard.presets.deepseek"),
            "nim" => tr!("providerWizard.presets.nim"),
            "ollama" => tr!("providerWizard.presets.ollama"),
            "llama_server" => tr!("providerWizard.presets.llama_server"),
            "vllm" => tr!("providerWizard.presets.vllm"),
            "codex" => tr!("providerWizard.presets.codex"),
            "opencode" => tr!("providerWizard.presets.opencode"),
            "claude_code_remote" => tr!("providerWizard.presets.claude_code_remote"),
            _ => tr!("providerWizard.presets.custom"),
        }
    }
}

pub fn kind_name(kind: &str) -> String {
    match kind {
        "claude_code" => tr!("providerAdmin.common.kinds.claude_code"),
        "claude_code_remote" => tr!("providerAdmin.common.kinds.claude_code_remote"),
        "openai_compatible" => tr!("providerAdmin.common.kinds.openai_compatible"),
        "codex" => tr!("providerAdmin.common.kinds.codex"),
        "acp" => tr!("providerAdmin.common.kinds.acp"),
        "anthropic" => "Anthropic".into(),
        "" => tr!("providerAdmin.common.kinds.unknown"),
        other => other.into(),
    }
}

/// Where its price comes from.
pub const COSTS: [&str; 5] = ["reported", "priced", "free", "subscription", "unknown"];

pub fn cost_name(cost: &str) -> String {
    match cost {
        "reported" => tr!("providerAdmin.common.cost.reported"),
        "priced" => tr!("providerAdmin.common.cost.priced"),
        "free" => tr!("providerAdmin.common.cost.free"),
        "subscription" => tr!("providerAdmin.common.cost.subscription"),
        _ => tr!("providerAdmin.common.cost.unknown"),
    }
}

/// `vault:deepseek`, in words.
pub fn key_name(reference: &str) -> String {
    match reference.split_once(':') {
        Some(("vault", name)) => tr!("providerAdmin.common.credential.vault", name = name),
        Some(("env", name)) => tr!("providerAdmin.common.credential.env", name = name),
        _ => tr!("providerAdmin.common.credential.none"),
    }
}

/// `Build machine` makes `build-machine`: what the server would call it.
pub fn slug(name: &str) -> String {
    let mut slug = String::new();
    for it in name.chars() {
        match it {
            _ if it.is_ascii_alphanumeric() => slug.push(it.to_ascii_lowercase()),
            _ if slug.is_empty() || slug.ends_with('-') => {}
            _ => slug.push('-'),
        }
    }
    slug.trim_end_matches('-').to_string()
}

/// How a machine of this name is called everywhere. It is cut as the server cuts it.
pub fn elsewhere(name: &str) -> String {
    let slug: String = slug(name).chars().take(36).collect();
    format!("{ELSEWHERE}{}", slug.trim_end_matches('-'))
}

type Wrong = Option<String>;

pub fn wrong_id(id: &str, taken: &[String]) -> Wrong {
    let is_one = |it: char| it.is_ascii_lowercase() || it.is_ascii_digit() || it == '-';
    let fits = id.len() <= 48 && !id.starts_with('-') && id.chars().all(is_one);
    match id {
        "" => Some(tr!("providerAdmin.common.validation.idRequired")),
        "claude-code" => Some(tr!("providerAdmin.common.validation.idReserved")),
        _ if !fits => Some(tr!("providerAdmin.common.validation.idFormat")),
        _ if taken.iter().any(|it| it == id) => {
            Some(tr!("providerAdmin.common.validation.idTaken"))
        }
        _ => None,
    }
}

/// A name that makes an identifier, and one that no other machine has.
pub fn wrong_machine(name: &str, taken: &[String]) -> Wrong {
    let id = elsewhere(name);
    if id == ELSEWHERE {
        return Some(tr!("providerAdmin.common.validation.machineRequired"));
    }
    taken
        .contains(&id)
        .then(|| tr!("providerAdmin.common.validation.machineTaken"))
}

/// What the browser reads in an address.
struct Address {
    protocol: String,
    host: String,
    origin: String,
    /// Somebody put a name or a password in it.
    has_login: bool,
}

fn read(typed: &str) -> Option<Address> {
    let at = web_sys::Url::new(typed.trim()).ok()?;
    Some(Address {
        protocol: at.protocol(),
        host: at.hostname(),
        origin: at.origin(),
        has_login: !at.username().is_empty() || !at.password().is_empty(),
    })
}

/// Where what is said would go: `https://api.example.com`. None: it is no address.
pub fn origin(typed: &str) -> Option<String> {
    let origin = read(typed)?.origin;
    Some(origin).filter(|it| it != "null")
}

/// `https` everywhere, and `http` for this machine only.
fn wrong_place(at: &Address) -> Wrong {
    if at.has_login {
        return Some(tr!(
            "providerAdmin.common.errors.endpoint_credentials_in_url"
        ));
    }
    let is_here = matches!(at.host.as_str(), "localhost" | "127.0.0.1" | "[::1]");
    let fits = at.protocol == "https:" || (at.protocol == "http:" && is_here);
    (!fits).then(|| tr!("providerAdmin.common.validation.urlHttps"))
}

pub fn wrong_address(typed: &str) -> Wrong {
    if typed.is_empty() {
        return Some(tr!("providerAdmin.common.validation.urlRequired"));
    }
    match read(typed) {
        Some(at) => wrong_place(&at),
        None => Some(tr!("providerAdmin.common.validation.urlInvalid")),
    }
}

pub fn wrong_variable(name: &str) -> Wrong {
    let is_one = |it: char| it.is_ascii_alphanumeric() || it == '_';
    let fits = !name.starts_with(|it: char| it.is_ascii_digit()) && name.chars().all(is_one);
    match name {
        "" => Some(tr!("providerAdmin.common.validation.envRequired")),
        _ if !fits => Some(tr!("providerAdmin.common.validation.envFormat")),
        _ => None,
    }
}

/// The bounds that the server has for what a model is said to take: a turn needs the first, whatever it is about.
const WINDOW: std::ops::RangeInclusive<u64> = 8_000..=100_000_000;

/// How much it takes, in tokens. Empty: nobody says.
pub fn window(typed: &str) -> Result<Option<u64>, String> {
    let digits: String = typed.chars().filter(|it| !it.is_whitespace()).collect();
    if digits.is_empty() {
        return Ok(None);
    }
    match digits.parse::<u64>() {
        Ok(window) if WINDOW.contains(&window) => Ok(Some(window)),
        Ok(window) if window < *WINDOW.start() => Err(tr!(
            "providerAdmin.common.validation.windowTooSmall",
            min = WINDOW.start()
        )),
        Ok(_) => Err(tr!(
            "providerAdmin.common.validation.windowTooLarge",
            max = WINDOW.end()
        )),
        Err(_) => Err(tr!("providerAdmin.common.validation.windowDigits")),
    }
}

/// A name or an address, as `ssh` takes one.
pub fn wrong_host(host: &str) -> Wrong {
    let is_one = |it: char| it.is_ascii_alphanumeric() || "._-:[]%@".contains(it);
    match host {
        "" => Some(tr!("providerAdmin.common.validation.hostRequired")),
        _ if host.starts_with('-') => Some(tr!("providerAdmin.common.validation.hostDash")),
        _ if !host.chars().all(is_one) => Some(tr!("providerAdmin.common.validation.hostFormat")),
        _ => None,
    }
}

pub fn wrong_user(user: &str) -> Wrong {
    let is_one = |it: char| it.is_ascii_alphanumeric() || "._-".contains(it);
    match user {
        _ if user.starts_with('-') => Some(tr!("providerAdmin.common.validation.userDash")),
        _ if !user.chars().all(is_one) => Some(tr!("providerAdmin.common.validation.userFormat")),
        _ => None,
    }
}

/// Empty: the usual one.
pub fn port(typed: &str) -> Result<Option<u16>, String> {
    match typed.trim() {
        "" => Ok(None),
        typed => match typed.parse::<u16>() {
            Ok(port) if port > 0 => Ok(Some(port)),
            _ => Err(tr!("providerAdmin.common.validation.portRange")),
        },
    }
}

/// `ssh-ed25519 AAAA…`: what a machine shows of itself. One that opens it is never typed here.
pub fn wrong_host_key(key: &str) -> Wrong {
    if key.contains("PRIVATE KEY") {
        return Some(tr!("providerAdmin.common.validation.privateKeyRefused"));
    }
    let words: Vec<&str> = key.split_whitespace().collect();
    let is_one = |it: char| it.is_ascii_alphanumeric() || "+/=".contains(it);
    match words[..] {
        [] => Some(tr!("providerAdmin.common.validation.hostKeyFetch")),
        [kind, key, ..]
            if (kind.starts_with("ssh-") || kind.starts_with("ecdsa-"))
                && key.starts_with("AAAA")
                && key.chars().all(is_one) =>
        {
            None
        }
        _ => Some(tr!("providerAdmin.common.validation.hostKeyFormat")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_makes_the_identifier_that_the_server_would_make() {
        for (name, id) in [
            ("Build machine", "build-machine"),
            ("  GPU — n°2 ", "gpu-n-2"),
            ("--", ""),
            ("a", "a"),
        ] {
            assert_eq!(slug(name), id, "{name}");
        }
        assert_eq!(elsewhere("Build machine"), "claude-code@build-machine");
        assert_eq!(elsewhere(&"x".repeat(50)).len(), ELSEWHERE.len() + 36);
        let taken = ["claude-code@gpu".to_string(), "deepseek".to_string()];
        assert!(wrong_machine("GPU", &taken).is_some());
        assert!(wrong_machine("°", &taken).is_some());
        assert_eq!(wrong_machine("gpu 2", &taken), None);
        for (id, is_wrong) in [
            ("", true),
            ("claude-code", true),
            ("deepseek", true),
            ("DeepSeek", true),
            ("-a", true),
            ("deepseek-2", false),
        ] {
            assert_eq!(wrong_id(id, &taken).is_some(), is_wrong, "{id}");
        }
    }

    #[test]
    fn what_cannot_be_right_is_said_before_it_is_asked() {
        let place = |protocol: &str, host: &str, has_login: bool| Address {
            protocol: protocol.into(),
            host: host.into(),
            origin: String::new(),
            has_login,
        };
        for (at, is_wrong) in [
            (place("https:", "api.example.com", false), false),
            (place("https:", "api.example.com", true), true),
            (place("http:", "api.example.com", false), true),
            (place("http:", "192.168.1.10", false), true),
            (place("http:", "localhost", false), false),
            (place("http:", "[::1]", false), false),
            (place("file:", "", false), true),
        ] {
            assert_eq!(
                wrong_place(&at).is_some(),
                is_wrong,
                "{}//{}",
                at.protocol,
                at.host
            );
        }
        assert_eq!(window(""), Ok(None));
        assert_eq!(window("128 000"), Ok(Some(128_000)));
        for typed in ["12k", "4096", "999999999999"] {
            assert!(window(typed).is_err(), "{typed}");
        }
        assert!(wrong_variable("DEEPSEEK_API_KEY").is_none() && wrong_variable("2X").is_some());
        assert_eq!((port(""), port(" 2222 ")), (Ok(None), Ok(Some(2222))));
        assert!(port("0").is_err() && port("70000").is_err());
    }

    #[test]
    fn a_key_that_opens_a_machine_is_never_taken_for_the_one_that_it_shows() {
        assert_eq!(
            wrong_host_key("ssh-ed25519 AAAAC3NzaC1lZDI1 me@there"),
            None
        );
        for wrong in [
            "",
            "AAAAC3NzaC1lZDI1",
            "ssh-ed25519 hello",
            "-----BEGIN OPENSSH PRIVATE KEY-----",
        ] {
            assert!(wrong_host_key(wrong).is_some(), "{wrong}");
        }
        assert!(wrong_host("-oProxyCommand=x").is_some() && wrong_host("build.lan").is_none());
    }

    #[test]
    fn each_preset_says_a_place_for_its_key_that_its_kind_has() {
        for it in PRESETS {
            assert!(keys_of(it.kind).contains(&it.key_at), "{}", it.key);
            let is_an_address = by(it.kind) == By::Address;
            assert!(is_an_address || it.at.is_empty(), "{}", it.key);
        }
    }
}
