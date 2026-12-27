//! How hard a model thinks before it answers: what one asks, what it does, and how both are said.

use crate::tr;

/// From the least to the most.
pub const LEVELS: [&str; 5] = ["low", "medium", "high", "xhigh", "max"];
pub const AUTO: &str = "auto";

/// What is known of the effort of a conversation.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Effort {
    /// `auto`, or a level. None: nobody chose.
    pub choice: Option<String>,
    /// What its model said that it does.
    pub applied: Option<String>,
    /// It was chosen, and no answer was written with it yet.
    pub awaits: bool,
    /// What its model does by itself, when it says it.
    pub usual: Option<String>,
    /// The conversation exists: a level that its model did not confirm is said to be so.
    pub is_open: bool,
}

pub fn name(level: Option<&str>) -> String {
    match level {
        Some("auto") => tr!("routing.effort.names.auto"),
        Some("low") => tr!("routing.effort.names.low"),
        Some("medium") => tr!("routing.effort.names.medium"),
        Some("high") => tr!("routing.effort.names.high"),
        Some("xhigh") => tr!("routing.effort.names.xhigh"),
        Some("max") => tr!("routing.effort.names.max"),
        Some(other) => other.to_string(),
        None => tr!("routing.effort.names.default"),
    }
}

impl Effort {
    fn is_a_level(&self) -> bool {
        self.choice.as_deref().is_some_and(|it| it != AUTO)
    }

    /// Its model does something else than what was asked.
    pub fn differs(&self) -> bool {
        !self.awaits && self.is_a_level() && self.applied.is_some() && self.applied != self.choice
    }

    pub fn is_unconfirmed(&self) -> bool {
        self.is_open && self.is_a_level() && self.applied.is_none()
    }

    /// The level alone, where there is little room. None: nobody chose, and nobody says.
    pub fn short(&self) -> Option<String> {
        let level = match self.choice.as_deref() {
            Some(AUTO) if !self.awaits && self.applied.is_some() => return Some(self.gist()),
            Some(AUTO) => Some(AUTO),
            _ => self
                .applied
                .as_deref()
                .or(self.choice.as_deref())
                .or(self.usual.as_deref()),
        };
        let sure = if self.is_unconfirmed() { " ?" } else { "" };
        level.map(|it| name(Some(it)) + sure)
    }

    /// In a few words, next to the name of the model.
    pub fn gist(&self) -> String {
        let chosen = name(self.choice.as_deref());
        match self.applied.as_deref() {
            Some(applied) if self.awaits => {
                let applied = name(Some(applied));
                tr!(
                    "routing.effort.chip.next",
                    applied = applied,
                    chosen = chosen
                )
            }
            Some(applied) if self.differs() => {
                let applied = name(Some(applied));
                tr!(
                    "routing.effort.chip.differs",
                    applied = applied,
                    chosen = chosen
                )
            }
            _ if self.is_unconfirmed() => {
                tr!("routing.effort.chip.unconfirmed", chosen = chosen)
            }
            _ if self.is_a_level() => chosen,
            applied => {
                let usual = self.usual.as_deref().filter(|_| self.choice.is_none());
                match applied.or(usual) {
                    Some(level) => {
                        let level = name(Some(level));
                        tr!("routing.effort.chip.at", chosen = chosen, level = level)
                    }
                    None if self.choice.is_some() => tr!("routing.effort.chip.auto"),
                    None => tr!("routing.effort.chip.default"),
                }
            }
        }
    }
}

/// The levels that each of them has. One that does not say which it has promises nothing.
pub fn offered(models: &[Option<Vec<String>>]) -> Vec<&'static str> {
    let has = |it: &Option<Vec<String>>, level: &str| {
        it.as_ref()
            .is_some_and(|all| all.iter().any(|it| it == level))
    };
    let all = |level: &&str| !models.is_empty() && models.iter().all(|it| has(it, level));
    LEVELS.into_iter().filter(all).collect()
}

/// They all say that they have no such setting.
pub fn is_without(models: &[Option<Vec<String>>]) -> bool {
    let has_none = |it: &Option<Vec<String>>| it.as_ref().is_some_and(Vec::is_empty);
    !models.is_empty() && models.iter().all(has_none)
}

/// A change, in what was said: the level, then who asked for it and why.
pub fn said(
    effort: &Option<String>,
    requested: &Option<String>,
    source: &Option<String>,
    reason: &Option<String>,
) -> (String, String) {
    let source = source.as_deref();
    let level = match (effort, source) {
        (Some(effort), _) => name(Some(effort)),
        (None, Some("default")) => name(None),
        (None, _) => tr!("routing.effort.line.unknown"),
    };
    let who = match source {
        Some("user") => Some(tr!("routing.effort.line.source.user")),
        Some("auto") => Some(tr!("routing.effort.line.source.auto")),
        Some("default") if effort.is_some() => Some(tr!("routing.effort.line.source.default")),
        _ => None,
    };
    let asked = requested.as_ref().map(|it| {
        let level = name(Some(it));
        tr!("routing.effort.line.asked", level = level)
    });
    let why = match reason.as_deref() {
        Some("segment_simple") => Some(tr!("routing.effort.line.reason.segment_simple")),
        Some("segment_ordinary") => Some(tr!("routing.effort.line.reason.segment_ordinary")),
        Some("segment_complex") => Some(tr!("routing.effort.line.reason.segment_complex")),
        Some("stalled_turn") => Some(tr!("routing.effort.line.reason.stalled_turn")),
        Some("not_supported") => Some(tr!("routing.effort.line.reason.not_supported")),
        // One that is not known here is not shown.
        _ => None,
    };
    let more: Vec<String> = [who, asked, why].into_iter().flatten().collect();
    (level, more.join(" · "))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn some(it: &str) -> Option<String> {
        Some(it.to_string())
    }

    #[test]
    fn what_it_does_and_what_was_asked_are_told_apart() {
        let mut it = Effort {
            usual: some("medium"),
            ..Effort::default()
        };
        assert_eq!(it.gist(), "default (medium)");
        it.choice = some("high");
        // Nothing is open yet: there is nobody to confirm it.
        assert_eq!(it.gist(), "high");
        it.is_open = true;
        assert!(
            it.gist().contains("high") && it.is_unconfirmed(),
            "{}",
            it.gist()
        );
        it.applied = some("medium");
        it.awaits = true;
        assert!(!it.differs());
        assert!(it.gist().contains("medium") && it.gist().contains("high"));
        it.awaits = false;
        assert!(it.differs());
        it.applied = some("high");
        assert_eq!(it.gist(), "high");
        it.choice = some(AUTO);
        assert_eq!(it.gist(), "auto (high)");
        assert_eq!(it.short().as_deref(), Some("auto (high)"));
        assert_eq!(Effort::default().short(), None);
    }

    #[test]
    fn a_level_is_offered_when_each_model_has_it() {
        let of = |all: &[&str]| Some(all.iter().map(|it| it.to_string()).collect::<Vec<_>>());
        assert_eq!(offered(&[of(&["high", "low"])]), ["low", "high"]);
        assert_eq!(offered(&[of(&["high", "low"]), of(&["high"])]), ["high"]);
        assert!(offered(&[of(&["high"]), None]).is_empty());
        assert!(offered(&[]).is_empty() && !is_without(&[]));
        assert!(is_without(&[of(&[])]) && !is_without(&[of(&[]), None]));
    }
}
