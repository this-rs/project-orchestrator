//! Edit the link from an entity page. A session is chosen from this workspace
//! or supplied by the existing anchored row. No chat or message is created.
use gloo_net::http::Method;
use leptos::prelude::*;
use po_contract::conversations::SessionSeen;
use po_contract::events::EntityType;
use serde::Deserialize;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::api::{self, Asked, Failure};
use crate::live;
use crate::reading::{Answer, Known, reading};
use crate::shell::listed;
use crate::tr;
use crate::ui::{Empty, More, RelativeTime, Row, Rows, RowsToCome, Sheet, TryAgain, use_notices};

#[derive(Clone)]
pub(super) enum Editor {
    Choose,
    Session(SessionSeen),
}

impl Known for SessionSeen {
    fn id(&self) -> Uuid {
        self.id
    }
}

#[derive(Clone, Copy)]
struct Target {
    kind: &'static str,
    id: Uuid,
}

#[derive(Deserialize, Clone, PartialEq)]
struct Anchor {
    id: Uuid,
    session_id: Uuid,
    target_type: String,
    target_id: String,
    roles: Vec<String>,
}

impl Anchor {
    fn has(&self, role: &str) -> bool {
        self.roles.iter().any(|r| r == role)
    }

    fn points_to(&self, target: Target) -> bool {
        self.target_type == target.kind && self.target_id == target.id.to_string()
    }
}

#[derive(Deserialize)]
struct AnchorSet {
    session_id: Uuid,
    version: u64,
    anchors: Vec<Anchor>,
}

#[derive(Deserialize)]
struct Written {
    anchor: Anchor,
    version: u64,
}

// The version belongs to the whole session, never to the individual anchor.
#[derive(Clone, Copy, PartialEq)]
struct Current {
    session: Uuid,
    version: u64,
    id: Option<Uuid>,
    origin: bool,
    focus: bool,
    mention: bool,
    focus_full: bool,
    full: bool,
}

impl AnchorSet {
    fn current(&self, session: Uuid, target: Target) -> Option<Current> {
        if self.session_id != session || self.anchors.iter().any(|a| a.session_id != session) {
            return None;
        }
        let mut matching = self.anchors.iter().filter(|a| a.points_to(target));
        let one = matching.next();
        if matching.next().is_some() {
            return None;
        }
        Some(Current {
            session,
            version: self.version,
            id: one.map(|a| a.id),
            origin: one.is_some_and(|a| a.has("origin")),
            focus: one.is_some_and(|a| a.has("focus")),
            mention: one.is_some_and(|a| a.has("mention")),
            focus_full: self.anchors.iter().filter(|a| a.has("focus")).count() >= 3,
            full: self.anchors.len() >= 50,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Action {
    Link,
    Focus,
    Mention,
    Remove,
}

struct Step {
    method: Method,
    path: String,
    body: Option<Value>,
}

fn base(session: Uuid) -> String {
    format!("/api/chat/sessions/{session}/anchors")
}

impl Current {
    fn steps(self, action: Action, target: Target) -> Option<Vec<Step>> {
        if self.origin {
            return None;
        }
        let path = base(self.session);
        let Some(id) = self.id else {
            return (action == Action::Link && !self.full && !self.focus_full).then(|| {
                vec![Step {
                    method: Method::POST,
                    path,
                    // Avoid copying entity content into the optional snapshot.
                    body: Some(
                        json!({"target_type":target.kind,"target_id":target.id,"roles":["focus"]}),
                    ),
                }]
            });
        };
        let path = format!("{path}/{id}");
        let role = |action: &str, role: &str| Step {
            method: Method::PATCH,
            path: path.clone(),
            body: Some(json!({"action":action,"role":role})),
        };
        match action {
            Action::Focus if !self.focus && !self.focus_full => {
                Some(vec![role("promote", "focus")])
            }
            Action::Mention if self.focus => {
                let mut steps = Vec::new();
                // Removing the last role is forbidden. As in the React menu,
                // add mention first when focus is the only role.
                if !self.mention {
                    steps.push(role("promote", "mention"));
                }
                steps.push(role("demote", "focus"));
                Some(steps)
            }
            Action::Remove => Some(vec![Step {
                method: Method::DELETE,
                path,
                body: None,
            }]),
            _ => None,
        }
    }

    fn confirms(self, action: Action, id: Uuid, version: u64) -> bool {
        if self.version < version {
            return false;
        }
        match action {
            Action::Link | Action::Focus => self.id == Some(id) && self.focus,
            Action::Mention => self.id == Some(id) && self.mention && !self.focus,
            Action::Remove => self.id.is_none(),
        }
    }
}

async fn read(session: Uuid, target: Target) -> Asked<Current> {
    let path = base(session);
    api::get::<AnchorSet>(&path)
        .await?
        .current(session, target)
        .ok_or(Failure::Unreadable { what: path })
}

async fn apply(before: Current, target: Target, action: Action) -> Asked<bool> {
    let Some(steps) = before.steps(action, target) else {
        return Ok(false);
    };
    let mut version = before.version;
    let mut id = before.id;
    for step in steps {
        let written: Written =
            api::write_if_match(step.method, &step.path, step.body.as_ref(), version).await?;
        if written.version < version
            || written.anchor.session_id != before.session
            || !written.anchor.points_to(target)
            || id.is_some_and(|i| i != written.anchor.id)
        {
            return Ok(false);
        }
        // A two-step demotion uses the version *returned* by the first PATCH.
        version = written.version;
        id = Some(written.anchor.id);
    }
    let current = read(before.session, target).await?;
    Ok(id.is_some_and(|id| current.confirms(action, id, version)))
}

fn title(session: &SessionSeen) -> String {
    session
        .title
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| tr!("anchors.linked.untitled"))
}

#[component]
fn Choose(editor: RwSignal<Option<Editor>>, close: Callback<()>) -> impl IntoView {
    let sessions =
        listed::<SessionSeen>("/api/chat/sessions", 20, EntityType::ChatSession, Vec::new);
    let row = move |session: SessionSeen| {
        let label = title(&session);
        let ms = session.updated_at.timestamp_millis();
        view! {
            <Row title=label trailing=ViewFnOnce::from(move || view! {<RelativeTime ms=ms />})
                menu=ViewFnOnce::from(move || view! {
                    <button class="vw-bouton vw-bouton--petit" type="button"
                        on:click=move |_| editor.set(Some(Editor::Session(session.clone())))>
                        {tr!("front.anchorForm.choose")}
                    </button>
                }) />
        }
    };
    view! {
        <Sheet title=tr!("front.anchorForm.workspace") on_close=close actions=move || view! {
            <button type="button" class="vw-bouton" on:click=move |_| close.run(())>{tr!("ui.cancel")}</button>
        }>
            <div class="vw-feuille-corps">
                {move || match sessions.state.get() {
                    Answer::Waiting => view! {<RowsToCome rows=2 />}.into_any(),
                    Answer::Failed(why) => view! {
                        <TryAgain title=tr!("ui.errorState.title") why=why again=Callback::new(move |()| sessions.again()) />
                    }.into_any(),
                    Answer::Ready(list) if list.items.is_empty() => view! {
                        <Empty title=tr!("front.anchorForm.none") />
                    }.into_any(),
                    Answer::Ready(list) => {
                        let more = list.items.len() < list.total;
                        view! {
                            <Rows>{list.items.into_iter().map(row).collect_view()}</Rows>
                            {more.then(|| view! { <More list=sessions /> })}
                        }.into_any()
                    }
                }}
            </div>
        </Sheet>
    }
}

#[component]
fn Edit(
    session: SessionSeen,
    target: Target,
    close: Callback<()>,
    refresh: Callback<()>,
) -> impl IntoView {
    let label = title(&session);
    let id = session.id;
    let live = live::using();
    let current = reading(move || {
        live.follow(EntityType::ChatSession);
        read(id, target)
    });
    let busy = RwSignal::new(false);
    let error = RwSignal::new(None::<String>);
    let removing = RwSignal::new(None::<Current>);
    let notices = use_notices();
    let save = Callback::new(move |(before, action): (Current, Action)| {
        if busy.get_untracked() || current.state.get_untracked() != Answer::Ready(before) {
            return;
        }
        busy.set(true);
        error.set(None);
        removing.set(None);
        leptos::task::spawn_local(async move {
            let result = apply(before, target, action).await;
            // A rejected second PATCH can leave both roles on the anchor.
            refresh.try_run(());
            if busy.is_disposed() {
                return;
            }
            let message = match result {
                Ok(true) => {
                    notices.done(tr!("front.anchorForm.saved"));
                    close.run(());
                    return;
                }
                Ok(false) => tr!("front.anchorForm.unverified"),
                Err(Failure::Refused { status: 409, .. }) => tr!("front.anchorForm.conflict"),
                Err(why) => why.said(),
            };
            // Never replay over a conflict or a partial change. Require a
            // fresh read before enabling another deliberate action.
            current.state.set(Answer::Waiting);
            current.again();
            error.set(Some(message));
            busy.set(false);
        });
    });
    let actions = move |before: Current| {
        if before.origin {
            return view! { <p class="po-hint">{tr!("front.anchorForm.origin")}</p> }.into_any();
        }
        if before.id.is_none() && before.full {
            return view! { <p class="po-hint">{tr!("front.anchorForm.full")}</p> }.into_any();
        }
        let (action, label) = match (before.id, before.focus) {
            (None, _) => (Action::Link, tr!("front.anchorForm.add")),
            (_, true) => (Action::Mention, tr!("front.anchorForm.mention")),
            (_, false) => (Action::Focus, tr!("front.anchorForm.focus")),
        };
        let capped = !before.focus && before.focus_full;
        view! {
            {capped.then(|| view! {<p class="po-hint">{tr!("front.anchorForm.limit")}</p>})}
            <div class="po-row-facts">
                <button type="button" class="vw-bouton" disabled=move || busy.get() || capped
                    on:click=move |_| save.run((before, action))>{label}</button>
                {before.id.is_some().then(|| view! {
                    <button type="button" class="vw-bouton vw-bouton--fantome" disabled=busy
                        on:click=move |_| removing.set(Some(before))>{tr!("front.anchorForm.unlink")}</button>
                })}
            </div>
            {move || (removing.get() == Some(before)).then(|| view! {
                <p class="po-sheet-text">{tr!("front.anchorForm.confirm")}</p>
                <button type="button" class="vw-bouton vw-bouton--danger" disabled=busy
                    on:click=move |_| save.run((before, Action::Remove))>{tr!("front.anchorForm.unlink")}</button>
            })}
        }.into_any()
    };
    view! {
        <Sheet title=tr!("front.anchorForm.manage") on_close=close actions=move || view! {
            <button type="button" class="vw-bouton" on:click=move |_| close.run(())>{tr!("ui.close")}</button>
        }>
            <div class="vw-feuille-corps">
                <p class="po-sheet-text"><bdi>{label}</bdi></p>
                {move || error.get().map(|message| view! {<p role="alert" class="vw-champ-erreur">{message}</p>})}
                {move || match current.get() {
                    Answer::Waiting => view! {<RowsToCome rows=1 />}.into_any(),
                    Answer::Failed(why) => view! {
                        <TryAgain title=tr!("ui.errorState.title") why=why again=Callback::new(move |()| current.again()) />
                    }.into_any(),
                    Answer::Ready(before) => actions(before),
                }}
            </div>
        </Sheet>
    }
}

#[component]
pub(super) fn Manage(
    of: &'static str,
    id: Uuid,
    editor: RwSignal<Option<Editor>>,
    refresh: Callback<()>,
) -> impl IntoView {
    let target = Target { kind: of, id };
    let close = Callback::new(move |()| editor.set(None));
    move || {
        editor.get().map(|mode| match mode {
            Editor::Choose => view! { <Choose editor=editor close=close /> }.into_any(),
            Editor::Session(session) => {
                view! { <Edit session=session target=target close=close refresh=refresh /> }
                    .into_any()
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SESSION: Uuid = Uuid::from_u128(1);
    const TARGET: Target = Target {
        kind: "task",
        id: Uuid::from_u128(2),
    };
    const ANCHOR: Uuid = Uuid::from_u128(3);

    fn set(roles: &[&str]) -> AnchorSet {
        let mut anchors = Vec::new();
        if !roles.is_empty() {
            anchors.push(json!({
                "session_id": SESSION, "target_type":TARGET.kind, "target_id":TARGET.id,
                "roles":roles, "id":ANCHOR, "version":3
            }));
        }
        serde_json::from_value(json!({"session_id":SESSION, "version":17, "anchors":anchors}))
            .unwrap()
    }

    #[test]
    fn focus_creation_uses_the_current_entity_and_set_version() {
        let before = set(&[]).current(SESSION, TARGET).unwrap();
        let steps = before.steps(Action::Link, TARGET).unwrap();
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].method, Method::POST);
        assert_eq!(
            steps[0].path,
            format!("/api/chat/sessions/{SESSION}/anchors")
        );
        assert_eq!(
            steps[0].body,
            Some(json!({
                "target_type":"task", "target_id":TARGET.id, "roles":["focus"]
            }))
        );
        assert!(before.steps(Action::Remove, TARGET).is_none());
        let shown = set(&["focus"]).current(SESSION, TARGET).unwrap();
        assert_eq!(shown.version, 17);
        assert!(shown.steps(Action::Link, TARGET).is_none());
        assert!(shown.confirms(Action::Link, ANCHOR, 17));
        assert!(!shown.confirms(Action::Link, ANCHOR, 18));
        assert!(!shown.confirms(Action::Link, Uuid::nil(), 17));
    }

    #[test]
    fn a_focus_alone_gets_mention_before_losing_focus() {
        let focused = set(&["focus"]).current(SESSION, TARGET).unwrap();
        let steps = focused.steps(Action::Mention, TARGET).unwrap();
        assert_eq!(steps.len(), 2);
        for step in &steps {
            assert_eq!(step.method, Method::PATCH);
            assert_eq!(
                step.path,
                format!("/api/chat/sessions/{SESSION}/anchors/{ANCHOR}")
            );
        }
        assert_eq!(
            steps[0].body,
            Some(json!({"action":"promote","role":"mention"}))
        );
        assert_eq!(
            steps[1].body,
            Some(json!({"action":"demote","role":"focus"}))
        );
        let both = set(&["mention", "focus"]).current(SESSION, TARGET).unwrap();
        assert_eq!(both.steps(Action::Mention, TARGET).unwrap().len(), 1);
        assert!(!both.confirms(Action::Mention, ANCHOR, 17));
        let mention = set(&["mention"]).current(SESSION, TARGET).unwrap();
        assert!(mention.confirms(Action::Mention, ANCHOR, 17));
        assert_eq!(
            mention.steps(Action::Focus, TARGET).unwrap()[0].body,
            Some(json!({"action":"promote","role":"focus"}))
        );
    }

    #[test]
    fn only_a_removable_anchor_has_a_bodyless_delete() {
        let origin = set(&["origin", "focus"]).current(SESSION, TARGET).unwrap();
        for action in [Action::Link, Action::Focus, Action::Mention, Action::Remove] {
            assert!(origin.steps(action, TARGET).is_none());
        }
        let other = set(&["mention"]).current(SESSION, TARGET).unwrap();
        let steps = other.steps(Action::Remove, TARGET).unwrap();
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].method, Method::DELETE);
        assert_eq!(
            steps[0].path,
            format!("/api/chat/sessions/{SESSION}/anchors/{ANCHOR}")
        );
        assert!(steps[0].body.is_none());
        assert!(!other.confirms(Action::Remove, ANCHOR, 17));
        assert!(
            set(&[])
                .current(SESSION, TARGET)
                .unwrap()
                .confirms(Action::Remove, ANCHOR, 17)
        );
    }

    #[test]
    fn caps_and_confused_sessions_never_generate_a_write() {
        let mut all = set(&["mention"]);
        assert!(all.current(Uuid::nil(), TARGET).is_none());
        for i in 0..3 {
            let mut other = set(&["focus"]).anchors.remove(0);
            other.id = Uuid::from_u128(4 + i);
            other.target_id = Uuid::from_u128(10 + i).to_string();
            all.anchors.push(other);
        }
        let before = all.current(SESSION, TARGET).unwrap();
        assert!(before.steps(Action::Focus, TARGET).is_none());
        assert!(before.steps(Action::Remove, TARGET).is_some());
        let unlinked = Target {
            kind: "decision",
            id: TARGET.id,
        };
        assert!(
            all.current(SESSION, unlinked)
                .unwrap()
                .steps(Action::Link, unlinked)
                .is_none()
        );
        all.anchors[0].session_id = Uuid::nil();
        assert!(all.current(SESSION, TARGET).is_none());
        let mut full = set(&[]);
        for i in 0..50 {
            let mut other = set(&["mention"]).anchors.remove(0);
            other.id = Uuid::from_u128(50 + i);
            other.target_id = Uuid::from_u128(100 + i).to_string();
            full.anchors.push(other);
        }
        assert!(
            full.current(SESSION, TARGET)
                .unwrap()
                .steps(Action::Link, TARGET)
                .is_none()
        );
    }
}
