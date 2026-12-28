//! What a conversation is about, over it: each thing that it is anchored on, in what role, and whether it is still there.
//! One makes it a focus, a mention, or takes it away. A change names the version that one read: one that somebody else
//! changed meanwhile is shown as it is now, and nothing goes over it.

use gloo_net::http::Method;
use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::conversations::{AnchorChanged, AnchorPlaced, AnchorRoleChange, AnchorSet};
use uuid::Uuid;

use super::at;
use crate::api::{self, Failure};
use crate::live;
use crate::pages::conversations::{anchor_state, role};
use crate::reading::{Answer, Reading, reading};
use crate::shell::Here;
use crate::tr;
use crate::ui::{Action, Notices, RowMenu, icon, things, use_notices};

/// So many are what a conversation is really about: the server has no more.
const MOST: usize = 3;
const PROMOTE: &str = "promote";
const DEMOTE: &str = "demote";

fn name(it: &AnchorPlaced) -> String {
    let named = it.snapshot_name.as_deref().map(str::trim);
    let named = named.filter(|it| !it.is_empty()).map(str::to_string);
    named.unwrap_or_else(|| {
        let id = things::short(&it.target_type, &it.target_id);
        let id = if Uuid::parse_str(&id).is_ok() {
            id[..8].to_string()
        } else {
            id
        };
        format!("{} {id}", things::kind_of(&it.target_type))
    })
}

fn has(it: &AnchorPlaced, role: &str) -> bool {
    it.anchor.roles.iter().any(|one| one == role)
}

/// The origin first, then what it is really about.
fn rank(it: &AnchorPlaced) -> usize {
    let ranks = ["origin", "focus"];
    ranks.iter().position(|role| has(it, role)).unwrap_or(2)
}

/// Why it was refused, in the words of whoever looks.
fn refused(why: &Failure) -> String {
    match why.code() {
        Some("anchor_set_version_conflict" | "anchor_version_conflict") => {
            tr!("anchors.notice.conflict")
        }
        Some("focus_cap_reached") => tr!("anchors.notice.focusCap", max = MOST),
        Some("session_cap_reached") => tr!("anchors.notice.sessionCap"),
        Some("origin_immutable") => tr!("anchors.notice.originImmutable"),
        Some("agent_cannot_focus" | "agent_role_forbidden") => {
            tr!("anchors.notice.agentForbidden")
        }
        _ => tr!("anchors.notice.refused", reason = why.said()),
    }
}

/// What is read of them, and what changes it.
#[derive(Clone, Copy)]
struct Changes {
    id: Uuid,
    read: Reading<AnchorSet>,
    notices: Notices,
    busy: RwSignal<bool>,
}

impl Changes {
    /// Does `changes`, one after the other, each on the version that the one before left; then says it.
    fn does(
        self,
        it: &AnchorPlaced,
        changes: Vec<(Method, Option<AnchorRoleChange>)>,
        done: String,
    ) {
        let Some(version) = self.read.state.with_untracked(|all| match all {
            Answer::Ready(all) => Some(all.version),
            _ => None,
        }) else {
            return;
        };
        if self.busy.get_untracked() {
            return;
        }
        self.busy.set(true);
        let path = format!("{}/anchors/{}", at(self.id), it.anchor.id);
        leptos::task::spawn_local(async move {
            let mut said = Ok(AnchorChanged { version });
            for (method, with) in changes {
                let Ok(AnchorChanged { version }) = said else {
                    break;
                };
                said = api::write_if(method, &path, version, with.as_ref()).await;
            }
            match said {
                Ok(_) => self.notices.done(done),
                Err(why) => self.notices.but(refused(&why)),
            }
            if self.busy.try_set(false).is_none() {
                self.read.again();
            }
        });
    }
}

#[component]
pub fn Anchors(id: Uuid) -> impl IntoView {
    let (here, live, notices) = (Here::using(), live::using(), use_notices());
    let read = reading(move || {
        live.follow_anchors();
        async move { api::get::<AnchorSet>(&format!("{}/anchors", at(id))).await }
    });
    let set = Changes {
        id,
        read,
        notices,
        busy: RwSignal::new(false),
    };
    let all = Memo::new(move |_| {
        let mut all = read.ready().map(|it| it.anchors).unwrap_or_default();
        all.sort_by_key(rank);
        all
    });
    let unfolded = RwSignal::new(false);
    let one = move |it: AnchorPlaced| {
        let (named, kind) = (name(&it), things::kind_of(&it.target_type));
        let is_gone = it.anchor.state == "dangling";
        let to = here.leads_to(&it.target_type, &it.target_id);
        let to = Signal::derive(move || to.get().filter(|_| !is_gone));
        let drawing = things::drawing_of(&it.target_type);
        let is_origin = has(&it, "origin");
        let roles = it
            .anchor
            .roles
            .iter()
            .map(|it| role(it))
            .collect::<Vec<_>>()
            .join(" · ");
        let by = match it.by.as_str() {
            "user" => tr!("anchors.by.user"),
            "agent" => tr!("anchors.by.agent"),
            _ => tr!("anchors.by.system"),
        };
        let (tone, state) = anchor_state(&it.anchor.state);
        let label = {
            let named = named.clone();
            move || view! { {icon(drawing)}<span class="po-unseen">{kind.clone()}" "</span><bdi>{named.clone()}</bdi> }
        };
        let title = view! {
            <Show when=move || to.read().is_some() fallback={ let label = label.clone(); move || view! { <span class="po-anchor-name" class:po-anchor-name--gone=is_gone>{label()}</span> } }>
                <a class="po-anchor-name" href=move || to.get()>{label()}</a>
            </Show>
        };
        let menu = match is_origin {
            true => view! { <span class="po-anchor-fixed" title=tr!("anchors.bar.originFixed")>{icon(lu::LuLock)}</span> }.into_any(),
            false => {
                let kept = StoredValue::new(it.clone());
                let is_focus = has(&it, "focus");
                let is_mention = has(&it, "mention");
                let promotes = move || {
                    let focused = all.with_untracked(|all| all.iter().filter(|it| has(it, "focus")).count());
                    if focused >= MOST {
                        return notices.but(tr!("anchors.notice.focusCap", max = MOST));
                    }
                    kept.with_value(|it| {
                        let change = AnchorRoleChange { action: PROMOTE, role: "focus" };
                        set.does(it, vec![(Method::PATCH, Some(change))], tr!("anchors.notice.promoted", name = name(it)));
                    });
                };
                let demotes = move || {
                    // One never stays without a role: it is a mention first.
                    let mut changes = Vec::new();
                    if !is_mention {
                        let change = AnchorRoleChange { action: PROMOTE, role: "mention" };
                        changes.push((Method::PATCH, Some(change)));
                    }
                    let change = AnchorRoleChange { action: DEMOTE, role: "focus" };
                    changes.push((Method::PATCH, Some(change)));
                    kept.with_value(|it| set.does(it, changes, tr!("anchors.notice.demoted", name = name(it))));
                };
                let removes = move || {
                    kept.with_value(|it| set.does(it, vec![(Method::DELETE, None)], tr!("anchors.notice.removed", name = name(it))));
                };
                let role = match is_focus {
                    true => Action::new(tr!("anchors.bar.makeMention"), lu::LuAtSign, demotes),
                    false => Action::new(tr!("anchors.bar.makeFocus"), lu::LuCrosshair, promotes),
                };
                let removes = Action::new(tr!("anchors.bar.remove"), lu::LuTrash2, removes);
                view! { <RowMenu of=named actions=vec![role, removes] /> }.into_any()
            }
        };
        view! {
            <li>
                {title}
                <span class="po-anchor-role" title=by.clone()>{roles}<span class="po-unseen">", "{by.clone()}</span></span>
                <span class=format!("po-status {}", tone.class())>{icon(tone.icon())}{state}</span>
                {menu}
            </li>
        }
    };
    let failed = Memo::new(
        move |_| matches!(&*read.state.read(), Answer::Failed(why) if !why.is_not_there()),
    );
    view! {
        <Show when=move || failed.get()>
            <p class="po-band po-band--cut" role="status">{tr!("anchors.bar.loadFailed")}
                <button type="button" class="po-link" on:click=move |_| read.again()>{tr!("anchors.bar.retry")}</button></p>
        </Show>
        <Show when=move || !all.read().is_empty()>
            <section class="po-anchors" aria-label=tr!("anchors.bar.title")>
                <button type="button" class="po-anchors-line" aria-expanded=move || unfolded.get().to_string()
                    on:click=move |_| unfolded.update(|it| *it = !*it)>
                    {icon(lu::LuChevronRight)}<span>{tr!("anchors.bar.title")}</span><i>{move || all.read().len()}</i>
                    // What it is really about is seen without opening it.
                    <Show when=move || !unfolded.get()>
                        <span class="po-anchors-names">{move || {
                            let all = all.read();
                            all.iter().filter(|it| rank(it) < 2).map(name).collect::<Vec<_>>().join(" · ")
                        }}</span>
                    </Show>
                </button>
                <Show when=move || unfolded.get()>
                    <ul><For each=move || all.get() key=|it| format!("{it:?}") let(it)>{one(it)}</For></ul>
                </Show>
            </section>
        </Show>
    }
}

#[cfg(test)]
mod tests {
    use po_contract::conversations::AnchorSeen;

    use super::*;

    fn placed(roles: &[&str], name: Option<&str>) -> AnchorPlaced {
        AnchorPlaced {
            anchor: AnchorSeen {
                id: Uuid::from_u128(1),
                roles: roles.iter().map(|it| it.to_string()).collect(),
                state: "live".into(),
            },
            target_type: "plan".into(),
            target_id: Uuid::from_u128(7).to_string(),
            by: "user".into(),
            snapshot_name: name.map(str::to_string),
        }
    }

    #[test]
    fn what_it_is_really_about_comes_first() {
        let mut all = [
            placed(&["mention"], None),
            placed(&["mention", "focus"], None),
            placed(&["origin", "mention"], None),
        ];
        all.sort_by_key(rank);
        let first: Vec<_> = all.iter().map(rank).collect();
        assert_eq!(first, [0, 1, 2]);
        assert_eq!(name(&placed(&["focus"], Some(" Le plan "))), "Le plan");
        assert_eq!(name(&placed(&["focus"], Some(" "))), "Plan 00000000");
    }
}
