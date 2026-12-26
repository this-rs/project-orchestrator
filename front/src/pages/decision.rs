use gloo_net::http::Method;
use icondata_core::Icon;
use icondata_lu as lu;
use leptos::prelude::*;
use leptos_router::hooks::{use_navigate, use_params_map};
use po_contract::conversations::{AnchorSeen, Anchored, AnchoredPage};
use po_contract::decisions::{
    AffectsRelation, DecisionChange, DecisionNode, DecisionStatus, DecisionTimelineEntry,
};
use po_contract::events::EntityType;
use serde::Serialize;
use uuid::Uuid;

use super::decisions::{change_status, title_of};
use crate::api::{self, encoded, with_query};
use crate::live;
use crate::moment::{Moment, in_full};
use crate::nav::{self, Concept};
use crate::reading::{Answer, Reading, reading};
use crate::shell::Here;
use crate::ui::{
    Action, Choice, Confirm, Empty, Fact, Facts, Field, Page, Prose, RelativeTime, Row, RowMenu,
    Rows, RowsToCome, Section, Select, Sheet, Status, StatusChoice, TextArea, Tone, TryAgain, icon,
    use_notices, words,
};
use crate::{tr, trn};

/// One decision: why, instead of what, what it changes, and what took its place.
#[component]
pub fn Decision() -> impl IntoView {
    let (here, live) = (Here::using(), live::using());
    let params = use_params_map();
    let id = Memo::new(move |_| params.read().get("id").unwrap_or_default());
    let decision = reading(move || {
        live.follow(EntityType::Decision);
        let at = format!("/api/decisions/{}", encoded(&id.read()));
        async move { api::get::<DecisionNode>(&at).await }
    });
    // The path says what it is called.
    Effect::new(move |_| here.thing.set(decision.ready().map(|it| title_of(&it))));
    on_cleanup(move || here.thing.set(None));

    // The page stays while the decision is read again: what one has unfolded, or is typing, is kept.
    let known = Memo::new(move |_| match decision.get() {
        Answer::Waiting => Known::Waiting,
        Answer::Ready(it) => Known::There(it.id),
        Answer::Failed(why) => Known::No(why),
    });
    let list = move || Concept::Decisions.at(&here.slug.read());
    move || {
        match known.get() {
        Known::Waiting => view! { <div class="po-page"><RowsToCome rows=3 /></div> }.into_any(),
        Known::No(why) if why.is_not_found() || matches!(why, api::Failure::Refused { status: 400 | 422, .. }) => view! {
            <Page title=tr!("siteKnowledge.decision.notFound")>
                <Empty title=tr!("siteKnowledge.shared.notFoundHint") action=ViewFnOnce::from(move || view! {
                    <a class="vw-bouton" href=list>{tr!("siteKnowledge.decision.backToDecisions")}</a>
                }) />
            </Page>
        }
        .into_any(),
        Known::No(why) => {
            let again = Callback::new(move |()| decision.again());
            view! { <TryAgain title=tr!("siteKnowledge.decision.loadFailedTitle") why=why again=again /> }.into_any()
        }
        Known::There(id) => view! { <Whole id=id decision=decision /> }.into_any(),
    }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Known {
    Waiting,
    There(Uuid),
    No(api::Failure),
}

#[component]
fn Whole(id: Uuid, decision: Reading<DecisionNode>) -> impl IntoView {
    let (here, live, notices) = (Here::using(), live::using(), use_notices());
    let last = StoredValue::new(None::<DecisionNode>);
    // What is known of it. It is there: this part of the page is only drawn with it.
    let it = Memo::new(move |_| {
        if let Some(now) = decision.ready() {
            last.set_value(Some(now));
        }
        last.get_value()
    });
    let of = move |what: fn(&DecisionNode) -> String| {
        move || it.read().as_ref().map(what).unwrap_or_default()
    };
    let affects = reading(move || {
        live.follow(EntityType::Decision);
        async move { api::get::<Vec<AffectsRelation>>(&format!("/api/decisions/{id}/affects")).await }
    });

    let status = Signal::derive(move || {
        it.read()
            .as_ref()
            .map_or(DecisionStatus::Proposed, |it| it.status.clone())
    });
    let choose = Callback::new(move |chosen: DecisionStatus| {
        change_status(notices, id, chosen.clone(), move || decision.again());
        decision.amend(move |it| it.status = chosen);
    });
    let go = StoredValue::new_local(use_navigate());
    let delete = move || {
        let to = format!(
            "/workspace/{}/decisions",
            encoded(&here.slug.get_untracked())
        );
        leptos::task::spawn_local(async move {
            match api::change(Method::DELETE, &format!("/api/decisions/{id}"), None::<&()>).await {
                Ok(()) => {
                    notices.done(tr!("siteKnowledge.decisions.deleted"));
                    go.try_with_value(|go| go(&to, Default::default()));
                }
                Err(why) => notices.failed(why.said()),
            }
        });
    };
    let (edits, adds) = (RwSignal::new(false), RwSignal::new(false));
    let copy = move || {
        leptos::task::spawn_local(async move {
            let written = window().navigator().clipboard().write_text(&id.to_string());
            match wasm_bindgen_futures::JsFuture::from(written).await {
                Ok(_) => notices.done(tr!("siteKnowledge.decision.copied")),
                Err(_) => notices.failed(tr!("siteKnowledge.decision.copyFailed")),
            }
        });
    };
    let actions = move || {
        let mut delete = Action::new(tr!("siteKnowledge.shared.delete"), lu::LuTrash2, delete);
        delete.confirm = Some(Confirm {
            title: tr!("siteKnowledge.decision.deleteTitle"),
            what_happens: tr!("siteKnowledge.decision.deleteDescription"),
        });
        vec![
            Action::new(tr!("siteKnowledge.shared.edit"), lu::LuPencil, move || {
                edits.set(true)
            }),
            Action::new(tr!("siteKnowledge.shared.copyId"), lu::LuCopy, copy),
            delete,
        ]
    };
    let facts = move || {
        let it = it.get()?;
        let aside = it.alternatives.len();
        let changed = affects.ready().map_or(0, |all| all.len());
        Some(view! {
            {it.chosen_option.filter(|it| !it.is_empty()).map(|chosen| view! {
                <Fact drawing=lu::LuCircleCheck title=tr!("siteKnowledge.decisions.chosen", option = chosen) says=chosen.clone() />
            })}
            {(!it.decided_by.is_empty()).then(|| view! { <Fact says=tr!("siteKnowledge.shared.by", who = it.decided_by) /> })}
            <RelativeTime ms=it.decided_at.timestamp_millis() before=format!("{} ", tr!("siteKnowledge.decision.decided")) />
            {(aside > 0).then(|| view! {
                <Fact says=trn!("siteKnowledge.decisions.alternatives.one", "siteKnowledge.decisions.alternatives.other", aside) />
            })}
            {(changed > 0).then(|| view! {
                <Fact says=trn!("siteKnowledge.decision.affectsCount.one", "siteKnowledge.decision.affectsCount.other", changed) />
            })}
        })
    };
    let rationale = Signal::derive(of(|it| it.rationale.clone()));
    // Its first line is its title: it is not said twice.
    let more = Signal::derive(of(|it| {
        let is_its_title = words::title(&it.description).as_deref() == Some(it.description.trim());
        if is_its_title {
            String::new()
        } else {
            it.description.clone()
        }
    }));
    let alternatives = move || {
        it.read()
            .as_ref()
            .map(|it| it.alternatives.clone())
            .unwrap_or_default()
    };
    let chosen = of(|it| it.chosen_option.clone().unwrap_or_default());
    let list = move || Concept::Decisions.at(&here.slug.read());
    Effect::new(move |_| crate::ui::named(of(title_of)()));

    view! {
        <article class="po-page">
            <header class="po-thing">
                <a class="po-parent" href=list>{icon(Concept::Decisions.icon())}{Concept::Decisions.name()}</a>
                <div>
                    <h1><bdi>{of(title_of)}</bdi></h1>
                    <RowMenu of=Signal::derive(of(title_of)) actions=actions() />
                </div>
                <div class="po-row-facts"><StatusChoice status=status on_choice=choose />{facts}</div>
            </header>
            <Show when=move || status.get() == DecisionStatus::Superseded>
                <p class="po-notice po-tone--warning">{icon(lu::LuArrowRightLeft)}<span>{tr!("siteKnowledge.decision.superseded")}</span></p>
            </Show>

            <Section title=tr!("siteKnowledge.decision.context")>
                <div class="po-card">
                    <Show when=move || !more.read().is_empty()>
                        <h3>{tr!("siteKnowledge.decision.description")}</h3>
                        <Prose text=more />
                    </Show>
                    <h3>{tr!("siteKnowledge.decision.rationale")}</h3>
                    <Show when=move || !rationale.read().trim().is_empty()
                        fallback=|| view! { <p class="po-low">{tr!("siteKnowledge.decision.noRationale")}</p> }>
                        <Prose text=rationale />
                    </Show>
                </div>
            </Section>

            <Section title=tr!("siteKnowledge.decision.alternatives") says=tr!("siteKnowledge.decision.alternativesDescription")
                count=Signal::derive(move || Some(alternatives().len()))>
                {move || {
                    let (all, chosen) = (alternatives(), chosen());
                    if all.is_empty() {
                        return view! { <Empty title=tr!("siteKnowledge.decision.noAlternatives") /> }.into_any();
                    }
                    view! {
                        <Rows label=tr!("siteKnowledge.decision.alternativesAria")>
                            {all.into_iter().map(|one| view! { <Alternative chosen=one == chosen says=one /> }).collect_view()}
                        </Rows>
                    }
                    .into_any()
                }}
            </Section>

            <Changes id=id affects=affects on_add=Callback::new(move |()| adds.set(true)) />
            <TimeLine id=id decision=it />
            <Conversations id=id />

            <Section title=tr!("siteKnowledge.decision.details")>
                {move || it.get().map(|it| {
                    let when = in_full(&Moment::at(it.decided_at.timestamp_millis()));
                    let id = view! { <code>{it.id.to_string()}</code> };
                    view! {
                        <Facts items=vec![
                            (tr!("siteKnowledge.decision.decidedByLabel"), it.decided_by.into_any()),
                            (tr!("siteKnowledge.decision.decidedLabel"), when.into_any()),
                            (tr!("siteKnowledge.decision.idLabel"), id.into_any()),
                        ] />
                    }
                })}
            </Section>
        </article>
        <Show when=move || edits.get()>
            {move || it.get_untracked().map(|it| view! { <Edit it=it decision=decision open=edits /> })}
        </Show>
        <Show when=move || adds.get()><AddChange id=id affects=affects open=adds /></Show>
    }
}

#[component]
fn Alternative(chosen: bool, says: String) -> impl IntoView {
    let tone = if chosen { Tone::Success } else { Tone::Neutral };
    view! {
        <Row title=says
            leading=ViewFnOnce::from(move || view! { <span class=tone.class()>{icon(tone.icon())}</span> })
            trailing=ViewFnOnce::from(move || chosen.then(|| view! {
                <span class=tone.class()>{tr!("siteKnowledge.decision.chosenTag")}</span>
            })) />
    }
}

// ============================================================================
// What it changes
// ============================================================================

fn drawing_of(kind: &str) -> Icon {
    match kind.to_ascii_lowercase().as_str() {
        "file" => lu::LuFileCode,
        "function" => lu::LuSquareFunction,
        "struct" | "trait" | "enum" => lu::LuBraces,
        "task" => lu::LuSquareCheck,
        "plan" => lu::LuClipboardList,
        "note" => lu::LuFileText,
        _ => lu::LuBox,
    }
}

fn kind_of(wire: String) -> String {
    match wire.as_str() {
        "File" => tr!("forms.entityType.file"),
        "Function" => tr!("forms.entityType.function"),
        "Struct" => tr!("forms.entityType.struct"),
        "Trait" => tr!("forms.entityType.trait"),
        _ => wire,
    }
}

#[component]
fn Changes(
    id: Uuid,
    affects: Reading<Vec<AffectsRelation>>,
    on_add: Callback<()>,
) -> impl IntoView {
    let (here, notices) = (Here::using(), use_notices());
    let add = move || {
        view! {
            <button type="button" class="vw-bouton vw-bouton--fantome vw-bouton--petit" on:click=move |_| on_add.run(())>
                {icon(lu::LuPlus)}{tr!("siteKnowledge.decision.add")}
            </button>
        }
    };
    let row = move |it: AffectsRelation| {
        let name = it
            .entity_name
            .clone()
            .unwrap_or_else(|| it.entity_id.clone());
        let (kind, thing) = (it.entity_type.clone(), it.entity_id.clone());
        let unlink = move || {
            let at = format!("/api/decisions/{id}/affects");
            let at = with_query(
                &at,
                &[("entity_type", Some(&kind)), ("entity_id", Some(&thing))],
            );
            leptos::task::spawn_local(async move {
                match api::change(Method::DELETE, &at, None::<&()>).await {
                    Ok(()) => {
                        affects.again();
                        notices.done(tr!("siteKnowledge.decision.linkRemoved"));
                    }
                    Err(why) => notices.failed(why.said()),
                }
            });
        };
        let unlink = Action::new(tr!("siteKnowledge.decision.unlink"), lu::LuUnlink, unlink)
            .once_sure(
                tr!("siteKnowledge.decision.unlinkTitle"),
                tr!("siteKnowledge.decision.unlinkDescription", name = name),
            );
        let (drawing, href) = (
            drawing_of(&it.entity_type),
            nav::of_entity(&here.slug.read(), &it.entity_type, &it.entity_id),
        );
        let is_named = it
            .entity_name
            .as_ref()
            .is_some_and(|name| *name != it.entity_id);
        let menu_of = name.clone();
        view! {
            <Row title=name href=href says=it.impact_description.unwrap_or_default()
                leading=ViewFnOnce::from(move || icon(drawing))
                facts=ViewFnOnce::from(move || view! {
                    <Fact says=kind_of(it.entity_type) />{is_named.then(|| view! { <code>{it.entity_id}</code> })}
                })
                menu=ViewFnOnce::from(move || view! { <RowMenu of=menu_of actions=vec![unlink] /> }) />
        }
    };
    view! {
        <Section title=tr!("siteKnowledge.decision.affects") says=tr!("siteKnowledge.decision.affectsDescription")
            count=Signal::derive(move || affects.ready().map(|all| all.len())) action=ViewFnOnce::from(add)>
            {move || match affects.get() {
                Answer::Waiting => view! { <RowsToCome rows=1 /> }.into_any(),
                Answer::Failed(why) => {
                    let again = Callback::new(move |()| affects.again());
                    view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
                }
                Answer::Ready(all) if all.is_empty() => view! {
                    <Empty title=tr!("siteKnowledge.decision.noAffects") says=tr!("siteKnowledge.decision.noAffectsDescription") />
                }.into_any(),
                Answer::Ready(all) => view! {
                    <Rows label=tr!("siteKnowledge.decision.affectsAria")>{all.into_iter().map(row).collect_view()}</Rows>
                }.into_any(),
            }}
        </Section>
    }
}

/// What a decision changes, as it is asked for.
#[derive(Serialize)]
struct Change {
    entity_type: String,
    entity_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    impact_description: Option<String>,
}

#[component]
fn AddChange(
    id: Uuid,
    affects: Reading<Vec<AffectsRelation>>,
    open: RwSignal<bool>,
) -> impl IntoView {
    let notices = use_notices();
    let (kind, thing, impact) = (
        RwSignal::new("File".to_string()),
        RwSignal::new(String::new()),
        RwSignal::new(String::new()),
    );
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let kinds = vec![
        Choice::new("File", tr!("forms.entityType.file")),
        Choice::new("Function", tr!("forms.entityType.function")),
        Choice::new("Struct", tr!("forms.entityType.struct")),
        Choice::new("Trait", tr!("forms.entityType.trait")),
    ];
    let save = move || {
        let entity_id = thing.read_untracked().trim().to_string();
        if entity_id.is_empty() {
            return wrong.set(Some(tr!("forms.error.required")));
        }
        busy.set(true);
        let change = Change {
            entity_type: kind.get_untracked(),
            entity_id,
            impact_description: Some(impact.read_untracked().trim().to_string())
                .filter(|it| !it.is_empty()),
        };
        leptos::task::spawn_local(async move {
            match api::change(
                Method::POST,
                &format!("/api/decisions/{id}/affects"),
                Some(&change),
            )
            .await
            {
                Ok(()) => {
                    affects.again();
                    notices.done(tr!("siteKnowledge.decision.affectAdded"));
                    open.try_set(false);
                }
                Err(why) => {
                    wrong.try_set(Some(why.said()));
                    busy.try_set(false);
                }
            }
        });
    };
    view! {
        <Form title=tr!("siteKnowledge.decision.addAffectTitle") save=tr!("siteKnowledge.decision.add") open=open busy=busy on_save=save>
            <Select label=tr!("forms.field.entityType") choices=kinds value=kind titled=true />
            <Field label=tr!("forms.field.entity") hint="src/api/handlers.rs" value=thing error=wrong autofocus=true />
            <TextArea label=tr!("forms.field.impact") hint=tr!("forms.placeholder.impact") value=impact />
        </Form>
    }
}

/// A sheet that one fills, and saves or leaves.
#[component]
fn Form(
    #[prop(into)] title: String,
    #[prop(into)] save: String,
    open: RwSignal<bool>,
    busy: RwSignal<bool>,
    on_save: impl Fn() + Send + 'static,
    children: Children,
) -> impl IntoView {
    let close = Callback::new(move |()| open.set(false));
    let submit = move |event: web_sys::SubmitEvent| {
        event.prevent_default();
        if !busy.get_untracked() {
            on_save();
        }
    };
    const FORM: &str = "po-form";
    view! {
        <Sheet title=title on_close=close actions=move || view! {
            <button type="button" class="vw-bouton vw-bouton--fantome" on:click=move |_| close.run(())>{tr!("ui.cancel")}</button>
            <button type="submit" form=FORM class="vw-bouton vw-bouton--primaire" disabled=busy>{save}</button>
        }>
            <form id=FORM class="po-form" on:submit=submit>{children()}</form>
        </Sheet>
    }
}

#[component]
fn Edit(it: DecisionNode, decision: Reading<DecisionNode>, open: RwSignal<bool>) -> impl IntoView {
    let notices = use_notices();
    let (id, had_chosen) = (it.id, it.chosen_option.is_some());
    let description = RwSignal::new(it.description);
    let rationale = RwSignal::new(it.rationale);
    let chosen = RwSignal::new(it.chosen_option.unwrap_or_default());
    let (wrong, busy) = (RwSignal::new(None), RwSignal::new(false));
    let trimmed = |value: RwSignal<String>| value.read_untracked().trim().to_string();
    let save = move || {
        let says = trimmed(description);
        if says.is_empty() {
            return wrong.set(Some(tr!("forms.error.description")));
        }
        busy.set(true);
        let change = DecisionChange {
            description: Some(says),
            rationale: Some(trimmed(rationale)),
            // Emptied, it is said: left out, it would stay.
            chosen_option: Some(trimmed(chosen)).filter(|it| had_chosen || !it.is_empty()),
            status: None,
        };
        leptos::task::spawn_local(async move {
            match api::change(
                Method::PATCH,
                &format!("/api/decisions/{id}"),
                Some(&change),
            )
            .await
            {
                Ok(()) => {
                    decision.again();
                    notices.done(tr!("siteKnowledge.decision.updated"));
                    open.try_set(false);
                }
                Err(why) => {
                    wrong.try_set(Some(why.said()));
                    busy.try_set(false);
                }
            }
        });
    };
    view! {
        <Form title=tr!("siteKnowledge.decision.editTitle") save=tr!("siteKnowledge.decision.save") open=open busy=busy on_save=save>
            <TextArea label=tr!("forms.field.description") hint=tr!("forms.placeholder.decisionEdit") value=description
                error=wrong autofocus=true />
            <TextArea label=tr!("forms.field.rationale") hint=tr!("forms.placeholder.rationaleEdit") value=rationale rows=6 />
            <Field label=tr!("forms.field.chosenOption") hint=tr!("forms.placeholder.optionExample") value=chosen />
        </Form>
    }
}

// ============================================================================
// What came before, and after
// ============================================================================

#[component]
fn TimeLine(id: Uuid, decision: Memo<Option<DecisionNode>>) -> impl IntoView {
    let (here, live) = (Here::using(), live::using());
    let when = Memo::new(move |_| decision.read().as_ref().map(|it| it.decided_at));
    let entry = reading(move || {
        live.follow(EntityType::Decision);
        // Those of its own instant: the whole timeline would be read for one line of it.
        let at = when.get().map(|when| {
            let when = when.to_rfc3339();
            with_query(
                "/api/decisions/timeline",
                &[("from", Some(&when)), ("to", Some(&when))],
            )
        });
        async move {
            let Some(at) = at else { return Ok(None) };
            let all: Vec<DecisionTimelineEntry> = api::get(&at).await?;
            Ok(all.into_iter().find(|entry| entry.decision.id == id))
        }
    });
    let line = move |entry: DecisionTimelineEntry| {
        let (status, before) = (entry.decision.status.clone(), entry.supersedes_chain.len());
        let ms = entry.decision.decided_at.timestamp_millis();
        let after = entry
            .superseded_by
            .map(|it| Concept::Decisions.one_at(&here.slug.read(), &it.to_string()));
        view! {
            <Rows label=tr!("siteKnowledge.decision.timelineAria")>
                <Row title=title_of(&entry.decision) trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=ms /> })
                    facts=ViewFnOnce::from(move || view! {
                        <span class=format!("po-status {}", status.tone().class())>{icon(status.tone().icon())}{status.word()}</span>
                        {after.map(|at| view! { <a class="po-tone--warning" href=at>{tr!("siteKnowledge.decision.seeNewer")}</a> })}
                        {(before > 0).then(|| view! {
                            <Fact says=trn!("siteKnowledge.decision.supersedes.one", "siteKnowledge.decision.supersedes.other", before) />
                        })}
                    }) />
            </Rows>
        }
    };
    view! {
        <Section title=tr!("siteKnowledge.decision.timeline") says=tr!("siteKnowledge.decision.timelineDescription")
            count=Signal::derive(move || entry.ready().map(|it| usize::from(it.is_some())))>
            {move || match entry.get() {
                Answer::Waiting => view! { <RowsToCome rows=1 /> }.into_any(),
                Answer::Ready(Some(entry)) => line(entry).into_any(),
                Answer::Ready(None) => view! {
                    <Empty title=tr!("siteKnowledge.decision.noTimeline") says=tr!("siteKnowledge.decision.noTimelineDescription") />
                }.into_any(),
                Answer::Failed(why) => {
                    let again = Callback::new(move |()| entry.again());
                    view! { <TryAgain title=tr!("ui.errorState.title") why=why again=again /> }.into_any()
                }
            }}
        </Section>
    }
}

// ============================================================================
// The conversations about it
// ============================================================================

#[component]
fn Conversations(id: Uuid) -> impl IntoView {
    const AT_ONCE: usize = 20;
    let (here, live) = (Here::using(), live::using());
    let most = RwSignal::new(AT_ONCE);
    let page = reading(move || {
        live.follow(EntityType::ChatSession);
        let limit = most.get().min(100).to_string();
        let id = id.to_string();
        let query = [
            ("target_type", Some("decision")),
            ("target_id", Some(&*id)),
            ("limit", Some(&*limit)),
        ];
        let at = with_query("/api/chat/anchored-sessions", &query);
        async move { api::get::<AnchoredPage>(&at).await }
    });
    let role = |role: &String| match role.as_str() {
        "focus" => tr!("anchors.role.focus"),
        "mention" => tr!("anchors.role.mention"),
        "origin" => tr!("anchors.role.origin"),
        _ => role.clone(),
    };
    let row = move |Anchored { session, anchor }: Anchored| {
        let title = session.title.filter(|it| !it.trim().is_empty());
        let title = title.unwrap_or_else(|| tr!("anchors.linked.untitled"));
        let AnchorSeen { roles, state, .. } = anchor;
        let roles = roles.iter().map(role).collect::<Vec<_>>().join(" · ");
        let works = session.activity.is_some_and(|it| it.streaming);
        let ms = session.updated_at.timestamp_millis();
        let (tone, state) = anchor_state(&state);
        view! {
            <Row title=title href=nav::of_entity(&here.slug.read(), "chat_session", &session.id.to_string())
                leading=ViewFnOnce::from(|| icon(lu::LuMessageSquare))
                trailing=ViewFnOnce::from(move || view! { <RelativeTime ms=ms /> })
                facts=ViewFnOnce::from(move || view! {
                    {works.then(|| view! {
                        <span class=format!("po-status {}", Tone::Progress.class())>
                            {icon(Tone::Progress.icon())}{tr!("anchors.linked.active")}
                        </span>
                    })}
                    <Fact says=roles />
                    <span class=format!("po-status {}", tone.class())>{icon(tone.icon())}{state}</span>
                }) />
        }
    };
    view! {
        <Section title=tr!("anchors.linked.title") says=tr!("anchors.linked.description")
            count=Signal::derive(move || page.ready().filter(|page| page.next_cursor.is_none()).map(|page| page.items.len()))>
            {move || match page.get() {
                Answer::Waiting => view! { <RowsToCome rows=2 /> }.into_any(),
                Answer::Failed(why) => {
                    let again = Callback::new(move |()| page.again());
                    view! { <TryAgain title=tr!("anchors.linked.error") why=why again=again /> }.into_any()
                }
                Answer::Ready(page) if page.items.is_empty() => view! { <Empty title=tr!("anchors.linked.empty") /> }.into_any(),
                Answer::Ready(page) => view! {
                    <Rows>{page.items.into_iter().map(row).collect_view()}</Rows>
                    {(page.next_cursor.is_some() && most.get() < 100).then(|| view! {
                        <button type="button" class="vw-bouton po-more" on:click=move |_| most.update(|n| *n += AT_ONCE)>
                            {tr!("anchors.linked.more")}
                        </button>
                    })}
                }.into_any(),
            }}
        </Section>
    }
}

fn anchor_state(state: &str) -> (Tone, String) {
    match state {
        "live" => (Tone::Success, tr!("anchors.state.live")),
        "moved" => (Tone::Info, tr!("anchors.state.moved")),
        "archived" => (Tone::Muted, tr!("anchors.state.archived")),
        "dangling" => (Tone::Danger, tr!("anchors.state.dangling")),
        _ => (Tone::Warning, tr!("anchors.state.unknown")),
    }
}
