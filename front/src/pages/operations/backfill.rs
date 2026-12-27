//! Both jobs affect every project. Keep the scope visible at confirmation,
//! and never let a late cancellation target the next run of the same kind.
use super::*;
use crate::ui::Form;
use std::time::Duration;

#[component]
fn Command(
    kind: &'static str,
    title: String,
    current: op::Job,
    read: Reading<op::Job>,
) -> impl IntoView {
    let open = RwSignal::new(false);
    let busy = RwSignal::new(false);
    let notices = use_notices();
    let running = current.status == "running";
    let action = if running {
        tr!("front.backfill.stop")
    } else {
        tr!("front.backfill.start")
    };
    let allowed = match current.status.as_str() {
        "running" => current.started_at.is_some(),
        "idle" | "cancelled" | "failed" | "completed" => true,
        _ => false,
    };
    let current = StoredValue::new(current);
    let save = move || {
        if !allowed || busy.get_untracked() {
            return;
        }
        busy.set(true);
        let at = format!("/api/admin/backfill-{kind}");
        let before = current.get_value();
        leptos::task::spawn_local(async move {
            let result = if let Some(started) = before.started_at.filter(|_| running) {
                let at = format!("{at}?started_at={}", encoded(&started));
                api::change(Method::DELETE, &at, None::<&()>).await
            } else {
                api::change(Method::POST, &at, Some(&serde_json::json!({}))).await
            };
            if busy.is_disposed() {
                return;
            }
            busy.set(false);
            open.set(false);
            if let Err(why) = result {
                notices.failed(why.said());
            }
            read.again();
        });
    };
    view! {
        <button type="button" class="vw-bouton" disabled=move || !allowed || busy.get() on:click=move |_|open.set(true)>{action.clone()}</button>
        <Show when=move ||open.get()>
            <Form title=title.clone() save=action.clone() open=open busy=busy on_save=save>
                <p>{tr!("front.ops.global")}</p>
                <p>{if running { tr!("front.backfill.stopHelp") } else { tr!("front.backfill.startHelp") }}</p>
            </Form>
        </Show>
    }
}

pub(super) fn job(name: String, kind: &'static str) -> impl IntoView {
    let read = load::<op::Job>(
        format!("/api/admin/backfill-{kind}/status"),
        &[EntityType::Project],
    );
    let title = name.clone();
    let admin = super::super::settings::administrator();
    let body = show(read, move |it| {
        // The API acknowledges the start before the worker completes. Poll only
        // while this view owns a running job. Cleanup also covers navigation.
        if it.status == "running"
            && let Ok(timer) =
                set_interval_with_handle(move || read.again(), Duration::from_secs(2))
        {
            on_cleanup(move || timer.clear());
        }
        let progress = it.progress.as_ref().map(|p| {
            format!(
                "{}/{} · {} {}",
                p.processed,
                p.total,
                p.errors,
                tr!("front.ops.errors")
            )
        });
        let name = title.clone();
        let status = it.status.clone();
        let error = it.error.clone().unwrap_or_default();
        view! {<Rows><Row title=status says=error facts=ViewFnOnce::from(move ||view!{
            {progress}
            {admin.then(||view!{<Command kind=kind title=name current=it read=read />})}
        }) /></Rows>}
        .into_any()
    });
    view! {<div data-backfill=kind><Section title=name action=ViewFnOnce::from(move ||refresh(read))>{body}</Section></div>}
}
