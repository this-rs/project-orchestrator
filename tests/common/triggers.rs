//! What starts by itself, on any backend: the triggers of a plan and what they started, the triggers that
//! an event fires, the hooks on a change of status.
//!
//! A store shared by several tests holds the triggers of the others: a list of all of them is read for
//! those of the check.

use chrono::{DateTime, Duration, TimeZone, Utc};
use project_orchestrator::events::trigger::EventTrigger;
use project_orchestrator::lifecycle::*;
use project_orchestrator::neo4j::models::{AlertNode, AlertSeverity, PlanNode};
use project_orchestrator::neo4j::GraphStore;
use project_orchestrator::runner::{
    RunnerState, SignalReservation, Trigger, TriggerAuthor, TriggerFiring, TriggerSource,
    TriggerType,
};
use serde_json::json;
use uuid::Uuid;

fn at(seconds: i64) -> DateTime<Utc> {
    Utc.timestamp_opt(1_700_000_000 + seconds, 0).unwrap()
}

/// A plan of no project.
pub fn a_plan() -> PlanNode {
    PlanNode {
        project_id: None,
        ..super::analysis::a_plan(Uuid::nil())
    }
}

fn an_author(name: &str) -> TriggerAuthor {
    serde_json::from_value(json!({
        "sub": name, "email": format!("{name}@test"), "name": name, "third_party": true,
        "ceiling": "plan", "recorded_at": at(0),
    }))
    .unwrap()
}

fn json_of<T: serde::Serialize>(it: &T) -> serde_json::Value {
    serde_json::to_value(it).unwrap()
}

/// The triggers of a plan: written, listed, stopped, started again, and gone with what they fired.
pub async fn check_the_triggers_of_a_plan(store: &dyn GraphStore) {
    let begun = Utc::now() - Duration::minutes(1);
    let [plan, other] = [a_plan(), a_plan()];
    for plan in [&plan, &other] {
        store.create_plan(plan).await.unwrap();
    }
    let trigger = |plan: &PlanNode, trigger_type, seconds, author| Trigger {
        id: Uuid::new_v4(),
        plan_id: plan.id,
        trigger_type,
        config: json!({"cron": "0 * * * *", "é": [1, 2.5]}),
        enabled: true,
        cooldown_secs: 3600,
        last_fired: None,
        fire_count: 0,
        created_at: at(seconds),
        author,
        disabled_reason: None,
        approved_mark: None,
    };
    let schedule = trigger(&plan, TriggerType::Schedule, 1, Some(an_author("me")));
    let webhook = trigger(&plan, TriggerType::Webhook, 3, None);
    let elsewhere = trigger(&other, TriggerType::Schedule, 2, None);
    for t in [&schedule, &webhook, &elsewhere] {
        let written = store.create_trigger(t).await.unwrap();
        assert_eq!(json_of(&written), json_of(t));
    }
    let read = store.get_trigger(schedule.id).await.unwrap().unwrap();
    assert_eq!(json_of(&read), json_of(&schedule));
    let of_the_plan = |plan: Uuid| async move { store.list_triggers(plan).await.unwrap() };
    let wanted = json!([webhook, schedule]);
    assert_eq!(json_of(&of_the_plan(plan.id).await), wanted);
    let all = |kind: Option<&'static str>| async move {
        let mine = [schedule.id, webhook.id, elsewhere.id];
        let all = store.list_all_triggers(kind).await.unwrap();
        let all = all.iter().map(|t| t.id).filter(|id| mine.contains(id));
        all.collect::<Vec<_>>()
    };
    let (s, w, e) = (schedule.id, webhook.id, elsewhere.id);
    assert_eq!(all(None).await, [w, e, s], "the last written first");
    assert_eq!(all(Some("schedule")).await, [e, s]);
    assert!(all(Some("chat")).await.is_empty());

    // A signal starts one run, then nothing before the trigger has cooled.
    let signal = |key: &'static str, cooldown| store.reserve_trigger_signal(s, key, cooldown);
    assert_eq!(signal("a", 0).await.unwrap(), SignalReservation::Reserved);
    assert_eq!(signal("a", 0).await.unwrap(), SignalReservation::Duplicate);
    assert_eq!(signal("b", 60).await.unwrap(), SignalReservation::Cooldown);
    assert_eq!(signal("b", 0).await.unwrap(), SignalReservation::Reserved);
    let nobody = store.reserve_trigger_signal(Uuid::new_v4(), "a", 0).await;
    assert_eq!(nobody.unwrap(), SignalReservation::Duplicate);

    // What it fired, the last first.
    let run = RunnerState::new(Uuid::new_v4(), plan.id, 1, TriggerSource::Manual);
    store.create_plan_run(&run).await.unwrap();
    let firing = |seconds, plan_run_id: Option<Uuid>| TriggerFiring {
        id: Uuid::new_v4(),
        trigger_id: s,
        plan_run_id,
        fired_at: at(seconds),
        source_payload: plan_run_id.map(|_| json!({"n": 1})),
        start_error: plan_run_id.is_none().then(|| "no task".to_string()),
    };
    let (started, failed) = (firing(10, Some(run.run_id)), firing(20, None));
    for f in [&failed, &started] {
        store.record_trigger_firing(f).await.unwrap();
    }
    let fired = |limit| store.list_trigger_firings(s, limit);
    assert_eq!(json_of(&fired(10).await.unwrap()), json!([failed, started]));
    assert_eq!(json_of(&fired(1).await.unwrap()), json!([failed]));
    let read = store.get_trigger(s).await.unwrap().unwrap();
    assert_eq!(read.fire_count, 2);
    assert!(read.last_fired.unwrap() > begun, "dated by the signal");

    // Stopped, for a reason or for none, then started by somebody else.
    let mut wanted = read;
    for reason in [Some("author_revoked"), None] {
        let stopped = store.disable_trigger(s, reason).await.unwrap().unwrap();
        wanted.enabled = false;
        wanted.disabled_reason = reason.map(str::to_string);
        assert_eq!(json_of(&stopped), json_of(&wanted));
    }
    store.disable_trigger(s, Some("again")).await.unwrap();
    let you = an_author("you");
    let enabled = store.enable_trigger_as(s, &you).await.unwrap().unwrap();
    (wanted.enabled, wanted.disabled_reason) = (true, None);
    wanted.author = Some(you.clone());
    assert_eq!(json_of(&enabled), json_of(&wanted));
    let read = store.get_trigger(s).await.unwrap().unwrap();
    assert_eq!(json_of(&read), json_of(&wanted));
    let nobody = Uuid::new_v4();
    assert!(store.disable_trigger(nobody, None).await.unwrap().is_none());
    let enabled = store.enable_trigger_as(nobody, &you).await.unwrap();
    assert!(enabled.is_none());

    // It goes with what it fired: its identifier has no history any more, and its signals neither.
    store.delete_trigger(s).await.unwrap();
    store.delete_trigger(nobody).await.unwrap();
    assert!(store.get_trigger(s).await.unwrap().is_none());
    assert!(fired(10).await.unwrap().is_empty());
    assert_eq!(of_the_plan(plan.id).await.len(), 1);
    store.create_trigger(&schedule).await.unwrap();
    assert_eq!(signal("a", 0).await.unwrap(), SignalReservation::Reserved);
    for id in [s, w, e] {
        store.delete_trigger(id).await.unwrap();
    }
    for plan in [plan.id, other.id] {
        store.delete_plan(plan).await.unwrap();
    }
}

/// The triggers that an event fires: those of a project come with those of every project.
pub async fn check_the_triggers_that_an_event_fires(store: &dyn GraphStore) {
    let begun = Utc::now() - Duration::minutes(1);
    let [mine, theirs] = [(); 2].map(|_| Uuid::new_v4());
    let trigger = |name: &str, project_scope, enabled| EventTrigger {
        id: Uuid::new_v4(),
        name: name.to_string(),
        protocol_id: Uuid::new_v4(),
        entity_type_pattern: Some("project".to_string()),
        action_pattern: Some("synced".to_string()),
        payload_conditions: Some(json!({"a": ["x", 1], "é": true})),
        cooldown_secs: 30,
        enabled,
        project_scope,
        created_at: at(0),
        updated_at: at(0),
    };
    let own = trigger("own", Some(mine), true);
    let everyones = EventTrigger {
        entity_type_pattern: None,
        action_pattern: None,
        payload_conditions: None,
        ..trigger("everyone's", None, true)
    };
    let stopped = trigger("stopped", Some(mine), false);
    let others = trigger("others'", Some(theirs), true);
    let written = [&own, &everyones, &stopped, &others];
    for t in written {
        assert_eq!(store.create_event_trigger(t).await.unwrap(), t.id);
        // Two of one instant would be told by their identifier.
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    // The store dates them.
    let reads = |id: Uuid| async move {
        let mut read = store.get_event_trigger(id).await.unwrap().unwrap();
        assert!(read.created_at > begun && read.updated_at >= read.created_at);
        (read.created_at, read.updated_at) = (at(0), at(0));
        json_of(&read)
    };
    for t in written {
        assert_eq!(reads(t.id).await, json_of(t));
    }
    let ids = written.map(|t| t.id);
    let listed = |scope, enabled_only| async move {
        let listed = store.list_event_triggers(scope, enabled_only).await;
        let listed = listed.unwrap().into_iter().map(|t| t.id);
        listed.filter(|id| ids.contains(id)).collect::<Vec<_>>()
    };
    let [o, e, s, t] = ids;
    assert_eq!(
        listed(None, false).await,
        [t, s, e, o],
        "the last written first"
    );
    assert_eq!(listed(Some(mine), false).await, [s, e, o]);
    assert_eq!(listed(Some(mine), true).await, [e, o]);
    assert_eq!(listed(Some(theirs), true).await, [t, e]);
    assert_eq!(listed(Some(Uuid::new_v4()), true).await, [e]);

    // What is told changes, to nothing too; the rest stays.
    let clear = store.update_event_trigger(
        o,
        Some(false),
        Some("renamed".to_string()),
        Some(None),
        None,
        Some(None),
        Some(0),
        Some(None),
    );
    assert!(clear.await.unwrap());
    let wanted = EventTrigger {
        name: "renamed".to_string(),
        entity_type_pattern: None,
        payload_conditions: None,
        cooldown_secs: 0,
        enabled: false,
        project_scope: None,
        ..own
    };
    assert_eq!(reads(o).await, json_of(&wanted));
    let conditions = json!({"b": 2});
    let set = store.update_event_trigger(
        o,
        None,
        None,
        Some(Some("plan".to_string())),
        Some(Some("created".to_string())),
        Some(Some(conditions.clone())),
        None,
        Some(Some(theirs)),
    );
    assert!(set.await.unwrap());
    let wanted = EventTrigger {
        entity_type_pattern: Some("plan".to_string()),
        action_pattern: Some("created".to_string()),
        payload_conditions: Some(conditions),
        project_scope: Some(theirs),
        ..wanted
    };
    assert_eq!(reads(o).await, json_of(&wanted));
    let nobody = Uuid::new_v4();
    let update = store.update_event_trigger(nobody, None, None, None, None, None, None, None);
    assert!(!update.await.unwrap());

    for id in ids {
        assert!(store.delete_event_trigger(id).await.unwrap());
        assert!(!store.delete_event_trigger(id).await.unwrap());
        assert!(store.get_event_trigger(id).await.unwrap().is_none());
    }
}

/// The hooks on a change of status: in the order of their priority, those of every project with those of
/// one.
pub async fn check_the_hooks_on_a_status(store: &dyn GraphStore) {
    let [mine, theirs] = [(); 2].map(|_| Uuid::new_v4());
    // Its own: a store shared by several tests has the hooks of the others.
    let status = format!("status {}", Uuid::new_v4());
    let hook = |name: &str, project_id, priority| LifecycleHook {
        description: Some("why".to_string()),
        priority,
        project_id,
        created_at: at(0),
        updated_at: Some(at(0)),
        ..LifecycleHook::new(
            name.to_string(),
            LifecycleScope::Task,
            status.clone(),
            LifecycleActionType::CascadeChildren,
            json!({"status": "completed", "é": [1]}),
        )
    };
    let last = hook("last", Some(mine), 90);
    let first = hook("first", None, -5);
    let stopped = LifecycleHook {
        enabled: false,
        description: None,
        ..hook("stopped", Some(mine), 10)
    };
    let of_plans = LifecycleHook {
        scope: LifecycleScope::Plan,
        action_type: LifecycleActionType::McpCall,
        ..hook("of plans", Some(mine), 50)
    };
    let others = hook("others'", Some(theirs), 0);
    let mut twins = [hook("twin", Some(mine), 20), hook("twin", Some(mine), 20)];
    twins.sort_by_key(|h| h.id.to_string());
    let [a, b] = twins;
    let hooks = [&last, &b, &first, &stopped, &of_plans, &others, &a];
    for h in hooks {
        store.create_lifecycle_hook(h).await.unwrap();
        let read = store.get_lifecycle_hook(h.id).await.unwrap().unwrap();
        assert_eq!(json_of(&read), json_of(h));
    }
    let ids = hooks.map(|h| h.id);
    let listed = |project| async move {
        let listed = store.list_lifecycle_hooks(project).await.unwrap();
        let listed = listed.into_iter().map(|h| h.id);
        listed.filter(|id| ids.contains(id)).collect::<Vec<_>>()
    };
    let of_mine = [first.id, stopped.id, a.id, b.id, of_plans.id, last.id];
    assert_eq!(listed(Some(mine)).await, of_mine);
    assert_eq!(listed(Some(Uuid::new_v4())).await, [first.id]);
    assert_eq!(listed(None).await.len(), hooks.len());
    let on = |scope: LifecycleScope, project| {
        let status = status.clone();
        async move {
            let hooks = store.list_hooks_for_scope(&scope, &status, project).await;
            hooks.unwrap().iter().map(|h| h.id).collect::<Vec<_>>()
        }
    };
    let task = || LifecycleScope::Task;
    assert_eq!(
        on(task(), Some(mine)).await,
        [first.id, a.id, b.id, last.id]
    );
    assert_eq!(on(task(), None).await, [first.id]);
    assert_eq!(on(LifecycleScope::Plan, Some(mine)).await, [of_plans.id]);
    assert!(on(LifecycleScope::Step, Some(mine)).await.is_empty());

    // What is told changes, a description to nothing too; the rest stays.
    let begun = Utc::now() - Duration::minutes(1);
    let told = |fields: serde_json::Value| -> UpdateLifecycleHookRequest {
        serde_json::from_value(fields).unwrap()
    };
    let everything = UpdateLifecycleHookRequest {
        description: Some(None),
        ..told(
            json!({"name": "renamed", "on_status": "done", "action_config": {"x": null},
                      "priority": 7, "enabled": false}),
        )
    };
    store
        .update_lifecycle_hook(last.id, &everything)
        .await
        .unwrap();
    let wanted = LifecycleHook {
        name: "renamed".to_string(),
        description: None,
        on_status: "done".to_string(),
        action_config: json!({"x": null}),
        priority: 7,
        enabled: false,
        ..last
    };
    let nothing = told(json!({}));
    for update in [None, Some(&nothing)] {
        if let Some(update) = update {
            store.update_lifecycle_hook(last.id, update).await.unwrap();
        }
        let mut read = store.get_lifecycle_hook(last.id).await.unwrap().unwrap();
        assert!(read.updated_at.replace(at(0)).unwrap() > begun);
        assert_eq!(json_of(&read), json_of(&wanted));
    }
    let nobody = Uuid::new_v4();
    store
        .update_lifecycle_hook(nobody, &everything)
        .await
        .unwrap();
    assert!(store.get_lifecycle_hook(nobody).await.unwrap().is_none());

    for id in ids {
        store.delete_lifecycle_hook(id).await.unwrap();
        assert!(store.get_lifecycle_hook(id).await.unwrap().is_none());
    }
    store.delete_lifecycle_hook(nobody).await.unwrap();
}

/// The alerts that nobody has seen, the most pressing first, then the last met. The same one met again
/// presses more.
pub async fn check_the_alerts_that_wait(store: &dyn GraphStore) {
    use AlertSeverity::*;
    let [mine, theirs] = [(); 2].map(|_| Uuid::new_v4());
    let alert = |subject: &'static str, project, severity| {
        let (kind, message) = ("waits".to_string(), subject.to_string());
        AlertNode::new_for_subject(kind, severity, message, Some(project), subject)
    };
    let [old, seen] = [alert("old", mine, Warning), alert("seen", mine, Critical)];
    let others = [
        alert("pressing", mine, Critical),
        alert("quiet", mine, Info),
        alert("late", mine, Warning),
        alert("theirs", theirs, Critical),
    ];
    for alert in [&old, &seen].into_iter().chain(&others) {
        store.create_alert(alert).await.unwrap();
    }
    store.acknowledge_alert(seen.id, "me").await.unwrap();
    // It presses no more: those that wait come before it.
    let read = store.get_alert(seen.id).await.unwrap().unwrap();
    assert_eq!(read.acknowledged_by.as_deref(), Some("me"));
    assert_eq!(read.priority, 0.0);
    let (all, total) = store.list_alerts(Some(mine), None, 10, 0).await.unwrap();
    assert_eq!((all.last().unwrap().id, total), (seen.id, 5));
    let waiting = |project, limit| async move {
        let waiting = store.list_pending_alerts(Some(project), limit).await;
        let waiting = waiting.unwrap().into_iter().map(|a| a.message);
        waiting.collect::<Vec<_>>()
    };
    let by_date = ["pressing", "late", "old", "quiet"];
    assert_eq!(waiting(mine, 10).await, by_date);
    for again in [&old, &seen] {
        let met = AlertNode {
            id: Uuid::new_v4(),
            ..again.clone()
        };
        let kept = store.create_alert(&met).await.unwrap();
        assert_eq!((kept.id, kept.occurrence_count), (again.id, 2));
        let read = store.get_alert(again.id).await.unwrap().unwrap();
        assert_eq!(json_of(&kept), json_of(&read));
    }
    let by_number = ["pressing", "old", "late", "quiet"];
    assert_eq!(waiting(mine, 10).await, by_number);
    assert_eq!(waiting(mine, 2).await, by_number[..2]);
    assert_eq!(waiting(theirs, 10).await, ["theirs"]);
    assert!(waiting(Uuid::new_v4(), 10).await.is_empty());
    let all = store.list_pending_alerts(None, 1_000_000).await.unwrap();
    let here = all
        .iter()
        .filter(|a| [Some(mine), Some(theirs)].contains(&a.project_id));
    assert_eq!(here.count(), 5);
}
