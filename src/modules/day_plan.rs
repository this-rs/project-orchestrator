//! What each person means to do in a day, in order.
//!
//! - `GET/PUT      /api/day-plan`
//! - `POST/DELETE  /api/day-plan/tasks/{task_id}`
//!
//! Nothing in a path says whose day it is: it is that of the person who asks. Hence handlers of its own, where the
//! other domains implement the operations that they share.
#[allow(unused_imports)]
use crate::neo4j::traits::*;

use std::sync::Arc;

use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::{NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use serde_json::json;
use uuid::Uuid;

use super::{serve, there, Domain, Entity, Result, Served, Thing};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::auth::extractor::AuthUser;
use crate::events::{CrudAction, CrudEvent, EntityType};
use crate::neo4j::GraphStore;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "day_plans",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let routes = Router::new()
        .route("/api/day-plan", get(day).put(set_day))
        .route("/api/day-plan/tasks/{task_id}", post(add).delete(remove))
        .with_state(serve(state, Days(state.orchestrator.neo4j_arc())));
    vec![Entity::new("day_plan", "day_plans", routes)]
}

struct Days(Arc<dyn GraphStore>);

fn event(date: &str, action: CrudAction) -> CrudEvent {
    CrudEvent::new(EntityType::DayPlan, action, date)
}

/// How a day is written: `YYYY-MM-DD`.
const DAY: &str = "%Y-%m-%d";

fn read_day(date: String) -> Result<String> {
    let unread = format!("invalid date '{date}', expected YYYY-MM-DD");
    let read = NaiveDate::parse_from_str(&date, DAY);
    read.map(|_| date).map_err(|_| AppError::BadRequest(unread))
}

/// The day that a request names
#[derive(Deserialize)]
struct Named {
    date: Option<String>,
}

impl Named {
    fn or_today(self) -> Result<String> {
        let today = || Ok(Utc::now().format(DAY).to_string());
        self.date.map_or_else(today, read_day)
    }
}

/// The tasks of one day
#[derive(Serialize)]
struct Day {
    date: String,
    tasks: Vec<Planned>,
}

#[derive(Serialize)]
struct Planned {
    id: Uuid,
    order: u32,
}

async fn day(
    State(served): State<Served<Days>>,
    user: AuthUser,
    Query(named): Query<Named>,
) -> Result<Json<Day>> {
    let unsaid = || AppError::BadRequest("missing 'date' query parameter (YYYY-MM-DD)".into());
    let date = read_day(named.date.ok_or_else(unsaid)?)?;
    let tasks = served.resource.0.get_day_plan(user.user_id, &date).await?;
    let tasks = tasks.into_iter();
    let tasks = tasks.map(|(id, order)| Planned { id, order }).collect();
    Ok(Json(Day { date, tasks }))
}

/// Request to say all that a day is made of
#[derive(Deserialize)]
struct SetDayPlanRequest {
    date: String,
    /// The tasks, in order.
    ids: Vec<String>,
}

async fn set_day(
    State(served): State<Served<Days>>,
    user: AuthUser,
    Json(req): Json<SetDayPlanRequest>,
) -> Result<StatusCode> {
    let date = read_day(req.date)?;
    let unread = |id: &String| AppError::BadRequest(format!("invalid task id '{id}'"));
    let ids = req.ids.iter().map(|id| id.parse().map_err(|_| unread(id)));
    let ids: Vec<Uuid> = ids.collect::<Result<_>>()?;
    let days = &served.resource.0;
    days.set_day_plan(user.user_id, &date, &ids).await?;
    let now = json!({ "date": date, "task_ids": ids });
    served.tell([event(&date, CrudAction::Updated).with_payload(now)]);
    Ok(StatusCode::NO_CONTENT)
}

/// `POST` of a task: after those that the day has.
async fn add(
    State(served): State<Served<Days>>,
    user: AuthUser,
    Query(named): Query<Named>,
    Path(task): Path<Uuid>,
) -> Result<StatusCode> {
    let date = named.or_today()?;
    let days = &served.resource.0;
    there(&**days, &[(Thing::Task, task)]).await?;
    days.add_to_day(user.user_id, &date, task).await?;
    let to = |event: CrudEvent| event.with_related(EntityType::Task, task.to_string());
    served.tell([to(event(&date, CrudAction::Linked))]);
    Ok(StatusCode::NO_CONTENT)
}

async fn remove(
    State(served): State<Served<Days>>,
    user: AuthUser,
    Query(named): Query<Named>,
    Path(task): Path<Uuid>,
) -> Result<StatusCode> {
    let date = named.or_today()?;
    let days = &served.resource.0;
    days.remove_from_day(user.user_id, &date, task).await?;
    let from = |event: CrudEvent| event.with_related(EntityType::Task, task.to_string());
    served.tell([from(event(&date, CrudAction::Unlinked))]);
    Ok(StatusCode::NO_CONTENT)
}
