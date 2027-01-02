//! The diagrams that a text describes, drawn as pictures.
//!
//! - `POST /api/figures` (`{text}`): in the language of Mermaid; 400 with the reason when it is none
//!
//! Here, and not in the screens: what draws them is several times what all the screens weigh, on a phone too. They are
//! drawn in `crates/po-figures`.

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use po_contract::figures::{Drawing, Figure};

use super::code::{Answer, Server};
use super::{Domain, Entity};
use crate::api::handlers::{AppError, OrchestratorState};

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "figures",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let routes = Router::new()
        .route("/api/figures", post(draw))
        .with_state(state.clone());
    vec![Entity::new("figure", "figures", routes)]
}

/// It takes no more than a few seconds, and never the thread that serves the others.
async fn draw(State(_): Server, Json(Drawing { text }): Json<Drawing>) -> Answer<Figure> {
    let drawn = tokio::task::spawn_blocking(move || po_figures::draw(&text)).await;
    let drawn = drawn.map_err(anyhow::Error::from)?;
    let po_figures::Figure { svg, width, height } = drawn.map_err(AppError::BadRequest)?;
    Ok(Json(Figure { svg, width, height }))
}
