//! The 3D scenes of the conversations, as pictures: an agent looks at what it wrote before a person does.
//!
//! - `POST /api/scenes/picture` (`{scene, around, over, moment}`): 400 with all that is to be corrected in a scene that the
//!   screens would refuse
//!
//! They are drawn in `crates/po-scene`, as the screens draw them, and nothing of them is kept.

use axum::extract::State;
use axum::routing::post;
use axum::{Json, Router};
use base64::Engine;
use po_contract::scenes::{Looked, Seen};
use po_scene::still::{self, Still, SIZE};
use po_scene::structure::{of_map, Words};
use po_scene::Told;

use super::code::{seen_from_above, Answer, Server};
use super::{Domain, Entity};
use crate::api::handlers::{AppError, OrchestratorState};
use crate::graph::cpu::run_cpu;

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "scenes",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let routes = Router::new()
        .route("/api/scenes/picture", post(look))
        .with_state(state.clone());
    vec![Entity::new("scene", "scenes", routes)]
}

/// All that is wrong, a line for each.
fn refused(wrong: Vec<String>) -> AppError {
    AppError::BadRequest(format!("The scene is refused:\n- {}", wrong.join("\n- ")))
}

/// In the words of the agent, which are not those of the person: the screens say them in their language.
fn words() -> Words<'static> {
    Words {
        symbols: "functions and types".into(),
        commits: "commits per file".into(),
        imports: "imports".into(),
        files: &|many| format!("{many} files"),
        outside: &|[to, from]| format!("{to} imports out, {from} in"),
    }
}

async fn look(State(state): Server, Json(asked): Json<Looked>) -> Answer<Seen> {
    let from = [asked.around, asked.over];
    if from.iter().any(|it| !it.is_finite() || it.abs() > 360.0) {
        let why = "around and over are degrees, from -360 to 360";
        return Err(AppError::BadRequest(why.into()));
    }
    let from = from.map(f64::to_radians);
    let told = match po_scene::read(&asked.scene).map_err(refused)? {
        // What it is made of comes from what the server knows, as on the screens.
        Told::Code(code) => {
            let map = seen_from_above(&state, &code.project, code.folder.clone()).await?;
            if map.parts.is_empty() {
                let why = format!("No code is known of '{}': sync it first", code.project);
                return Err(AppError::BadRequest(why));
            }
            Told::Structure(Box::new(of_map(&map, &code, &words()).map_err(refused)?))
        }
        Told::Plan(_) => {
            let why = "A live plan is drawn from what the server knows of its tasks: there is nothing to correct in it";
            return Err(AppError::BadRequest(why.into()));
        }
        other => other,
    };
    let drawn = run_cpu(move || match &told {
        Told::Structure(it) => still::of_structure(it, SIZE, from),
        Told::Show(it) => still::of_show(it, asked.moment, SIZE, from),
        Told::Plan(_) | Told::Code(_) => Err("nothing to draw".to_string()),
    });
    let Still {
        png,
        size: [width, height],
        names,
        unnamed,
        unseen,
    } = drawn.await?.map_err(AppError::BadRequest)?;
    Ok(Json(Seen {
        png: base64::engine::general_purpose::STANDARD.encode(png),
        width,
        height,
        names,
        unnamed,
        unseen,
    }))
}
