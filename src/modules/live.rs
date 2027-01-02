//! What happens here, as it happens: the sockets.
//!
//! - `GET /ws/events`: what changes
//! - `GET /ws/activity`: the same as a journal, that one takes up again where one left it
//! - `GET /ws/run/{run_id}`: the execution of a plan, and what its agents say
//! - `GET /ws/chat/{session_id}`: a conversation, in both directions
//!
//! Who opens one is known first ([`line::Opening`]), by the cookie of the screens or by a ticket of `/auth/ws-ticket`. The
//! client then says `ready`, is told who it is (`auth_ok`), and what follows is of the socket that it opened. None of them
//! is under a deadline: each looks after the other side by itself ([`beat`]).

use std::future::Future;

use axum::routing::get;
use axum::Router;
use futures::stream::BoxStream;
use tokio_stream::StreamMap;

use super::{Domain, Entity};
use crate::api::handlers::OrchestratorState;
use crate::chat::event_stream::{follow, Said};

mod activity;
mod beat;
mod changes;
pub(super) mod conversation;
mod execution;
mod line;

pub use changes::said_by;
pub use conversation::Asks;
pub use line::auth_ok;

pub(super) fn open_domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "live",
        entities: websocket_routes(state),
    }
}

fn websocket_routes(state: &OrchestratorState) -> Vec<Entity> {
    let changes = Router::new().route("/ws/events", get(changes::open));
    let journal = Router::new().route("/ws/activity", get(activity::open));
    let run = Router::new().route("/ws/run/{run_id}", get(execution::open));
    let talk = Router::new().route("/ws/chat/{session_id}", get(conversation::open));
    let on = |routes: Router<OrchestratorState>| routes.with_state(state.clone());
    vec![
        Entity::new("change", "changes", on(changes)),
        Entity::new("activity_event", "activity_events", on(journal)),
        Entity::new("run_event", "run_events", on(run)),
        Entity::new("chat_event", "chat_events", on(talk)),
    ]
}

/// What a socket says when it only says.
trait Source: Send + 'static {
    /// The next frame, or `None` when all was said. It is waited for until it comes, whatever the other side does meanwhile.
    fn next(&mut self) -> impl Future<Output = Option<String>> + Send;
}

/// The conversations that a socket follows, by their id.
type Talks = StreamMap<String, BoxStream<'static, Said>>;

/// Follows one of them more. Its program may not be started yet, and may stop and start again.
async fn listen(state: &OrchestratorState, talks: &mut Talks, id: String) {
    if let Some(manager) = state.chat_manager.as_ref() {
        let elsewhere = state.nats_emitter.as_deref();
        let followed = follow(manager, elsewhere, &id).await;
        talks.insert(id, followed.all());
    }
}

#[cfg(test)]
mod tests;
