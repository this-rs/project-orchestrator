use leptos::prelude::*;
use leptos_router::components::{ParentRoute, Route, Router, Routes};
use leptos_router::path;

use crate::pages::{
    Decision, Decisions, Documents, Elsewhere, Features, Note, Notes, Personas, Plan, Plans,
    Proposal, Proposals, Protocols, SignIn, Skills, Task, Tasks, Triggers, WorkspaceSettings,
    Workspaces,
};
use crate::session::{self, Session};
use crate::shell::{Splash, Workspace};
use crate::tr;
use crate::ui::{NoticeHost, provide_notices, provide_time};

#[component]
pub fn App() -> impl IntoView {
    let session = session::provide();
    provide_notices();
    provide_time();
    // Nothing that reads the server is there before one knows who reads.
    let screen = move || match session.get() {
        Session::Opening => view! { <Splash /> }.into_any(),
        Session::Unreachable => view! {
            <Splash failed=tr!("auth.bootRefreshFailed.description") />
        }
        .into_any(),
        Session::Out => view! { <SignIn /> }.into_any(),
        Session::In(_) => view! { <Screens /> }.into_any(),
    };
    view! {
        // The sheets of the shared components, then ours, which gives them its colours (`styles/po.css`).
        <style>{this_ui::views::CSS}</style>
        {screen}
        <NoticeHost />
    }
}

#[component]
fn Screens() -> impl IntoView {
    view! {
        <Router base=crate::nav::BASE>
            <Routes fallback=|| view! { <Elsewhere /> }>
                <Route path=path!("/") view=Workspaces />
                <ParentRoute path=path!("/workspace/:slug") view=Workspace>
                    <Route path=path!("/") view=Decisions />
                    <Route path=path!("/triggers") view=Triggers />
                    <Route path=path!("/protocols") view=Protocols />
                    <Route path=path!("/feature-graphs") view=Features />
                    <Route path=path!("/personas") view=Personas />
                    <Route path=path!("/skills") view=Skills />
                    <Route path=path!("/manage") view=WorkspaceSettings />
                    <Route path=path!("/decisions") view=Decisions />
                    <Route path=path!("/decisions/:id") view=Decision />
                    <Route path=path!("/notes") view=Notes />
                    <Route path=path!("/notes/:id") view=Note />
                    <Route path=path!("/rfcs") view=Proposals />
                    <Route path=path!("/rfcs/:id") view=Proposal />
                    <Route path=path!("/documents") view=Documents />
                    <Route path=path!("/plans") view=Plans />
                    <Route path=path!("/plans/:id") view=Plan />
                    <Route path=path!("/tasks") view=Tasks />
                    <Route path=path!("/tasks/:id") view=Task />
                    <Route path=path!("/*rest") view=Elsewhere />
                </ParentRoute>
            </Routes>
        </Router>
    }
}
