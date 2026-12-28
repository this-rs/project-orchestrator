use leptos::prelude::*;
use leptos_router::components::{ParentRoute, Route, Router, Routes};
use leptos_router::path;

use crate::pages::*;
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
    let screen = move || {
        match session.get() {
        Session::Opening => view! { <Splash /> }.into_any(),
        Session::Setup => view! {
            <Splash notice=(tr!("setup.pending.title"), tr!("setup.pending.description")) />
        }
        .into_any(),
        Session::Unreachable => view! {
            <Splash notice=(tr!("auth.bootRefreshFailed.title"), tr!("auth.bootRefreshFailed.description")) />
        }
        .into_any(),
        Session::Out => view! { <SignIn /> }.into_any(),
        Session::In(_) => view! { <Screens /> }.into_any(),
    }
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
                <Route path=path!("/settings") view=Settings />
                <Route path=path!("/providers") view=Providers />
                <Route path=path!("/vault") view=Vault />
                <ParentRoute path=path!("/workspace/:slug") view=Workspace>
                    <Route path=path!("/") view=Decisions />
                    <Route path=path!("/overview") view=Overview />
                    <Route path=path!("/decisions") view=Decisions />
                    <Route path=path!("/decisions/:id") view=Decision />
                    <Route path=path!("/notes") view=Notes />
                    <Route path=path!("/notes/:id") view=Note />
                    <Route path=path!("/rfcs") view=Proposals />
                    <Route path=path!("/rfcs/:id") view=Proposal />
                    <Route path=path!("/documents") view=Documents />
                    <Route path=path!("/manage") view=WorkspaceSettings />
                    <Route path=path!("/plans") view=Plans />
                    <Route path=path!("/plans/:id/runner") view=Runner />
                    <Route path=path!("/plans/:id") view=Plan />
                    <Route path=path!("/milestones") view=Objectives />
                    <Route path=path!("/milestones/:id") view=ObjectiveOfWorkspace />
                    <Route path=path!("/project-milestones/:id") view=ObjectiveOfProject />
                    <Route path=path!("/projects") view=Projects />
                    <Route path=path!("/projects/:id/intelligence/graph") view=Graph />
                    <Route path=path!("/projects/:id/intelligence/vector-space") view=Vectors />
                    <Route path=path!("/projects/:id/intelligence") view=Intelligence />
                    <Route path=path!("/projects/:id") view=Project />
                    <Route path=path!("/tasks") view=Tasks />
                    <Route path=path!("/tasks/:id") view=Task />
                    <Route path=path!("/activity") view=Activity />
                    <Route path=path!("/activity/:id") view=Conversation />
                    <Route path=path!("/chat") view=Activity />
                    <Route path=path!("/chat/:id") view=Conversation />
                    <Route path=path!("/chat/:id/timeline") view=Conversation />
                    <Route path=path!("/skills/manage") view=ManageSkills />
                    <Route path=path!("/skills/explore") view=ExploreSkills />
                    <Route path=path!("/skills/explore/:id") view=ExploreSkill />
                    <Route path=path!("/skills") view=Skills />
                    <Route path=path!("/skills/:id") view=Skill />
                    <Route path=path!("/personas/manage") view=ManagePersonas />
                    <Route path=path!("/personas") view=Personas />
                    <Route path=path!("/personas/:id") view=Persona />
                    <Route path=path!("/protocols/manage") view=ManageProtocols />
                    <Route path=path!("/protocols") view=Protocols />
                    <Route path=path!("/protocols/:id") view=Protocol />
                    <Route path=path!("/feature-graphs/manage") view=ManageFeatures />
                    <Route path=path!("/feature-graphs") view=FeatureGraphs />
                    <Route path=path!("/feature-graphs/:id") view=FeatureGraph />
                    <Route path=path!("/today") view=Today />
                    <Route path=path!("/trajectory") view=Trajectory />
                    <Route path=path!("/pipelines") view=Automation />
                    <Route path=path!("/triggers/manage") view=ManageTriggers />
                    <Route path=path!("/triggers") view=Triggers />
                    <Route path=path!("/code") view=Code />
                    <Route path=path!("/architecture") view=Architecture />
                    <Route path=path!("/deployments") view=Deployments />
                    <Route path=path!("/sharing") view=Sharing />
                    <Route path=path!("/mcp-federation") view=McpFederation />
                    <Route path=path!("/neural-routing") view=NeuralRouting />
                    <Route path=path!("/admin") view=Admin />
                    <Route path=path!("/*rest") view=Elsewhere />
                </ParentRoute>
            </Routes>
        </Router>
    }
}
