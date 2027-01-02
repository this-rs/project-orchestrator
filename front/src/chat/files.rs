//! The files that go with a message: they leave as soon as they are chosen, so that the message does not wait for them. One
//! that is sent before they are all there goes by itself when they are; one that failed is never left out in silence.

use icondata_lu as lu;
use leptos::prelude::*;
use po_contract::documents::Document;
use uuid::Uuid;
use wasm_bindgen::prelude::*;
use web_sys::{Blob, DataTransfer, File, FormData, Url};

use super::look::Large;
use crate::api::{self, Failure, Stop};
use crate::tr;
use crate::ui::{Notices, icon, size, use_notices};

/// So many with a message.
const MOST: usize = 10;

#[derive(Clone, PartialEq)]
enum State {
    /// How much of it left, in hundredths. All of it did: the server reads it.
    Leaves(u32),
    There {
        id: Uuid,
        warnings: Vec<String>,
    },
    Failed(String),
}

#[derive(Clone)]
struct Attached {
    key: u32,
    name: String,
    bytes: f64,
    /// The address of a picture, for as long as it is shown here.
    picture: Option<String>,
    state: RwSignal<State>,
    stop: StoredValue<Stop, LocalStorage>,
}

#[derive(Clone, Copy)]
pub struct Files {
    all: RwSignal<Vec<Attached>>,
    count: StoredValue<u32>,
    /// One asked to send, and how: it is done when they are all there.
    pub held: RwSignal<Option<bool>>,
    notices: Notices,
    /// Nobody would look at a picture.
    no_picture: Signal<bool>,
}

/// Whether the message can leave.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ready {
    Yes,
    /// One of them is still on its way.
    Soon,
    /// One of them failed: it is taken away first.
    No,
}

/// The files of what is pasted, or dropped.
fn files_in(data: Option<DataTransfer>) -> Vec<File> {
    let all = data.and_then(|it| it.files());
    let all = all
        .into_iter()
        .flat_map(|all| (0..all.length()).filter_map(move |rank| all.item(rank)));
    all.collect()
}

fn is_a_picture(file: &File) -> bool {
    file.type_().starts_with("image/")
}

fn holds_files(event: &web_sys::DragEvent) -> bool {
    let types = event.data_transfer().map(|it| it.types());
    types.is_some_and(|it| it.includes(&"Files".into(), 0))
}

/// Why it failed, for whoever chose it. What the server says of it is better than its number.
fn why(failure: Failure) -> String {
    match failure {
        Failure::Refused { why, .. } if !why.is_empty() && why.chars().count() <= 200 => why,
        Failure::Refused { status: 413, .. } => tr!("chatA-input.upload.tooLarge"),
        Failure::Refused { status: 415, .. } => tr!("chatA-input.upload.unsupported"),
        Failure::Refused { status: 422, .. } => tr!("chatA-input.upload.unreadable"),
        Failure::Refused {
            status: 401 | 403, ..
        } => tr!("chatA-input.upload.forbidden"),
        Failure::Refused { status, .. } => tr!("chatA-input.upload.failed", status = status),
        Failure::Late => tr!("chatA-input.upload.timeout"),
        _ => tr!("chatA-input.upload.network"),
    }
}

impl Files {
    pub fn new(no_picture: Signal<bool>) -> Self {
        let it = Self {
            all: RwSignal::new(Vec::new()),
            count: StoredValue::new(0),
            held: RwSignal::new(None),
            notices: use_notices(),
            no_picture,
        };
        // Those that did not go are of no use to anybody: what still leaves is stopped.
        on_cleanup(move || it.clears());
        it
    }

    pub fn ready(self) -> Ready {
        let all = self.all.read();
        let is = |what: fn(&State) -> bool| all.iter().any(|it| what(&it.state.read()));
        if is(|it| matches!(it, State::Failed(_))) {
            Ready::No
        } else if is(|it| matches!(it, State::Leaves(_))) {
            Ready::Soon
        } else {
            Ready::Yes
        }
    }

    pub fn ids(self) -> Vec<Uuid> {
        let all = self.all.read_untracked();
        let ids = all
            .iter()
            .filter_map(|it| match &*it.state.read_untracked() {
                State::There { id, .. } => Some(*id),
                _ => None,
            });
        ids.collect()
    }

    /// They went with the message.
    pub fn clears(self) {
        let all = self.all.try_update(std::mem::take).unwrap_or_default();
        for it in all {
            forgets(&it);
        }
        self.held.try_set(None);
    }

    fn removes(self, key: u32) {
        let gone = self.all.try_update(|all| {
            let rank = all.iter().position(|it| it.key == key)?;
            Some(all.remove(rank))
        });
        if let Some(it) = gone.flatten() {
            forgets(&it);
        }
    }

    fn adds(self, files: Vec<File>, project: Option<Uuid>, session: Option<Uuid>) {
        let (files, refused): (Vec<File>, Vec<File>) = files
            .into_iter()
            .partition(|it| !self.no_picture.get_untracked() || !is_a_picture(it));
        if !refused.is_empty() {
            let names: Vec<String> = refused.iter().map(File::name).collect();
            let names = names.join(", ");
            self.notices.but(tr!("session.images.model", names = names));
        }
        let left = MOST.saturating_sub(self.all.read_untracked().len());
        if files.len() > left {
            self.notices.but(tr!("front.chat.tenFiles", most = MOST));
        }
        for file in files.into_iter().take(left) {
            let key = self.count.try_update_value(|it| {
                *it += 1;
                *it
            });
            let picture = is_a_picture(&file).then(|| Url::create_object_url_with_blob(&file).ok());
            let state = RwSignal::new(State::Leaves(0));
            let one = Attached {
                key: key.unwrap_or_default(),
                // A picture that is pasted has no name in Safari.
                name: Some(file.name())
                    .filter(|it| !it.is_empty())
                    .unwrap_or_else(|| "image.png".into()),
                bytes: file.size(),
                picture: picture.flatten(),
                state,
                stop: StoredValue::new_local(Stop::default()),
            };
            self.leaves(&one, &file, project, session);
            self.all.update(|all| all.push(one));
        }
    }

    fn leaves(self, one: &Attached, file: &Blob, project: Option<Uuid>, session: Option<Uuid>) {
        let (state, stop, name) = (one.state, one.stop.get_value(), one.name.clone());
        let form = FormData::new().and_then(|form| {
            form.append_with_blob_and_filename("file", file, &name)?;
            for (name, id) in [("project_id", project), ("session_id", session)] {
                if let Some(id) = id {
                    form.append_with_str(name, &id.to_string())?;
                }
            }
            Ok::<_, JsValue>(form)
        });
        let Ok(form) = form else {
            return state.set(State::Failed(tr!("chatA-input.upload.network")));
        };
        leptos::task::spawn_local(async move {
            let far = move |far: u32| {
                state.try_set(State::Leaves(far));
            };
            let sent =
                api::send_file_watched::<Document>("/api/documents", &form, far, &stop).await;
            let now = match sent {
                Ok(it) => State::There {
                    id: it.id,
                    warnings: it.warnings,
                },
                Err(it) => State::Failed(why(it)),
            };
            state.try_set(now);
        });
    }
}

fn forgets(it: &Attached) {
    // One that still leaves stops there.
    it.stop.try_with_value(Stop::stops);
    if let Some(picture) = &it.picture {
        let _ = Url::revoke_object_url(picture);
    }
}

/// Where they come from: the button, what is pasted, and what is dropped anywhere on the page.
#[derive(Clone, Copy)]
pub struct Comes {
    files: Files,
    project: Signal<Option<Uuid>>,
    session: Option<Uuid>,
    /// Something is held over the page.
    pub over: RwSignal<bool>,
}

impl Comes {
    pub fn new(files: Files, project: Signal<Option<Uuid>>, session: Option<Uuid>) -> Self {
        let it = Self {
            files,
            project,
            session,
            over: RwSignal::new(false),
        };
        // The page leaves for the file when nobody takes it.
        let enters = window_event_listener(leptos::ev::dragover, move |event| {
            if holds_files(&event) {
                event.prevent_default();
                it.over.set(true);
            }
        });
        // It has no other place than the page: it left when it comes from nowhere.
        let leaves = window_event_listener(leptos::ev::dragleave, move |event| {
            if event.related_target().is_none() {
                it.over.set(false);
            }
        });
        let drops = window_event_listener(leptos::ev::drop, move |event| {
            it.over.set(false);
            if holds_files(&event) && !event.default_prevented() {
                event.prevent_default();
                it.takes(files_in(event.data_transfer()));
            }
        });
        on_cleanup(move || {
            enters.remove();
            leaves.remove();
            drops.remove();
        });
        it
    }

    fn takes(self, files: Vec<File>) {
        self.files
            .adds(files, self.project.get_untracked(), self.session);
    }

    /// `true`: there were files in it, and not a text.
    pub fn is_pasted(self, event: &web_sys::ClipboardEvent) -> bool {
        let files = files_in(event.clipboard_data());
        let any = !files.is_empty();
        if any {
            event.prevent_default();
            self.takes(files);
        }
        any
    }
}

#[component]
pub fn Attach(comes: Comes) -> impl IntoView {
    let field = NodeRef::<leptos::html::Input>::new();
    let chosen = move |_| {
        let Some(field) = field.get_untracked() else {
            return;
        };
        let all = field.files();
        let all = all
            .into_iter()
            .flat_map(|all| (0..all.length()).filter_map(move |rank| all.item(rank)));
        comes.takes(all.collect());
        // The same one can be chosen again.
        field.set_value("");
    };
    view! {
        // No kind is asked for: the server says which ones it cannot read.
        <input node_ref=field type="file" multiple hidden on:change=chosen />
        <button type="button" class="po-icon-button" aria-label=tr!("chatA-input.composer.attach") title=tr!("chatA-input.composer.attach")
            on:click=move |_| if let Some(field) = field.get_untracked() { field.click() }>{icon(lu::LuPaperclip)}</button>
    }
}

#[component]
pub fn Attachments(files: Files) -> impl IntoView {
    let one = move |it: Attached| {
        let state = it.state;
        let (name, bytes, key) = (it.name.clone(), it.bytes as u64, it.key);
        let class = move || match &*state.read() {
            State::Leaves(_) => "po-attached",
            State::There { warnings, .. } if !warnings.is_empty() => {
                "po-attached po-attached--warned"
            }
            State::There { .. } => "po-attached",
            State::Failed(_) => "po-attached po-attached--failed",
        };
        let far = move || match &*state.read() {
            State::Leaves(far) => format!("--po-share: {far}%"),
            _ => "--po-share: 0%".to_string(),
        };
        let says = move || match state.get() {
            State::Leaves(100..) => format!(
                "{} · {}",
                size(bytes),
                tr!("chatA-input.attachments.processing")
            ),
            State::Leaves(far) => format!("{} · {far} %", size(bytes)),
            State::There { warnings, .. } => match warnings.split_first() {
                None => size(bytes),
                Some((first, [])) => first.clone(),
                Some((first, rest)) => format!("{first} (+{})", rest.len()),
            },
            State::Failed(why) => why,
        };
        let all = {
            let name = name.clone();
            move || match &*state.read() {
                State::Failed(why) => format!("{name} — {why}"),
                State::There { warnings, .. } if !warnings.is_empty() => {
                    format!("{name}\n{}", warnings.join("\n"))
                }
                _ => name.clone(),
            }
        };
        let drawing = match it.picture.clone() {
            Some(at) => {
                let looks = RwSignal::new(false);
                let label = tr!("chatA-messages.bubble.openAttachment", name = name);
                let whole = StoredValue::new((at.clone(), name.clone()));
                view! {
                    <button type="button" class="po-attached-opens" aria-label=label on:click=move |_| looks.set(true)><img src=at alt="" /></button>
                    <Show when=move || looks.get()>
                        {move || {
                            let (src, name) = whole.get_value();
                            view! { <Large src=src name=name on_close=Callback::new(move |()| looks.set(false)) /> }
                        }}
                    </Show>
                }
                .into_any()
            }
            None => icon(lu::LuFileText).into_any(),
        };
        view! {
            <li class=class style=far title=all>
                {drawing}
                <span><bdi>{name.clone()}</bdi><small>{says}</small></span>
                <button type="button" class="po-icon-button" aria-label=tr!("chatA-input.attachments.removeAria", name = name)
                    title=tr!("chatA-input.attachments.remove") on:click=move |_| files.removes(key)>{icon(lu::LuX)}</button>
            </li>
        }
    };
    view! {
        <Show when=move || !files.all.read().is_empty()>
            <ul class="po-attachments"><For each=move || files.all.get() key=|it| it.key let(it)>{one(it)}</For></ul>
        </Show>
        <Show when=move || files.held.read().is_some()>
            <p class="po-composer-hint" role="status">{tr!("chatA-input.attachments.pendingSend")}</p>
        </Show>
    }
}
