use gloo_timers::callback::Timeout;
use icondata_lu as lu;
use leptos::prelude::*;
use this_app::device::{Notice, Tone};
use this_ui::theme::now_ms;

use super::icon;
use crate::tr;

/// What was done, or could not be: said for a moment, over the page. The queue is that of `this-app`: the same thing said
/// twice is shown once, and there are three at most.
#[derive(Clone, Copy)]
pub struct Notices(RwSignal<this_app::Notices>);

pub fn provide_notices() -> Notices {
    let notices = Notices(RwSignal::new(this_app::Notices::default()));
    provide_context(notices);
    notices
}

pub fn use_notices() -> Notices {
    expect_context()
}

impl Notices {
    pub fn done(&self, what: String) {
        self.say(what, Tone::Ok);
    }

    /// It was done, but not all that one may expect of it.
    pub fn but(&self, what: String) {
        self.say(what, Tone::Warn);
    }

    pub fn failed(&self, what: String) {
        self.say(what, Tone::Danger);
    }

    fn say(&self, what: String, tone: Tone) {
        let mut notice = Notice::new(what.clone(), what, "");
        notice.tone = tone;
        let queue = self.0;
        queue.update(|queue| {
            queue.push(notice, now_ms());
        });
        let life = this_app::notices::DEFAULT_TTL_MS as u32 + 50;
        Timeout::new(life, move || {
            queue.try_update(|queue| queue.expire(now_ms()));
        })
        .forget();
    }

    fn dismiss(&self, key: &str) {
        self.0.update(|queue| {
            queue.dismiss(key);
        });
    }
}

#[component]
pub fn NoticeHost() -> impl IntoView {
    let notices = use_notices();
    let live = move || notices.0.with(|queue| queue.live().to_vec());
    view! {
        <div class="po-notices" role="status" aria-live="polite">
            <For each=live key=|live| (live.notice.key.clone(), live.expires_at_ms) let(live)>
                {
                    let (failed, key) = (live.notice.tone == Tone::Danger, live.notice.key.clone());
                    let (drawing, tone) = match live.notice.tone {
                        Tone::Danger => (lu::LuCircleAlert, "po-tone--danger"),
                        Tone::Warn => (lu::LuTriangleAlert, "po-tone--warning"),
                        _ => (lu::LuCircleCheck, "po-tone--success"),
                    };
                    view! {
                        <div class="vw-toast" role=failed.then_some("alert")>
                            <span class=tone>{icon(drawing)}</span>
                            <span class="vw-toast-texte">{live.notice.title.clone()}</span>
                            <button type="button" class="vw-bouton vw-bouton--fantome vw-bouton--icone"
                                aria-label=tr!("ui.close") on:click=move |_| notices.dismiss(&key)>
                                {icon(lu::LuX)}
                            </button>
                        </div>
                    }
                }
            </For>
        </div>
    }
}
