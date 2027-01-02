//! A file or a picture, looked at where it is: small in what was said, and as large as the page once one presses it. Of the
//! files, only the pictures are read before anybody asks.

use icondata_core::Icon;
use icondata_lu as lu;
use leptos::prelude::*;
use serde::Deserialize;
use web_sys::{Blob, Url};

use crate::api::{self, encoded};
use crate::talk::message::File;
use crate::tr;
use crate::ui::{Sheet, icon, kept_as, size, use_notices};

/// What a browser can do with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Family {
    Picture,
    Pages,
    Sound,
    Film,
    /// Its words: those that the server took out of it.
    Words,
    /// It can only be kept.
    Other,
}

/// By what the server knows of it, then by its name.
fn family(name: &str, kind: &str) -> (Family, Icon) {
    let kind = kind.split(';').next().unwrap_or_default().trim();
    let kind = kind.to_ascii_lowercase();
    let by_name = name.rsplit_once('.').map(|it| it.1.to_ascii_lowercase());
    let by_name = by_name.unwrap_or_default();
    let picture = (Family::Picture, lu::LuFileImage);
    let sound = (Family::Sound, lu::LuFileMusic);
    let film = (Family::Film, lu::LuFileVideo);
    let table = (Family::Words, lu::LuFileSpreadsheet);
    let words = (Family::Words, lu::LuFileText);
    match kind.as_str() {
        it if it.starts_with("image/") => return picture,
        it if it.starts_with("audio/") => return sound,
        it if it.starts_with("video/") => return film,
        "application/pdf" => return (Family::Pages, lu::LuFileText),
        "text/csv" => return table,
        it if it.contains("spreadsheet") || it.contains("ms-excel") => return table,
        it if it.contains("officedocument") || it.contains("msword") => return words,
        "application/rtf" | "application/vnd.ms-powerpoint" => return words,
        "application/json" | "application/xml" => return (Family::Words, lu::LuFileCode),
        "application/zip" | "application/gzip" | "application/x-tar" => {
            return (Family::Other, lu::LuFileArchive);
        }
        _ => {}
    }
    match by_name.as_str() {
        "png" | "jpg" | "jpeg" | "gif" | "webp" | "bmp" | "svg" | "avif" | "heic" | "heif"
        | "tif" | "tiff" | "ico" => picture,
        "pdf" => (Family::Pages, lu::LuFileText),
        "mp3" | "wav" | "ogg" | "oga" | "m4a" | "flac" | "aac" | "opus" | "aiff" => sound,
        "mp4" | "m4v" | "mov" | "webm" | "mkv" | "avi" | "mpg" | "mpeg" => film,
        "xls" | "xlsx" | "ods" | "csv" | "tsv" => table,
        "doc" | "docx" | "odt" | "rtf" | "pages" | "ppt" | "pptx" | "odp" | "key" => words,
        "zip" | "tar" | "gz" | "tgz" | "bz2" | "xz" | "7z" | "rar" | "jar" => {
            (Family::Other, lu::LuFileArchive)
        }
        "txt" | "md" | "markdown" | "mdx" | "rst" | "log" => words,
        "json" | "jsonl" | "yaml" | "yml" | "toml" | "ini" | "cfg" | "conf" | "env" | "xml"
        | "rs" | "ts" | "tsx" | "js" | "jsx" | "mjs" | "cjs" | "py" | "go" | "java" | "kt"
        | "kts" | "c" | "h" | "cc" | "cpp" | "hpp" | "cs" | "rb" | "php" | "sh" | "bash"
        | "zsh" | "sql" | "html" | "htm" | "css" | "scss" | "less" | "vue" | "svelte" | "swift"
        | "lua" | "zig" | "scala" | "dart" | "pl" => (Family::Words, lu::LuFileCode),
        _ if kind.starts_with("text/") => words,
        _ => (Family::Other, lu::LuFile),
    }
}

/// What it is given to the browser as. One that the server could not tell is what its name says: nothing is trusted more
/// for it, a sound is only given to what plays sounds.
fn given_as(family: Family, name: &str, kind: &str) -> String {
    let is_known = !kind.is_empty() && kind != "application/octet-stream";
    let end = name.rsplit_once('.').map(|it| it.1.to_ascii_lowercase());
    let end = end.unwrap_or_default();
    match family {
        // Never as anything else: a page would be one of ours.
        Family::Pages => "application/pdf".into(),
        _ if is_known => kind.to_string(),
        Family::Picture => match end.as_str() {
            "svg" => "image/svg+xml".into(),
            "jpg" => "image/jpeg".into(),
            end => format!("image/{end}"),
        },
        Family::Sound => match end.as_str() {
            "mp3" => "audio/mpeg".into(),
            "m4a" => "audio/mp4".into(),
            end => format!("audio/{end}"),
        },
        Family::Film => match end.as_str() {
            "mov" | "m4v" => "video/mp4".into(),
            end => format!("video/{end}"),
        },
        Family::Words | Family::Other => "application/octet-stream".into(),
    }
}

fn at(id: &str) -> String {
    format!("/api/documents/{}", encoded(id))
}

#[derive(Debug, Clone, PartialEq)]
enum Held {
    Comes,
    There(String),
    Failed,
}

/// Its bytes, for as long as this part of the page is there.
fn held(file: File, family: Family) -> RwSignal<Held> {
    let held = RwSignal::new(Held::Comes);
    let kept = StoredValue::new(None::<String>);
    on_cleanup(move || {
        if let Some(it) = kept.try_get_value().flatten() {
            let _ = Url::revoke_object_url(&it);
        }
    });
    leptos::task::spawn_local(async move {
        let bytes = api::file(&format!("{}/raw", at(&file.id))).await;
        // Nobody would let go of it.
        if held.is_disposed() {
            return;
        }
        let kind = given_as(family, &file.filename, &file.mime_type);
        let address = bytes.ok().and_then(|it| {
            let whole = it.size();
            let it: Blob = it
                .slice_with_f64_and_f64_and_content_type(0.0, whole, &kind)
                .ok()?;
            Url::create_object_url_with_blob(&it).ok()
        });
        kept.set_value(address.clone());
        held.set(address.map_or(Held::Failed, Held::There));
    });
    held
}

/// A file that was sent with what was said: its picture when it has one, else its name. Pressed, all of it.
#[component]
pub fn Attached(file: File) -> impl IntoView {
    let open = RwSignal::new(false);
    let (family, drawing) = family(&file.filename, &file.mime_type);
    let label = tr!("chatA-messages.bubble.openAttachment", name = file.filename);
    let small = (family == Family::Picture).then(|| held(file.clone(), family));
    let name = file.filename.clone();
    let weighs = file.size_bytes.map(size);
    let face = move || {
        match small.map(|it| it.get()) {
        Some(Held::There(src)) => {
            view! { <img src=src alt=name.clone() decoding="async" /> }.into_any()
        }
        _ => view! { {icon(drawing)}<bdi>{name.clone()}</bdi>{weighs.clone().map(|it| view! { <small>{it}</small> })} }.into_any(),
    }
    };
    let title = file.filename.clone();
    let is_seen = move || small.is_some_and(|it| it.with(|it| matches!(it, Held::There(_))));
    let file = StoredValue::new(file);
    view! {
        <button type="button" class="po-fact po-fact--leads" class=("po-thumb", is_seen) aria-label=label title=title on:click=move |_| open.set(true)>{face}</button>
        <Show when=move || open.get()>
            <Look file=file.get_value() on_close=Callback::new(move |()| open.set(false)) />
        </Show>
    }
}

/// All of it, over the page.
#[component]
pub fn Look(file: File, on_close: Callback<()>) -> impl IntoView {
    let notices = use_notices();
    let (family, drawing) = family(&file.filename, &file.mime_type);
    let failed = RwSignal::new(false);
    let nothing = || {
        let says = tr!("chatA-messages.attachment.noPreview");
        view! { <p class="po-look-says">{says}</p> }.into_any()
    };
    let title = file.filename.clone();
    let body = match family {
        Family::Words => view! { <Words id=file.id.clone() /> }.into_any(),
        Family::Other => nothing(),
        _ => {
            let held = held(file.clone(), family);
            let name = file.filename.clone();
            let whole = move || match held.get() {
                Held::Comes => {
                    view! { <p class="po-look-says" role="status">{tr!("ui.loading")}</p> }
                        .into_any()
                }
                Held::There(src) if !failed.get() => {
                    let wrong = move |_| failed.set(true);
                    match family {
                        Family::Pages => view! { <iframe class="po-look-pages" src=src title=name.clone()></iframe> }.into_any(),
                        Family::Sound => view! { <audio class="po-look-sound" src=src controls on:error=wrong></audio> }.into_any(),
                        Family::Film => view! { <video class="po-look-film" src=src controls playsinline on:error=wrong></video> }.into_any(),
                        _ => view! { <Picture src=src name=name.clone() on_wrong=Callback::new(move |()| failed.set(true)) /> }.into_any(),
                    }
                }
                _ => nothing(),
            };
            whole.into_any()
        }
    };
    let busy = RwSignal::new(false);
    let weighs = file.size_bytes.map(size);
    let keeps = move |_| {
        if busy.get_untracked() {
            return;
        }
        busy.set(true);
        let file = file.clone();
        leptos::task::spawn_local(async move {
            let kept = kept_as(&format!("{}/raw", at(&file.id)), &file.filename).await;
            busy.try_set(false);
            if kept.is_err() {
                notices.failed(tr!("chatA-messages.attachment.loadFailed"));
            }
        });
    };
    view! {
        <div class="po-look">
            <Sheet title=title on_close=on_close actions=move || view! {
                <span class="po-look-weighs">{icon(drawing)}{weighs}</span>
                <button type="button" class="vw-bouton" disabled=busy on:click=keeps>{icon(lu::LuDownload)}{tr!("chatA-messages.attachment.download")}</button>
            }>
                {body}
            </Sheet>
        </div>
    }
}

/// All that is seen of it at once, or as large as it is: one presses it to go from the one to the other.
#[component]
fn Picture(src: String, name: String, on_wrong: Callback<()>) -> impl IntoView {
    let real = RwSignal::new(false);
    let says = move || match real.get() {
        true => tr!("front.figure.fit"),
        false => tr!("front.figure.real"),
    };
    view! {
        <button type="button" class="po-look-picture" class=("po-look-picture--real", move || real.get()) aria-label=says title=says
            on:click=move |_| real.update(|it| *it = !*it)>
            <img src=src alt=name on:error=move |_| on_wrong.run(()) />
        </button>
    }
}

/// A picture that is here already: one that is about to be sent, or that a tool gave.
#[component]
pub fn Large(src: String, name: String, on_close: Callback<()>) -> impl IntoView {
    let failed = RwSignal::new(false);
    let (kept, called) = (src.clone(), name.clone());
    let keeps = view! {
        <a class="vw-bouton" href=kept download=called>{icon(lu::LuDownload)}{tr!("chatA-messages.attachment.download")}</a>
    };
    let shown = StoredValue::new((src, name.clone()));
    view! {
        <div class="po-look">
            <Sheet title=name on_close=on_close actions=move || keeps>
                <Show when=move || !failed.get() fallback=|| view! { <p class="po-look-says">{tr!("chatA-messages.attachment.noPreview")}</p> }>
                    {move || {
                        let (src, name) = shown.get_value();
                        view! { <Picture src=src name=name on_wrong=Callback::new(move |()| failed.set(true)) /> }
                    }}
                </Show>
            </Sheet>
        </div>
    }
}

/// So many letters of it are shown: the rest is in the file.
const MOST: usize = 200_000;

#[derive(Debug, Clone, PartialEq, Deserialize)]
struct Pieces {
    items: Vec<Read>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
struct Read {
    text: String,
}

/// The words of all its pieces, and whether some are left out.
fn words(all: Pieces) -> (String, bool) {
    let all = all.items.into_iter().map(|it| it.text);
    let all = all.collect::<Vec<_>>().join("\n");
    match all.char_indices().nth(MOST) {
        Some((end, _)) => (all[..end].to_string(), true),
        None => (all, false),
    }
}

#[component]
fn Words(id: String) -> impl IntoView {
    use crate::reading::{Answer, reading};
    let read = reading(move || {
        let at = format!("{}/chunks", at(&id));
        async move { api::get::<Pieces>(&at).await.map(words) }
    });
    move || {
        match read.get() {
        Answer::Waiting => {
            view! { <p class="po-look-says" role="status">{tr!("ui.loading")}</p> }.into_any()
        }
        Answer::Failed(_) => {
            let says = tr!("chatA-messages.attachment.loadFailed");
            view! { <p class="po-look-says" role="alert">{says}</p> }.into_any()
        }
        Answer::Ready((text, _)) if text.trim().is_empty() => {
            let says = tr!("chatA-messages.attachment.noText");
            view! { <p class="po-look-says">{says}</p> }.into_any()
        }
        Answer::Ready((text, is_cut)) => view! {
            <pre class="po-look-words" dir="auto" tabindex="0">{text}</pre>
            {is_cut.then(|| view! { <p class="po-look-says">{tr!("chatA-messages.attachment.truncated", chars = MOST)}</p> })}
        }
        .into_any(),
    }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_file_is_looked_at_with_is_known_by_its_kind_then_by_its_name() {
        let of = |name: &str, kind: &str| family(name, kind).0;
        assert_eq!(of("a.bin", "image/png"), Family::Picture);
        assert_eq!(of("a.pdf", "application/octet-stream"), Family::Pages);
        assert_eq!(of("A.MP3", ""), Family::Sound);
        assert_eq!(of("main.rs", "text/plain; charset=utf-8"), Family::Words);
        assert_eq!(of("notes", "text/plain"), Family::Words);
        assert_eq!(of("a.docx", ""), Family::Words);
        assert_eq!(of("a.zip", ""), Family::Other);
        assert_eq!(of("strange", ""), Family::Other);
    }

    #[test]
    fn a_page_is_never_given_to_the_browser_as_one_of_ours() {
        assert_eq!(
            given_as(Family::Pages, "a.pdf", "text/html"),
            "application/pdf"
        );
        assert_eq!(given_as(Family::Sound, "a.mp3", ""), "audio/mpeg");
        assert_eq!(given_as(Family::Picture, "a.JPG", ""), "image/jpeg");
        assert_eq!(
            given_as(Family::Film, "a.mov", "application/octet-stream"),
            "video/mp4"
        );
    }

    #[test]
    fn a_long_text_is_cut_where_a_letter_ends() {
        let one = |text: String| Read { text };
        let (all, is_cut) = words(Pieces {
            items: vec![one("a".into()), one("b".into())],
        });
        assert_eq!((all.as_str(), is_cut), ("a\nb", false));
        let (all, is_cut) = words(Pieces {
            items: vec![one("é".repeat(MOST + 3))],
        });
        assert_eq!((all.chars().count(), is_cut), (MOST, true));
    }
}
