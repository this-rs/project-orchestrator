use std::io::{self, Write};
use std::path::Path;

use base64::{engine::general_purpose::STANDARD, Engine};
use tauri::Manager;
use tauri_plugin_dialog::DialogExt;

use crate::ipc::{check_origin, IpcError};

const DEFAULT_FILENAME: &str = "document";

/// Let the person choose where to save a document fetched through the local engine.
#[tauri::command]
pub async fn po_save_original(
    webview: tauri::Webview,
    filename: String,
    body_base64: String,
) -> Result<(), IpcError> {
    check_origin(&webview)?;
    // JSON carries the bytes through both Tauri IPC implementations.
    let bytes = STANDARD
        .decode(body_base64)
        .map_err(|e| IpcError::Body(format!("invalid document bytes: {e}")))?;
    let filename = suggested_filename(&filename);

    let (selection, selected) = tokio::sync::oneshot::channel();
    webview
        .app_handle()
        .dialog()
        .file()
        .set_parent(&webview.window())
        .set_file_name(filename)
        .save_file(move |path| {
            let _ = selection.send(path);
        });

    let path = selected
        .await
        .map_err(|e| IpcError::Body(format!("save dialog failed: {e}")))?;
    let Some(path) = path else {
        return Ok(());
    };
    let path = path
        .into_path()
        .map_err(|e| IpcError::Body(format!("invalid save destination: {e}")))?;
    tokio::task::spawn_blocking(move || save_original(&path, &bytes))
        .await
        .map_err(|e| IpcError::Body(format!("save task failed: {e}")))?
        .map_err(|e| IpcError::Body(format!("could not save document: {e}")))
}

fn save_original(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let directory = path.parent().filter(|p| !p.as_os_str().is_empty());
    let mut staged = tempfile::NamedTempFile::new_in(directory.unwrap_or_else(|| Path::new(".")))?;
    staged.write_all(bytes)?;
    staged.as_file().sync_all()?;
    staged.persist(path)?;
    Ok(())
}

fn suggested_filename(filename: &str) -> String {
    let sanitized: String = filename
        .chars()
        .map(|ch| match ch {
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' => '_',
            ch if ch.is_control() => '_',
            ch => ch,
        })
        .collect();
    let name = sanitized.trim().trim_end_matches(['.', ' ']);
    if name.is_empty() || name.len() > 240 {
        return DEFAULT_FILENAME.into();
    }

    let stem = name.split('.').next().unwrap_or_default().trim_end();
    let stem = stem.to_ascii_uppercase();
    let is_device = matches!(
        stem.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) || stem
        .strip_prefix("COM")
        .or_else(|| stem.strip_prefix("LPT"))
        .is_some_and(|number| {
            matches!(
                number,
                "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
            )
        });
    if is_device {
        format!("_{name}")
    } else {
        name.into()
    }
}

#[cfg(test)]
mod tests {
    use super::{save_original, suggested_filename};

    #[test]
    fn preserves_the_unicode_name_and_extension() {
        assert_eq!(suggested_filename("Résumé + plan.pdf"), "Résumé + plan.pdf");
    }

    #[test]
    fn strips_path_syntax_controls_and_windows_device_names() {
        for (input, expected) in [
            ("C:\\dir/file\0.pdf.  ", "C__dir_file_.pdf"),
            ("..", "document"),
            ("aux.txt", "_aux.txt"),
            ("LPT².pdf", "_LPT².pdf"),
        ] {
            assert_eq!(suggested_filename(input), expected);
        }
    }

    #[test]
    fn falls_back_to_a_simple_name_when_a_suggestion_is_missing_or_too_long() {
        assert_eq!(suggested_filename(""), "document");
        let too_long = format!("{}.pdf", "a".repeat(256));
        assert_eq!(suggested_filename(&too_long), "document");
    }

    #[test]
    fn saves_the_exact_bytes_to_the_selected_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("original.pdf");
        std::fs::write(&path, "previous version").unwrap();

        save_original(&path, &[0, 127, 255]).unwrap();

        assert_eq!(std::fs::read(&path).unwrap(), [0, 127, 255]);
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    }

    #[test]
    fn a_failed_replacement_keeps_the_destination_and_removes_the_staged_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("original.pdf");
        std::fs::create_dir(&path).unwrap();
        let existing = path.join("existing");
        std::fs::write(&existing, "keep").unwrap();

        assert!(save_original(&path, b"new content").is_err());

        assert_eq!(std::fs::read_to_string(&existing).unwrap(), "keep");
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    }
}
