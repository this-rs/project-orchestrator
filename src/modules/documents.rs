//! The files that somebody attaches to a project, a conversation, a task…: sent, listed, read, given back, deleted.
//!
//! - `GET`, `POST` `/api/documents`
//! - `GET`, `DELETE` `/api/documents/{document_id}`
//! - `GET   /api/documents/{document_id}/chunks`, `/raw`
//!
//! What becomes of a file is in [`crate::documents::ingest`].

use axum::extract::multipart::{Field, MultipartError};
use axum::extract::{DefaultBodyLimit, Multipart, Path, Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use uuid::Uuid;

use super::code::Server;
use super::{Domain, Entity};
use crate::api::handlers::{normalize_slug, OrchestratorState, INTERNAL_ERROR_MESSAGE};
use crate::documents::ingest::{
    self, content_type_for, DocumentError, EntityLink, Ingestor, Place, FALLBACK_FILENAME,
};
use crate::documents::{DocumentStore, MAX_BLOB_BYTES};
use crate::events::{EntityType as Changed, EventEmitter};
use crate::neo4j::document::{Document, DocumentChunk};
#[allow(unused_imports)]
use crate::neo4j::traits::*;
use crate::notes::EntityType;

/// What a request weighs on top of its file: the frontiers of its parts, and its other fields. Without it, a file of the
/// greatest size would be refused for the size of the request, when the honest answer is about that of the file.
const AROUND_THE_FILE: u64 = 1024 * 1024;

/// 2 MiB by default, less than an ordinary PDF, and the refusal says nothing of the size.
fn body_limit() -> usize {
    usize::try_from(MAX_BLOB_BYTES.saturating_add(AROUND_THE_FILE)).unwrap_or(usize::MAX)
}

pub(super) fn domain(state: &OrchestratorState) -> Domain {
    Domain {
        name: "documents",
        entities: protected_routes(state),
    }
}

fn protected_routes(state: &OrchestratorState) -> Vec<Entity> {
    let documents = Router::new()
        .route("/api/documents", get(listed).post(sent))
        .layer(DefaultBodyLimit::max(body_limit()))
        .route("/api/documents/{document_id}", get(one).delete(delete))
        .route("/api/documents/{document_id}/chunks", get(chunks))
        .route("/api/documents/{document_id}/raw", get(raw))
        .with_state(state.clone());
    vec![Entity::new("document", "documents", documents)]
}

type Result<T> = std::result::Result<T, DocumentError>;

fn status(error: &DocumentError) -> StatusCode {
    match error {
        DocumentError::TooLarge(_) => StatusCode::PAYLOAD_TOO_LARGE,
        DocumentError::UnsupportedFormat(_) => StatusCode::UNSUPPORTED_MEDIA_TYPE,
        // Not 415: the format is known, this build cannot read it, and the file has no fault.
        DocumentError::FeatureDisabled(_) => StatusCode::NOT_IMPLEMENTED,
        DocumentError::Unprocessable(_) => StatusCode::UNPROCESSABLE_ENTITY,
        DocumentError::BadRequest(_) => StatusCode::BAD_REQUEST,
        DocumentError::NotFound(_) => StatusCode::NOT_FOUND,
        DocumentError::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

impl IntoResponse for DocumentError {
    fn into_response(self) -> Response {
        let says = match &self {
            // What the base or the disk says is not for who asks.
            Self::Internal(error) => {
                tracing::error!(?error, "internal server error (documents)");
                INTERNAL_ERROR_MESSAGE.to_string()
            }
            _ => self.to_string(),
        };
        (status(&self), Json(json!({"error": says}))).into_response()
    }
}

// ============================================================================
// Sending one
// ============================================================================

#[derive(Default)]
struct Sent {
    file: Option<(Vec<u8>, String)>,
    project_id: Option<Uuid>,
    session_id: Option<Uuid>,
    entity_type: Option<String>,
    entity_id: Option<String>,
}

/// `file`, and where it goes: `project_id`, `session_id`, `entity_type` with `entity_id`. The other fields are for a later
/// version.
async fn sent(State(state): Server, parts: Multipart) -> Result<Response> {
    let sent = read(parts).await?;
    let unread = |why: &str| DocumentError::Unprocessable(why.into());
    let mut place = Place {
        project_id: sent.project_id,
        session_id: sent.session_id,
        entity: entity(sent.entity_type.as_deref(), sent.entity_id.as_deref())?,
    };
    // A project is no entity like another: its documents are listed by it.
    if let Some((EntityType::Project, id)) = &place.entity {
        let id = id.parse();
        let id = id.map_err(|_| unread("`entity_id` is not a valid project UUID"))?;
        place.project_id = place.project_id.or(Some(id));
        place.entity = None;
    }
    let (bytes, name) = sent
        .file
        .ok_or_else(|| unread("no `file` field in the request"))?;
    let ingestor = Ingestor::of(&state.orchestrator);
    let (document, _) = ingestor.ingest(bytes, &name, place).await?;
    let says = json!({"filename": document.filename});
    let (id, project) = (document.id.to_string(), document.project_id);
    let project = project.map(|project| project.to_string());
    let bus = &state.event_bus;
    bus.emit_created(Changed::Document, &id, says, project);
    Ok((StatusCode::CREATED, Json(document)).into_response())
}

/// Both or neither, of a kind that is known.
fn entity(kind: Option<&str>, id: Option<&str>) -> Result<EntityLink> {
    let given = |text: Option<&str>| Some(text?.trim().to_string()).filter(|it| !it.is_empty());
    let unread = |why: String| Err(DocumentError::Unprocessable(why));
    match (given(kind), given(id)) {
        (None, None) => Ok(None),
        (Some(kind), Some(id)) => match kind.parse() {
            Ok(kind) => Ok(Some((kind, id))),
            Err(_) => unread(format!("unknown `entity_type` {kind:?}")),
        },
        _ => unread("`entity_type` and `entity_id` must be given together".into()),
    }
}

async fn read(mut parts: Multipart) -> Result<Sent> {
    let mut sent = Sent::default();
    while let Some(field) = parts.next_field().await.map_err(cut)? {
        match field.name().unwrap_or_default() {
            "file" => {
                let name = field.file_name().unwrap_or(FALLBACK_FILENAME).to_string();
                sent.file = Some((field.bytes().await.map_err(cut)?.to_vec(), name));
            }
            "project_id" => sent.project_id = id(field, "project_id").await?,
            "session_id" => sent.session_id = id(field, "session_id").await?,
            "entity_type" => sent.entity_type = Some(field.text().await.map_err(cut)?),
            "entity_id" => sent.entity_id = Some(field.text().await.map_err(cut)?),
            _ => {}
        }
    }
    Ok(sent)
}

/// None when the field is empty.
async fn id(field: Field<'_>, name: &str) -> Result<Option<Uuid>> {
    let text = field.text().await.map_err(cut)?;
    let given = Some(text.trim()).filter(|text| !text.is_empty());
    let unread = |_| DocumentError::Unprocessable(format!("`{name}` is not a valid UUID"));
    given.map(str::parse).transpose().map_err(unread)
}

fn cut(error: MultipartError) -> DocumentError {
    match error.status() {
        StatusCode::PAYLOAD_TOO_LARGE => {
            let limit = format!("upload exceeds the {MAX_BLOB_BYTES} byte limit: {error}");
            DocumentError::TooLarge(limit)
        }
        _ => DocumentError::Unprocessable(format!("malformed multipart request: {error}")),
    }
}

// ============================================================================
// Reading them
// ============================================================================

#[derive(Deserialize)]
struct Of {
    project_id: Option<Uuid>,
    session_id: Option<Uuid>,
    entity_type: Option<String>,
    entity_id: Option<String>,
    /// Those of its projects
    workspace_slug: Option<String>,
    /// Words of the name of the file
    search: Option<String>,
    limit: Option<usize>,
    offset: Option<usize>,
}

/// Those of all that is named, the last first.
async fn listed(State(state): Server, Query(of): Query<Of>) -> Result<Json<Value>> {
    let graph = state.orchestrator.neo4j();
    let linked = entity(of.entity_type.as_deref(), of.entity_id.as_deref())?;
    let (project, linked) = match linked {
        Some((EntityType::Project, id)) => {
            let unread = |_| DocumentError::Unprocessable("`entity_id` is not a UUID".into());
            (Some(id.parse().map_err(unread)?), None)
        }
        linked => (of.project_id, linked),
    };
    let its_projects = match normalize_slug(of.workspace_slug.as_deref()) {
        Some(slug) => Some(projects_of(&state, slug).await?),
        None => None,
    };
    let mut documents: Vec<Document> = match (&linked, project, of.session_id, &its_projects) {
        (Some((kind, id)), ..) => graph.get_documents_for_entity(kind, id).await?,
        (None, Some(project), ..) => graph.list_project_documents(project).await?,
        (None, None, Some(session), _) => {
            let (kind, id) = (EntityType::ChatSession, session.to_string());
            graph.get_documents_for_entity(&kind, &id).await?
        }
        (None, None, None, Some(projects)) => {
            let mut all = Vec::new();
            for project in projects {
                all.extend(graph.list_project_documents(*project).await?);
            }
            all.sort_by(|a, b| (b.created_at, b.id).cmp(&(a.created_at, a.id)));
            all
        }
        (None, None, None, None) => {
            let nothing = "one of `project_id`, `workspace_slug`, `session_id` or `entity_type` + \
                           `entity_id` is required";
            return Err(DocumentError::BadRequest(nothing.into()));
        }
    };
    let is = |asked: Option<Uuid>, its: Option<Uuid>| asked.is_none() || asked == its;
    let within = |its: Option<Uuid>| {
        let projects = its_projects.as_ref();
        projects.is_none_or(|projects| its.is_some_and(|its| projects.contains(&its)))
    };
    let words = of.search.unwrap_or_default().trim().to_lowercase();
    documents.retain(|it| {
        is(project, it.project_id)
            && is(of.session_id, it.session_id)
            && within(it.project_id)
            && it.filename.to_lowercase().contains(&words)
    });
    let total = documents.len();
    let page = documents.into_iter().skip(of.offset.unwrap_or(0));
    let page: Vec<Document> = page.take(of.limit.unwrap_or(50)).collect();
    Ok(Json(json!({"items": page, "total": total})))
}

async fn projects_of(state: &OrchestratorState, workspace: &str) -> Result<Vec<Uuid>> {
    let graph = state.orchestrator.neo4j();
    let found = graph.get_workspace_by_slug(workspace).await?;
    let unknown = || DocumentError::NotFound(format!("no workspace {workspace:?}"));
    let projects = graph.list_workspace_projects(found.ok_or_else(unknown)?.id);
    Ok(projects.await?.into_iter().map(|it| it.id).collect())
}

async fn document(state: &OrchestratorState, id: Uuid) -> Result<Document> {
    let found = state.orchestrator.neo4j().get_document(id).await?;
    found.ok_or_else(|| lost(id))
}

fn lost(id: Uuid) -> DocumentError {
    DocumentError::NotFound(format!("no document {id}"))
}

/// What is known of it: its text is in its pieces.
async fn one(State(state): Server, Path(id): Path<Uuid>) -> Result<Json<Document>> {
    document(&state, id).await.map(Json)
}

/// Its text, in order. Its vectors are hundreds of numbers a piece, that nobody here has a use for.
async fn chunks(State(state): Server, Path(id): Path<Uuid>) -> Result<Json<Value>> {
    document(&state, id).await?;
    let chunks = state.orchestrator.neo4j().get_document_chunks(id).await?;
    let told: Vec<Value> = chunks.iter().map(piece).collect();
    Ok(Json(json!({"total": told.len(), "items": told})))
}

fn piece(chunk: &DocumentChunk) -> Value {
    let mut told = json!({
        "id": chunk.id,
        "text": chunk.text,
        "start": chunk.start_byte,
        "end": chunk.end_byte,
        "ordinal": chunk.ordinal,
    });
    if let Some(page) = chunk.page {
        told["page"] = json!(page);
    }
    told
}

/// Its bytes, as they were sent.
async fn raw(State(state): Server, Path(id): Path<Uuid>) -> Result<Response> {
    let document = document(&state, id).await?;
    let store = DocumentStore::from_config(state.orchestrator.config());
    let bytes = store.get(&document.sha256)?;
    // That of its format, for one that was kept before its type was.
    let its = || content_type_for(document.format).to_string();
    let kind = document.mime_type.clone().unwrap_or_else(its);
    let name = named(&document.filename);
    let headers = [
        (header::CONTENT_TYPE, kind),
        (
            header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"{name}\""),
        ),
        // A download of whatever the bytes are, never sniffed into something that a browser would run.
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff".into()),
    ];
    Ok((headers, bytes).into_response())
}

/// A name for a header, in ASCII: the true one is in the document.
fn named(name: &str) -> String {
    let plain = |c: char| (c == ' ' || c.is_ascii_graphic()) && c != '"' && c != '\\';
    name.chars()
        .map(|c| if plain(c) { c } else { '_' })
        .collect()
}

/// With its pieces, and its bytes when no other document has them.
async fn delete(State(state): Server, Path(id): Path<Uuid>) -> Result<StatusCode> {
    let project = document(&state, id).await?.project_id;
    let store = DocumentStore::from_config(state.orchestrator.config());
    match ingest::delete(state.orchestrator.neo4j(), &store, id).await? {
        true => {
            let (id, project) = (id.to_string(), project.map(|it| it.to_string()));
            state
                .event_bus
                .emit_deleted(Changed::Document, &id, project);
            Ok(StatusCode::NO_CONTENT)
        }
        false => Err(lost(id)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::documents::ExtractError;

    /// Seven answers to seven things: folded together, somebody sends again a file that this server cannot read.
    #[test]
    fn each_refusal_has_a_status_of_its_own() {
        use DocumentError::*;
        let said = |error: DocumentError| status(&error).as_u16();
        let disabled = ExtractError::FeatureDisabled {
            format: "PDF",
            feature: "pdf",
        };
        let sniffed = "\\xff (.bin)".to_string();
        let statuses = [
            said(TooLarge("x".into())),
            said(ExtractError::UnsupportedFormat { sniffed }.into()),
            said(disabled.into()),
            said(Unprocessable("x".into())),
            said(BadRequest("x".into())),
            said(NotFound("x".into())),
            said(Internal(anyhow::anyhow!("x"))),
        ];
        assert_eq!(statuses, [413, 415, 501, 422, 400, 404, 500]);
    }

    #[tokio::test]
    async fn what_the_base_says_is_not_told() {
        let error = anyhow::anyhow!("bolt://secret-host:7687 /var/blobs/x");
        let answer = DocumentError::Internal(error).into_response();
        let body = axum::body::to_bytes(answer.into_body(), 4096).await;
        let expected = json!({"error": INTERNAL_ERROR_MESSAGE}).to_string();
        assert_eq!(body.unwrap(), expected.as_bytes());
    }

    #[test]
    fn a_name_in_a_header_ends_neither_the_name_nor_the_header() {
        assert_eq!(named("a\"b\\c\r\nd é.txt"), "a_b_c__d _.txt");
    }

    #[test]
    fn a_file_of_the_greatest_size_fits_in_a_request() {
        assert!(body_limit() as u64 > MAX_BLOB_BYTES);
    }
}
