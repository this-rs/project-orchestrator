//! Provenance d'une parole d'origine : qui l'a écrite, établi par l'authentification.
//!
//! Un seul producteur de l'acteur : le sujet (`Claims.sub`) d'un humain authentifié
//! (`Claims::is_human()`, et pas le compte de service du serveur), UUID non nil. Ni le corps
//! de la requête, ni le propriétaire de la session (`ChatSession.owner` désigne le créateur,
//! pas l'auteur attesté d'une parole), ni un service, ni un jeton typé (MCP, session
//! d'agent) ne fournissent l'acteur. Une parole sans acteur établi (historique, anonyme,
//! service, jeton typé, sujet non UUID) reste sans attribution : jamais déduite.
//!
//! Le stockage est une PROPRIÉTÉ PRIVÉE de la ligne d'événement, écrite dans la même
//! écriture que la ligne (jamais en seconde écriture : un arrêt entre les deux perdrait la
//! provenance d'une parole déjà acquittée). Les lecteurs de la trace (`get_chat_events`,
//! REST, replay) ne la voient pas : elle ne se lit que par
//! `ChatStore::get_chat_event_provenance(session, event)`.

use crate::auth::jwt::Claims;
use crate::neo4j::models::ChatEventRecord;
use anyhow::{bail, Result};
use uuid::Uuid;

/// Nom (propriété privée du nœud) de l'acteur : partagé par les backends.
pub const PROVENANCE_ACTOR_KEY: &str = "provenance_actor";
/// Nom (propriété privée du nœud) du texte visible, avant tout enrichissement.
pub const PROVENANCE_VISIBLE_TEXT_KEY: &str = "provenance_visible_text";

/// Auteur authentifié d'une parole d'origine. Absent quand il n'est pas établi.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TurnProvenance {
    pub actor: Uuid,
}

impl TurnProvenance {
    /// La provenance des `claims` de la requête (`None` : aucune identité établie, donc
    /// aucune attribution). Fail-closed : un humain (`is_human`, ni jeton typé ni
    /// anonyme), qui n'est pas le compte de service, au sujet UUID non nil.
    // Branché par la tranche REST/WS suivante (voir la note de la branche).
    #[allow(dead_code)]
    pub fn from_claims(claims: Option<&Claims>) -> Option<Self> {
        let claims = claims?;
        if !claims.is_human() || claims.is_service_account() {
            return None;
        }
        let actor = Uuid::parse_str(&claims.sub).ok()?;
        if actor.is_nil() {
            return None;
        }
        Some(Self { actor })
    }
}

/// La seule ligne qui porte une provenance : un `user_message`, son auteur établi, et le
/// texte que la personne a vu et tapé (AVANT toute composition ou enrichissement).
#[derive(Debug, Clone)]
pub struct AttributedChatEvent {
    pub record: ChatEventRecord,
    pub provenance: TurnProvenance,
    pub visible_text: String,
}

impl AttributedChatEvent {
    /// Refuse ce qui n'est pas une parole d'une personne : une ligne d'un autre type.
    ///
    /// Le texte visible est pris tel que tapé, VIDE compris : le WebSocket accepte un tour
    /// fait de pièces jointes seules (aucun contrôle de contenu vide sur ce trajet, à la
    /// différence du REST qui répond 400). Un texte vide authentique n'est donc pas une
    /// absence : il se relit `Some("")`, l'absence de propriété se relit `None`.
    pub fn new(
        record: ChatEventRecord,
        provenance: TurnProvenance,
        visible_text: String,
    ) -> Result<Self> {
        if record.event_type != "user_message" {
            bail!(
                "only a user_message can carry a provenance, not `{}`",
                record.event_type
            );
        }
        Ok(Self {
            record,
            provenance,
            visible_text,
        })
    }
}

/// Ce qu'un ingress direct (REST, WS sans file) transmet pour la parole qu'il reçoit :
/// l'auteur établi et le texte tapé, AVANT `compose_user_message`. Jamais construit
/// depuis le corps de la requête pour l'auteur.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnAttribution {
    pub provenance: TurnProvenance,
    pub visible_text: String,
}

impl TurnAttribution {
    /// `None` quand l'auteur n'est pas établi (voir [`TurnProvenance::from_claims`]) : la
    /// ligne est alors écrite sans provenance, comme avant.
    pub fn from_ingress(claims: Option<&Claims>, visible_text: &str) -> Option<Self> {
        Some(Self {
            provenance: TurnProvenance::from_claims(claims)?,
            visible_text: visible_text.to_string(),
        })
    }
}

/// Ce que la ligne `user_message` d'un tour garde de son admission : l'id du tour (sinon un
/// id neuf) et, pour la parole directe d'une personne, sa provenance (écrite dans la même
/// écriture que la ligne). `Default` : ni l'un ni l'autre, le comportement historique.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TurnStamp {
    pub id: Option<Uuid>,
    pub attribution: Option<TurnAttribution>,
}

/// Ce que la surface de lecture privée rend pour une ligne attribuée. `None` côté lecteur
/// pour toute ligne stockée sans provenance (tout l'historique).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredProvenance {
    pub provenance: TurnProvenance,
    pub visible_text: String,
}

/// Une propriété privée telle qu'un backend la trouve sur la ligne.
///
/// `Debug` est écrit à la main et ne rend JAMAIS la valeur : un `{:?}` (message d'erreur,
/// assertion, journal) ne doit pas faire fuir l'auteur ni le texte tapé.
#[derive(Clone, PartialEq, Eq)]
pub enum RawProp {
    /// La propriété n'existe pas (ou vaut `null`).
    Absent,
    /// Une chaîne, éventuellement vide.
    Text(String),
    /// Présente, mais pas une chaîne.
    NotText,
}

impl RawProp {
    /// Le genre de la valeur, sans la valeur : ce qu'une erreur peut dire.
    pub fn kind(&self) -> &'static str {
        match self {
            RawProp::Absent => "absent",
            RawProp::Text(_) => "text",
            RawProp::NotText => "not_text",
        }
    }
}

impl std::fmt::Debug for RawProp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RawProp::{}", self.kind())
    }
}

/// Décodage commun aux backends, fail-closed. Trois issues distinctes :
/// - les deux propriétés absentes : ligne historique ou non attribuée, `Ok(None)` ;
/// - les deux présentes, sur un `user_message`, acteur UUID non nil : `Ok(Some(..))`,
///   texte vide compris ;
/// - tout le reste (une seule présente, valeur non textuelle, acteur invalide ou nil,
///   provenance sur une ligne d'un autre type) : `Err`, jamais une attribution devinée.
pub fn decode_stored_provenance(
    event_type: &str,
    actor: RawProp,
    visible_text: RawProp,
) -> Result<Option<StoredProvenance>> {
    match (actor, visible_text) {
        (RawProp::Absent, RawProp::Absent) => Ok(None),
        (RawProp::Text(actor), RawProp::Text(visible_text)) => {
            if event_type != "user_message" {
                bail!("a provenance on a `{event_type}` line: refused");
            }
            let actor = Uuid::parse_str(&actor)
                .map_err(|_| anyhow::anyhow!("a stored provenance actor that is not a UUID"))?;
            if actor.is_nil() {
                bail!("a stored provenance with the nil actor: refused");
            }
            Ok(Some(StoredProvenance {
                provenance: TurnProvenance { actor },
                visible_text,
            }))
        }
        // The error names the FIELDS and the KIND of what was found, never a value: the
        // actor and the typed text are private.
        (actor, visible_text) => bail!(
            "a partial or non-text stored provenance ({PROVENANCE_ACTOR_KEY}: {}, {PROVENANCE_VISIBLE_TEXT_KEY}: {}): refused",
            actor.kind(),
            visible_text.kind()
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::jwt::{TOKEN_TYPE_AGENT_SESSION, TOKEN_TYPE_MCP};

    const HUMAN: &str = "7f3c2a1e-9b8d-4c6e-a1f0-2d3e4f5a6b7c";

    fn person(sub: &str) -> Claims {
        Claims::person(sub, "ada@example.org", "Ada")
    }

    fn typed(token_type: &str) -> Claims {
        let mut claims = person(HUMAN);
        claims.token_type = Some(token_type.to_string());
        claims
    }

    #[test]
    fn a_signed_in_person_is_the_actor() {
        let p = TurnProvenance::from_claims(Some(&person(HUMAN))).expect("attributed");
        assert_eq!(p.actor, Uuid::parse_str(HUMAN).unwrap());
    }

    #[test]
    fn the_server_service_account_is_never_attributed_even_with_a_uuid_subject() {
        // `is_human()` alone accepts it (no token type, not the nil subject).
        let service = Claims::service_account(HUMAN);
        assert!(service.is_human(), "the premise: is_human alone lets it in");
        assert_eq!(TurnProvenance::from_claims(Some(&service)), None);
    }

    #[test]
    fn the_anonymous_mode_is_never_attributed() {
        assert_eq!(
            TurnProvenance::from_claims(Some(&Claims::anonymous())),
            None
        );
        assert_eq!(
            TurnProvenance::from_claims(Some(&person(&Uuid::nil().to_string()))),
            None
        );
    }

    #[test]
    fn a_subject_that_is_not_a_uuid_is_never_attributed() {
        assert_eq!(
            TurnProvenance::from_claims(Some(&person("owner-name"))),
            None
        );
        assert_eq!(TurnProvenance::from_claims(Some(&person(""))), None);
    }

    #[test]
    fn typed_tokens_are_refused_even_with_a_uuid_subject() {
        assert_eq!(
            TurnProvenance::from_claims(Some(&typed(TOKEN_TYPE_MCP))),
            None
        );
        assert_eq!(
            TurnProvenance::from_claims(Some(&typed(TOKEN_TYPE_AGENT_SESSION))),
            None
        );
        assert_eq!(TurnProvenance::from_claims(Some(&typed("unknown"))), None);
    }

    #[test]
    fn no_identity_means_no_attribution() {
        assert_eq!(TurnProvenance::from_claims(None), None);
    }

    fn record(event_type: &str) -> ChatEventRecord {
        ChatEventRecord {
            id: Uuid::new_v4(),
            session_id: Uuid::new_v4(),
            seq: 1,
            event_type: event_type.to_string(),
            data: "{}".to_string(),
            created_at: chrono::Utc::now(),
        }
    }

    #[test]
    fn only_a_user_message_can_be_attributed_and_an_empty_typed_text_is_kept() {
        let provenance = TurnProvenance {
            actor: Uuid::new_v4(),
        };
        assert!(AttributedChatEvent::new(record("user_message"), provenance, "hi".into()).is_ok());
        assert!(
            AttributedChatEvent::new(record("assistant_text"), provenance, "hi".into()).is_err()
        );
        // An attachment-only turn (WS): the typed text is authentically empty.
        let empty = AttributedChatEvent::new(record("user_message"), provenance, String::new())
            .expect("an empty typed text is not an absence");
        assert_eq!(empty.visible_text, "");
    }

    #[test]
    fn ingress_attribution_needs_an_established_author() {
        let a = TurnAttribution::from_ingress(Some(&person(HUMAN)), "typed").unwrap();
        assert_eq!(a.visible_text, "typed");
        assert_eq!(
            TurnAttribution::from_ingress(Some(&Claims::service_account(HUMAN)), "typed"),
            None
        );
        assert_eq!(TurnAttribution::from_ingress(None, "typed"), None);
    }

    fn text(s: &str) -> RawProp {
        RawProp::Text(s.to_string())
    }

    #[test]
    fn decoding_tells_absent_valid_and_invalid_apart() {
        // Historical line: nothing stored, nothing read.
        assert_eq!(
            decode_stored_provenance("user_message", RawProp::Absent, RawProp::Absent).unwrap(),
            None
        );
        assert_eq!(
            decode_stored_provenance("assistant_text", RawProp::Absent, RawProp::Absent).unwrap(),
            None
        );
        // Valid, the empty typed text included.
        let read = decode_stored_provenance("user_message", text(HUMAN), text(""))
            .unwrap()
            .unwrap();
        assert_eq!(read.provenance.actor, Uuid::parse_str(HUMAN).unwrap());
        assert_eq!(read.visible_text, "");
        // Invalid: refused, never guessed.
        for (event_type, actor, visible) in [
            ("user_message", text(HUMAN), RawProp::Absent),
            ("user_message", RawProp::Absent, text("x")),
            ("user_message", RawProp::NotText, text("x")),
            ("user_message", text(HUMAN), RawProp::NotText),
            ("user_message", text("owner-name"), text("x")),
            ("user_message", text(&Uuid::nil().to_string()), text("x")),
            ("assistant_text", text(HUMAN), text("x")),
        ] {
            assert!(
                decode_stored_provenance(event_type, actor.clone(), visible.clone()).is_err(),
                "{event_type} {actor:?} {visible:?}"
            );
        }
    }

    #[test]
    fn a_refusal_names_fields_and_kinds_never_the_private_values() {
        const SECRET_ACTOR: &str = "PRIVATE-ACTOR-NOT-A-UUID";
        const SECRET_TEXT: &str = "PRIVATE-TYPED-TEXT";
        let nil = Uuid::nil().to_string();
        let cases: Vec<(&str, RawProp, RawProp)> = vec![
            // Partial: one side present (a valid actor, then a typed text), the other not.
            ("user_message", text(HUMAN), RawProp::Absent),
            ("user_message", RawProp::Absent, text(SECRET_TEXT)),
            // Non-text on one side, a typed text on the other.
            ("user_message", RawProp::NotText, text(SECRET_TEXT)),
            ("user_message", text(HUMAN), RawProp::NotText),
            // Invalid actor, nil actor, and a provenance on another event type.
            ("user_message", text(SECRET_ACTOR), text(SECRET_TEXT)),
            ("user_message", text(&nil), text(SECRET_TEXT)),
            ("assistant_text", text(HUMAN), text(SECRET_TEXT)),
        ];
        for (index, (event_type, actor, visible)) in cases.into_iter().enumerate() {
            let error =
                decode_stored_provenance(event_type, actor.clone(), visible.clone()).unwrap_err();
            let shown = [
                error.to_string(),
                format!("{error}"),
                format!("{error:?}"),
                format!("{error:#}"),
            ];
            for rendering in &shown {
                for private in [HUMAN, SECRET_ACTOR, SECRET_TEXT] {
                    // The case index, not the rendering: a failure must not print the value.
                    assert!(
                        !rendering.contains(private),
                        "case {index}: an error rendering carries a private value"
                    );
                }
            }
            // The raw values themselves never show their content in a Debug either.
            for raw in [&actor, &visible] {
                let debug = format!("{raw:?}");
                for private in [HUMAN, SECRET_ACTOR, SECRET_TEXT] {
                    assert!(
                        !debug.contains(private),
                        "case {index}: RawProp Debug leaks"
                    );
                }
            }
        }
        // What the partial refusal does say: the field names and the kinds.
        let said = decode_stored_provenance("user_message", text(HUMAN), RawProp::NotText)
            .unwrap_err()
            .to_string();
        assert!(said.contains(PROVENANCE_ACTOR_KEY), "{said}");
        assert!(said.contains(PROVENANCE_VISIBLE_TEXT_KEY), "{said}");
        assert!(said.contains("not_text"), "{said}");
    }

    // Witnesses on the mock store (the one every manager test runs on).

    use crate::neo4j::mock::MockGraphStore;
    use crate::neo4j::traits::ChatStore;

    fn attributed(session_id: Uuid, id: Uuid, text: &str) -> AttributedChatEvent {
        let mut r = record("user_message");
        r.id = id;
        r.session_id = session_id;
        AttributedChatEvent::new(
            r,
            TurnProvenance {
                actor: Uuid::parse_str(HUMAN).unwrap(),
            },
            text.to_string(),
        )
        .unwrap()
    }

    #[tokio::test]
    async fn mock_two_lines_with_the_same_event_id_are_ambiguous_and_refused() {
        let store = MockGraphStore::new();
        let (s, id) = (Uuid::new_v4(), Uuid::new_v4());
        store
            .store_attributed_chat_event(s, attributed(s, id, "a"))
            .await
            .unwrap();
        store
            .store_attributed_chat_event(s, attributed(s, id, "b"))
            .await
            .unwrap();
        assert!(store.get_chat_event_provenance(s, id).await.is_err());
    }

    #[tokio::test]
    async fn mock_deleting_the_events_deletes_their_provenance() {
        let store = MockGraphStore::new();
        let (s, id) = (Uuid::new_v4(), Uuid::new_v4());
        store
            .store_attributed_chat_event(s, attributed(s, id, "a"))
            .await
            .unwrap();
        assert!(store
            .get_chat_event_provenance(s, id)
            .await
            .unwrap()
            .is_some());
        store.delete_chat_events(s).await.unwrap();
        assert!(store
            .get_chat_event_provenance(s, id)
            .await
            .unwrap()
            .is_none());
        assert!(store.chat_event_provenance.read().await.is_empty());
    }

    #[tokio::test]
    async fn mock_historical_lines_read_none_and_an_empty_text_reads_back_empty() {
        let store = MockGraphStore::new();
        let s = Uuid::new_v4();
        let mut historical = record("user_message");
        historical.session_id = s;
        let historical_id = historical.id;
        store.store_chat_events(s, vec![historical]).await.unwrap();
        assert!(store
            .get_chat_event_provenance(s, historical_id)
            .await
            .unwrap()
            .is_none());
        let id = Uuid::new_v4();
        store
            .store_attributed_chat_event(s, attributed(s, id, ""))
            .await
            .unwrap();
        let read = store
            .get_chat_event_provenance(s, id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(read.visible_text, "");
        // Scoped to the session.
        assert!(store
            .get_chat_event_provenance(Uuid::new_v4(), id)
            .await
            .unwrap()
            .is_none());
    }
}
