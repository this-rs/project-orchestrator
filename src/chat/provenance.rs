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
    /// Refuse ce qui n'est pas une parole d'une personne : une ligne d'un autre type, ou
    /// un texte visible vide.
    #[allow(dead_code)]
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
        if visible_text.trim().is_empty() {
            bail!("a provenance needs the visible text of the message");
        }
        Ok(Self {
            record,
            provenance,
            visible_text,
        })
    }
}

/// Ce que la surface de lecture privée rend pour une ligne attribuée. `None` côté lecteur
/// pour toute ligne stockée sans provenance (tout l'historique).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredProvenance {
    pub provenance: TurnProvenance,
    pub visible_text: String,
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
    fn only_a_user_message_with_a_visible_text_can_be_attributed() {
        let provenance = TurnProvenance {
            actor: Uuid::new_v4(),
        };
        assert!(AttributedChatEvent::new(record("user_message"), provenance, "hi".into()).is_ok());
        assert!(
            AttributedChatEvent::new(record("assistant_text"), provenance, "hi".into()).is_err()
        );
        assert!(AttributedChatEvent::new(record("user_message"), provenance, "  ".into()).is_err());
    }
}
