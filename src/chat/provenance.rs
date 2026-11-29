//! Provenance d'une parole d'origine : qui l'a écrite, établi par l'authentification.
//!
//! Un seul producteur de l'acteur : le sujet (`Claims.sub`) d'un jeton d'accès ordinaire,
//! UUID non nil. Ni le corps de la requête, ni le propriétaire de la session
//! (`ChatSession.owner` désigne le créateur, pas l'auteur attesté d'une parole), ni un
//! service, ni un jeton typé (MCP) ne fournissent l'acteur. Une parole sans acteur établi
//! (historique, anonyme, jeton typé, sujet absent) reste sans attribution : jamais déduite.

use crate::auth::jwt::Claims;
use uuid::Uuid;

/// Auteur authentifié d'une parole d'origine. Absent quand il n'est pas établi.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TurnProvenance {
    pub actor: Uuid,
}

impl TurnProvenance {
    /// La provenance des `claims` de la requête (`None` : aucune identité, pas d'attribution).
    // Branché par la tranche REST/WS suivante (voir la note de la branche).
    #[allow(dead_code)]
    pub fn from_claims(claims: Option<&Claims>) -> Option<Self> {
        let claims = claims?;
        Self::from_identity(&claims.sub, claims.token_type.as_deref())
    }

    /// Décision pure, fail-closed : un sujet UUID non nil, et seulement un jeton d'accès
    /// ordinaire (`token_type` absent). Tout autre type de jeton (MCP ou inconnu) refuse.
    #[allow(dead_code)]
    pub fn from_identity(sub: &str, token_type: Option<&str>) -> Option<Self> {
        if token_type.is_some() {
            return None;
        }
        let actor = Uuid::parse_str(sub).ok()?;
        if actor.is_nil() {
            return None;
        }
        Some(Self { actor })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HUMAN: &str = "7f3c2a1e-9b8d-4c6e-a1f0-2d3e4f5a6b7c";

    #[test]
    fn an_ordinary_access_token_with_a_uuid_subject_is_the_actor() {
        let p = TurnProvenance::from_identity(HUMAN, None).expect("a person is attributed");
        assert_eq!(p.actor, Uuid::parse_str(HUMAN).unwrap());
    }

    #[test]
    fn the_nil_subject_of_the_anonymous_mode_is_never_attributed() {
        assert_eq!(
            TurnProvenance::from_identity(&Uuid::nil().to_string(), None),
            None
        );
    }

    #[test]
    fn a_subject_that_is_not_a_uuid_is_never_attributed() {
        assert_eq!(TurnProvenance::from_identity("owner-name", None), None);
        assert_eq!(TurnProvenance::from_identity("", None), None);
    }

    #[test]
    fn a_typed_token_is_refused_even_with_a_uuid_subject() {
        assert_eq!(TurnProvenance::from_identity(HUMAN, Some("mcp")), None);
        assert_eq!(TurnProvenance::from_identity(HUMAN, Some("unknown")), None);
    }

    #[test]
    fn no_identity_means_no_attribution() {
        assert_eq!(TurnProvenance::from_claims(None), None);
    }
}
