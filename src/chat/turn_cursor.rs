//! Abonné de fin de tour : remet chaque `result` une seule fois, seulement pour
//! les sessions demandées par l'appelant, et n'avance le curseur qu'après accusé
//! de remise.
//!
//! Module sans dépendance (std seul) : aucune I/O, aucun réseau, aucune Neo4j.
//! Le transport (replay `/ws/chat/{id}?last_event=N`) et la session demandeuse
//! sont branchés par l'appelant.
//!
//! Hypothèse explicite : le rejeu est ordonné par `seq`. Une fin de tour
//! inférieure qui n'a jamais été observée est supposée couverte par le rejeu ;
//! le module ne peut pas la détecter seul.
#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};

/// Une frame persistante telle que le rejeu la fournit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnFrame {
    pub session_id: String,
    pub seq: i64,
    /// Type de l'événement (`result` pour une fin de tour).
    pub kind: String,
}

/// Une notification de fin de tour à remettre au superviseur.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnEnd {
    pub session_id: String,
    pub seq: i64,
}

/// Verdict d'une observation de frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Observed {
    /// Fin de tour retenue, à remettre.
    Queued,
    /// Déjà vue, en attente, en vol, acquittée, ou couverte par le curseur.
    Duplicate,
    /// Session hors du périmètre demandé : jamais remise.
    OutOfScope,
    /// Type d'événement qui n'est pas une fin de tour.
    Ignored,
    /// Trame live `seq=0` d'une fin de tour suivie : signal seul. Rien n'est remis,
    /// rien n'est acquitté, le curseur ne bouge pas. L'appelant relit la fin de tour
    /// durable via MCP, qui porte le vrai seq et seul sert à la déduplication.
    Signal,
}

#[derive(Debug, Default)]
pub struct TurnCursor {
    scope: HashSet<String>,
    /// Retenues, pas encore remises.
    pending: VecDeque<TurnEnd>,
    /// Remises, pas encore acquittées (session, seq).
    in_flight: BTreeSet<(String, i64)>,
    /// Acquittées (session, seq).
    acked: BTreeSet<(String, i64)>,
    /// Curseur monotone par session : tout `seq <=` cursor est acquitté ou couvert.
    cursors: BTreeMap<String, i64>,
}

impl TurnCursor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Remplace le périmètre des sessions suivies. Hors périmètre = refusé.
    pub fn set_scope<I, S>(&mut self, sessions: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.scope = sessions.into_iter().map(Into::into).collect();
    }

    /// Curseur à passer en `last_event` au prochain rejeu.
    pub fn cursor(&self, session: &str) -> i64 {
        self.cursors.get(session).copied().unwrap_or(0)
    }

    /// Observe une frame du rejeu ou du flux.
    pub fn observe(&mut self, frame: &TurnFrame) -> Observed {
        if !self.scope.contains(&frame.session_id) {
            return Observed::OutOfScope;
        }
        if frame.kind != "result" {
            return Observed::Ignored;
        }
        if frame.seq == 0 {
            // Signal live sans seq durable : jamais de remise, jamais de déduplication.
            return Observed::Signal;
        }
        if frame.seq <= self.cursor(&frame.session_id) {
            return Observed::Duplicate;
        }
        let key = (frame.session_id.clone(), frame.seq);
        if self.acked.contains(&key) || self.in_flight.contains(&key) {
            return Observed::Duplicate;
        }
        if self
            .pending
            .iter()
            .any(|p| p.session_id == frame.session_id && p.seq == frame.seq)
        {
            return Observed::Duplicate;
        }
        self.pending.push_back(TurnEnd {
            session_id: frame.session_id.clone(),
            seq: frame.seq,
        });
        Observed::Queued
    }

    /// Prend la prochaine notification à remettre ; elle passe en vol.
    pub fn take(&mut self) -> Option<TurnEnd> {
        let next = self.pending.pop_front()?;
        self.in_flight.insert((next.session_id.clone(), next.seq));
        Some(next)
    }

    /// Acquitte une notification remise. Idempotent : un second accusé ne change rien.
    /// Retourne `true` seulement si la notification était en vol.
    pub fn ack(&mut self, session: &str, seq: i64) -> bool {
        let key = (session.to_owned(), seq);
        if !self.in_flight.remove(&key) {
            return false;
        }
        self.acked.insert(key);
        self.recompute(session);
        true
    }

    /// Reconnexion : tout ce qui était en vol sans accusé est remis en tête de file.
    pub fn reconnect(&mut self) {
        let mut back: Vec<TurnEnd> = self
            .in_flight
            .iter()
            .map(|(s, q)| TurnEnd {
                session_id: s.clone(),
                seq: *q,
            })
            .collect();
        self.in_flight.clear();
        back.extend(self.pending.drain(..));
        self.pending = back.into();
    }

    /// Recalcule le curseur d'une session : la plus haute fin de tour acquittée,
    /// bornée sous la plus basse fin de tour encore non acquittée.
    fn recompute(&mut self, session: &str) {
        let max_acked = self
            .acked
            .range((session.to_owned(), i64::MIN)..=(session.to_owned(), i64::MAX))
            .next_back()
            .map(|(_, s)| *s);
        let Some(max_acked) = max_acked else { return };

        let min_unacked = self
            .pending
            .iter()
            .filter(|p| p.session_id == session)
            .map(|p| p.seq)
            .chain(
                self.in_flight
                    .range((session.to_owned(), i64::MIN)..=(session.to_owned(), i64::MAX))
                    .map(|(_, s)| *s),
            )
            .min();

        let candidate = match min_unacked {
            Some(m) => max_acked.min(m - 1),
            None => max_acked,
        }
        .max(0);

        let c = self.cursors.entry(session.to_owned()).or_insert(0);
        if candidate > *c {
            *c = candidate;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(session: &str, seq: i64, kind: &str) -> TurnFrame {
        TurnFrame {
            session_id: session.to_owned(),
            seq,
            kind: kind.to_owned(),
        }
    }

    fn cursor_with(scope: &[&str]) -> TurnCursor {
        let mut c = TurnCursor::new();
        c.set_scope(scope.iter().copied());
        c
    }

    #[test]
    fn une_fin_de_tour_n_est_remise_qu_une_fois() {
        let mut c = cursor_with(&["s1"]);
        assert_eq!(c.observe(&frame("s1", 1, "result")), Observed::Queued);
        assert_eq!(
            c.take(),
            Some(TurnEnd {
                session_id: "s1".into(),
                seq: 1
            })
        );
        assert!(c.ack("s1", 1));
        assert_eq!(c.observe(&frame("s1", 1, "result")), Observed::Duplicate);
        assert_eq!(c.take(), None);
    }

    #[test]
    fn un_doublon_en_attente_ou_en_vol_est_refuse() {
        let mut c = cursor_with(&["s1"]);
        assert_eq!(c.observe(&frame("s1", 2, "result")), Observed::Queued);
        assert_eq!(c.observe(&frame("s1", 2, "result")), Observed::Duplicate);
        c.take();
        assert_eq!(c.observe(&frame("s1", 2, "result")), Observed::Duplicate);
    }

    #[test]
    fn hors_perimetre_jamais_remis() {
        let mut c = cursor_with(&["s1"]);
        assert_eq!(c.observe(&frame("s9", 1, "result")), Observed::OutOfScope);
        assert_eq!(c.take(), None);
        assert_eq!(c.cursor("s9"), 0);
    }

    #[test]
    fn seul_le_type_result_est_retenu() {
        let mut c = cursor_with(&["s1"]);
        assert_eq!(c.observe(&frame("s1", 1, "tool_result")), Observed::Ignored);
        assert_eq!(c.observe(&frame("s1", 2, "delta")), Observed::Ignored);
        assert_eq!(c.take(), None);
    }

    #[test]
    fn desordre_le_curseur_reste_sous_la_fin_non_acquittee() {
        let mut c = cursor_with(&["s1"]);
        assert_eq!(c.observe(&frame("s1", 5, "result")), Observed::Queued);
        assert_eq!(c.observe(&frame("s1", 3, "result")), Observed::Queued);
        c.take(); // 5 en vol
        c.take(); // 3 en vol
        assert!(c.ack("s1", 5));
        // 3 n'est pas acquitté : le curseur ne doit pas dépasser 2.
        assert_eq!(c.cursor("s1"), 2);
        assert!(c.ack("s1", 3));
        assert_eq!(c.cursor("s1"), 5);
    }

    #[test]
    fn reconnexion_remet_ce_qui_etait_en_vol_sans_doublon() {
        let mut c = cursor_with(&["s1"]);
        c.observe(&frame("s1", 4, "result"));
        c.take(); // 4 en vol, pas acquitté : la connexion tombe
        c.reconnect();
        assert_eq!(
            c.take(),
            Some(TurnEnd {
                session_id: "s1".into(),
                seq: 4
            })
        );
        assert!(c.ack("s1", 4));
        // Le rejeu renvoie 4 à nouveau : ignoré.
        assert_eq!(c.observe(&frame("s1", 4, "result")), Observed::Duplicate);
        assert_eq!(c.take(), None);
    }

    #[test]
    fn rejeu_depuis_le_curseur_ne_rejoue_pas_l_acquitte() {
        let mut c = cursor_with(&["s1"]);
        c.observe(&frame("s1", 1, "result"));
        c.take();
        c.ack("s1", 1);
        assert_eq!(c.cursor("s1"), 1);
        // Rejeu complet depuis le début : 1 déjà acquitté, 2 nouveau.
        assert_eq!(c.observe(&frame("s1", 1, "result")), Observed::Duplicate);
        assert_eq!(c.observe(&frame("s1", 2, "result")), Observed::Queued);
    }

    #[test]
    fn acquittement_idempotent_et_curseur_monotone() {
        let mut c = cursor_with(&["s1"]);
        c.observe(&frame("s1", 5, "result"));
        c.take();
        assert!(c.ack("s1", 5));
        assert!(!c.ack("s1", 5));
        assert_eq!(c.cursor("s1"), 5);
        // Un accusé tardif et inférieur ne fait jamais reculer le curseur.
        assert!(!c.ack("s1", 3));
        assert_eq!(c.cursor("s1"), 5);
    }

    #[test]
    fn signal_seq0_ne_remet_rien_et_ne_bouge_pas_le_curseur() {
        let mut c = cursor_with(&["b59"]);
        assert_eq!(c.observe(&frame("b59", 0, "result")), Observed::Signal);
        assert_eq!(c.take(), None);
        assert_eq!(c.cursor("b59"), 0);
        // Hors périmètre et autres types : aucun signal.
        assert_eq!(
            c.observe(&frame("autre", 0, "result")),
            Observed::OutOfScope
        );
        assert_eq!(
            c.observe(&frame("b59", 0, "tool_result")),
            Observed::Ignored
        );
    }

    #[test]
    fn temoin_signal_relecture_durable_ack() {
        let mut c = cursor_with(&["b59"]);
        // 1. Signal live : déclenche une relecture MCP, ne remet rien.
        assert_eq!(c.observe(&frame("b59", 0, "result")), Observed::Signal);
        // 2. Relecture MCP : le seq durable 1475 est retenu, remis puis acquitté.
        assert_eq!(c.observe(&frame("b59", 1475, "result")), Observed::Queued);
        assert_eq!(
            c.take(),
            Some(TurnEnd {
                session_id: "b59".into(),
                seq: 1475
            })
        );
        assert!(c.ack("b59", 1475));
        assert_eq!(c.cursor("b59"), 1475);
        // 3. Un nouveau signal live ne redéclenche pas le durable déjà acquitté.
        assert_eq!(c.observe(&frame("b59", 0, "result")), Observed::Signal);
        assert_eq!(
            c.observe(&frame("b59", 1475, "result")),
            Observed::Duplicate
        );
        assert_eq!(c.take(), None);
    }

    #[test]
    fn les_sessions_sont_isolees() {
        let mut c = cursor_with(&["s1", "s2"]);
        c.observe(&frame("s1", 7, "result"));
        c.take();
        c.ack("s1", 7);
        assert_eq!(c.cursor("s1"), 7);
        assert_eq!(c.cursor("s2"), 0);
        assert_eq!(c.observe(&frame("s2", 7, "result")), Observed::Queued);
    }
}
