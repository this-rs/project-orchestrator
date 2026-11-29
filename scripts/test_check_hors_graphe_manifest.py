"""Regressions du verificateur D05 sur de petits fichiers fictifs."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import check_hors_graphe_manifest as verifier


class VerificationHorsGraphe(unittest.TestCase):
    @staticmethod
    def artefact(classe, chemin, taille):
        return {
            "classe": classe,
            "id": "fixture",
            "source": "synthetique",
            "portee": {"type": "session", "id": "fixture"},
            "chemin": chemin,
            "hash": {"valeur": "empreinte-fixture"},
            "taille": taille,
            "instance": "historique",
            "attendu": None,
        }

    @staticmethod
    def manifeste(artefacts, disposition):
        return {
            "catalogue": {
                artefact["classe"]: {
                    "disposition_nominale": disposition,
                    "exigence": "requise",
                    "derivable": False,
                }
                for artefact in artefacts
            },
            "artefacts": artefacts,
        }

    def test_refus_avant_toute_resolution_ou_empreinte(self):
        artefacts = [
            self.artefact("cle-identite", "identity.key", 7),
            self.artefact("journal-obrain-wal", "archive.wal", 7),
        ]
        manifeste = self.manifeste(artefacts, "incompatible")
        with tempfile.TemporaryDirectory() as dossier:
            racine = Path(dossier).resolve()
            for artefact in artefacts:
                (racine / artefact["chemin"]).write_bytes(b"fixture")

            with (
                patch.object(verifier, "resoudre", wraps=verifier.resoudre) as resoudre,
                patch.object(verifier, "empreinte", wraps=verifier.empreinte) as empreinte,
            ):
                verdicts = verifier.verifier(manifeste, racine)
                orphelins = verifier.orphelins(manifeste, racine)

            self.assertEqual(
                [(v["disposition"], v["raison"], v["present"]) for v in verdicts],
                [
                    ("incompatible", "secret-hors-manifeste", None),
                    ("incompatible", "hors-procedure", None),
                ],
            )
            self.assertEqual(orphelins, [])
            resoudre.assert_not_called()
            empreinte.assert_not_called()

    def test_taille_divergente_avant_instance_absente(self):
        artefact = self.artefact("transcription-native", "transcription.json", 8)
        manifeste = self.manifeste([artefact], "reprise")
        with tempfile.TemporaryDirectory() as dossier:
            racine = Path(dossier).resolve()
            chemin = racine / artefact["chemin"]
            chemin.write_bytes(b"fixture")
            artefact["hash"]["valeur"] = verifier.empreinte(chemin)
            [verdict] = verifier.verifier(manifeste, racine)

        self.assertEqual(
            (verdict["disposition"], verdict["raison"]),
            ("incompatible", "hash-divergent"),
        )


if __name__ == "__main__":
    unittest.main()
