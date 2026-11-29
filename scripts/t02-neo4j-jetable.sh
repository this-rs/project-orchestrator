#!/usr/bin/env bash
# Pipeline T02 — Neo4j JETABLE et DÉDIÉ, démarré PAR le témoin.
#
# Le conteneur n'est plus piloté ici : `tests/t02_neo4j_typed_sort.rs` passe par
# `tests/common/throwaway.rs::Throwaway`, qui
#   * démarre sa propre instance sur un port DYNAMIQUE choisi par Docker
#     (`-p 127.0.0.1::7687`), donc sans course entre « choisir » et « publier » ;
#   * la marque d'un label aléatoire relu par `docker inspect` (attestation) ;
#   * prouve la vacuité (aucun nœud, aucune relation, aucune contrainte) AVANT la
#     moindre écriture, `Neo4jClient::new` compris ;
#   * la supprime au drop, par son identifiant — rien d'autre n'est nommé, aucune
#     base existante (7687, 17687, 27687-27689 sont refusés par le garde de port).
#
# Ce script ne garde donc que l'enveloppe : docker présent, drapeau de montage
# absent, features et drapeaux cargo. Il reste ce que le sélecteur appelle.
#
# Usage (depuis la racine du dépôt), de préférence par le sélecteur :
#   scripts/t02-selecteur.sh neo4j        # équivaut à : scripts/t02-neo4j-jetable.sh
# T02_OFFLINE=1 ajoute --offline (cache isolé local).
# T02_NEO4J_IMAGE / PO_THROWAWAY_NEO4J_IMAGE choisissent l'image (défaut : neo4j:5.26.20-community).
set -euo pipefail

command -v docker >/dev/null 2>&1 || { echo "docker requis" >&2; exit 2; }

if [ -n "${PO_THIS_MOUNT:-}" ]; then
  echo "refus : PO_THIS_MOUNT est posé ; aucun témoin T02 n'active de route" >&2
  exit 2
fi

CARGO_FLAGS=(--locked --jobs 1)
if [ "${T02_OFFLINE:-0}" = 1 ]; then CARGO_FLAGS+=(--offline); fi

# L'image de CI se choisit sans changer le test : une variable vide retombe sur
# l'image locale (voir `neo4j_image()`).
if [ -n "${T02_NEO4J_IMAGE:-}" ]; then
  export PO_THROWAWAY_NEO4J_IMAGE="$T02_NEO4J_IMAGE"
fi

cargo test "${CARGO_FLAGS[@]}" \
  --features obrain-backend,mock-store,this-mount \
  --test t02_neo4j_typed_sort -- --ignored --nocapture --test-threads=1
