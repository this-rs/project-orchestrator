#!/bin/bash
# L'archive du prochain PO, faite sur le Mac où l'on est : le serveur, les outils des sessions natives, les écrans.
# La CI fait la même (.github/workflows/po-next-mac.yml), et l'essaie. Ceci est pour qui ne veut pas l'attendre.
#
#   scripts/launchd/fabriquer-po-next.sh [les options de `installer`]     fabrique, puis pose
#   scripts/launchd/fabriquer-po-next.sh --assembler <pièces> <dossier>   réunit seulement ce qui est déjà compilé
#
# Il compile dans son propre dossier (target/po-next de ce dépôt), à basse priorité. Il lui faut rustup et les outils de
# ligne de commande de Xcode ; il prend lui-même les versions de Rust que ce dépôt demande, et Trunk s'il n'y est pas.
set -euo pipefail
RACINE="$(cd "$(dirname "$0")/../.." && pwd)"
TRUNK=0.21.14

dire() { printf '\n== %s\n' "$*"; }
refuser() { echo "refusé : $*" >&2; exit 1; }

# assembler <pièces : bin/ et ecrans/> <dossier>
assembler() {
  local pieces="$1" dossier="$2"
  rm -rf "${dossier:?}/po-next"
  mkdir -p "$dossier/po-next"
  cp -R "$pieces/bin" "$pieces/ecrans" "$dossier/po-next/"
  cp "$RACINE/scripts/launchd/po-next.sh" "$dossier/po-next/installer"
  cp "$RACINE"/LICENSE* "$dossier/po-next/"
  echo "$(printf '%.9s' "${VERSION:-$(git -C "$RACINE" rev-parse HEAD)}") ($(date +%Y-%m-%d))" > "$dossier/po-next/version"
  chmod 755 "$dossier/po-next/installer" "$dossier"/po-next/bin/*
}

if [ "${1:-}" = --assembler ]; then
  assembler "${2:?les pièces}" "${3:?un dossier}"
  exit
fi

[ "$(uname -s) $(uname -m)" = "Darwin arm64" ] || refuser "ceci fabrique pour un Mac Apple Silicon, sur ce Mac"
# Le cargo de Homebrew ignore les versions que le dépôt demande.
export PATH="$HOME/.cargo/bin:$PATH"
command -v rustup > /dev/null || refuser "rustup n'est pas là : https://rustup.rs"
cd "$RACINE"
# Ce que `installer` demanderait à la fin, avant de compiler.
case " $* " in
  *" --base "*) ;;
  *)
    if [ ! -f "$HOME/.po-next/config.yaml" ]; then
      printf "Ce PO sert à essayer Obrain, à côté de l'autre. Lui faire une base Obrain à lui ? [O/n] "
      read -r reponse
      case "$reponse" in '' | o | O | oui) set -- --base obrain "$@" ;; *) refuser "rien n'est fait" ;; esac
    fi
    ;;
esac
ICI="$RACINE/target/po-next" PIECES="$RACINE/target/po-next/pieces"
export CARGO_TARGET_DIR="$ICI/compile"
mkdir -p "$PIECES/bin"
renice -n 10 $$ > /dev/null 2>&1 || true
# Un Mac laissé seul s'endort.
caffeinate -i -w $$ &

dire "1/3  Les écrans"
if ! command -v trunk > /dev/null; then
  export PATH="$ICI/trunk/bin:$PATH"
  # `front/` demande une autre version de Rust que le serveur.
  command -v trunk > /dev/null || (cd front && cargo install trunk --locked --version "$TRUNK" --root "$ICI/trunk")
fi
(cd front && trunk build --release --locked --dist "$PIECES/ecrans/next")

dire "2/3  Les outils des sessions natives"
scripts/build-nexus-tools.sh "$ICI/outils" --target aarch64-apple-darwin
cp "$ICI/outils/bin/nexus-tools" "$PIECES/bin/"

dire "3/3  Le serveur (le plus long)"
cargo build --release --locked --features obrain-backend --bin orchestrator --bin mcp_server
cp "$CARGO_TARGET_DIR/release/orchestrator" "$CARGO_TARGET_DIR/release/mcp_server" "$PIECES/bin/"

assembler "$PIECES" "$ICI"
dire "Fait en $((SECONDS / 60)) min : $ICI/po-next"
exec "$ICI/po-next/installer" "$@"
