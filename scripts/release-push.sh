#!/bin/bash
# Put a release from GitHub into the swarm: the nodes then install it by themselves (README, "Updates"; docs/DESIGN.md, "Updates").
#     scripts/release-push.sh v0.1.1 [linux-x86_64|windows-x86_64] [--master HOST:PORT]     (one call per platform: the Windows package is a .zip)
# Downloads synczero-VERSION-PLATFORM.tar.gz and its .sha256 from the repository's Releases page, checks the hash, and runs `synczero release push` with YOUR owner key
# ($SYNCZERO_OWNER_KEY, ~/.synczero/owner.key, or --owner-key FILE): the nodes trust the key's signature, not GitHub.
set -e
V=${1:?usage: scripts/release-push.sh VERSION [PLATFORM] [--master HOST:PORT]}; shift
P=linux-x86_64; case "${1:-}" in ""|--*) ;; *) P=$1; shift;; esac
HERE=$(cd "$(dirname "$0")/.." && pwd); T=${T:-$HERE/build/synczero}; [ -x "$T" ] || T=$(command -v synczero) || { echo "no synczero program found (set T=...)"; exit 1; }
REPO=${SYNCZERO_REPO:-bjoelkrug78/synczero}; EXT=tar.gz; case "$P" in windows-*) EXT=zip;; esac; N=synczero-$V-$P.$EXT; D=$(mktemp -d); trap 'rm -rf "$D"' EXIT
curl -fsSL -o "$D/$N" "https://github.com/$REPO/releases/download/$V/$N" || { echo "cannot download $N from the Releases page of $REPO (is the release published, not a draft?)"; exit 1; }
if curl -fsSL -o "$D/$N.sha256" "https://github.com/$REPO/releases/download/$V/$N.sha256"; then (cd "$D" && sha256sum -c "$N.sha256") || { echo "the hash does not match"; exit 1; }; else echo "(no .sha256 file with the release: not checked)"; fi
"$T" release push "$D/$N" "$@"
