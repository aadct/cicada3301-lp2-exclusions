#!/usr/bin/env bash
set -euo pipefail

UPSTREAM_URL="https://github.com/Wulfic/Cicada3301-Liber_Primus.git"
UPSTREAM_COMMIT="521cb08a689d2159cf54e3c569fd59588601f875"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPSTREAM_DIR="${ROOT_DIR}/upstream"

if [[ -d "${UPSTREAM_DIR}/.git" ]]; then
  echo "upstream already exists at ${UPSTREAM_DIR}; checking pinned commit..."
  git -C "${UPSTREAM_DIR}" checkout "${UPSTREAM_COMMIT}"
else
  echo "Cloning ${UPSTREAM_URL} -> ${UPSTREAM_DIR}"
  git clone "${UPSTREAM_URL}" "${UPSTREAM_DIR}"
  git -C "${UPSTREAM_DIR}" checkout "${UPSTREAM_COMMIT}"
fi

echo
echo "Pinned upstream commit: $(git -C "${UPSTREAM_DIR}" rev-parse HEAD)"
echo "Note: Wulfic/Cicada3301-Liber_Primus has no LICENSE, so it is NOT redistributed in this repository."
echo
echo "Optional (required for OutGuess tests in stage_ao_ap / stage_be):"
echo "  Install 'outguess' and place or symlink it at: ${ROOT_DIR}/tools_bin/outguess"
echo
echo "Optional (required for Round 3 external pad tests in stage_cf):"
echo "  Download DATA/560.13 (118,818,811 B, sha256 db79072ce580efa54acf5f31f3ef0eb00aef867871a051d04e27ee5e7fbc112f)"
echo "  to: ${ROOT_DIR}/data_round3/560.13"
