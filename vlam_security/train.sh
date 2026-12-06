#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec python -m vlam_security.cli run-pipeline --root "${VLAM_ROOT:-/tmp/vlam}"
