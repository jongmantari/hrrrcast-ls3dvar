#!/usr/bin/env bash
# Kept so that images and code overlays that start /opt/hrrrcast/docker/entrypoint.sh keep working.
# The runner is run/ls3dvar.sh (the same script runs in the container and in your own environment).
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/run/ls3dvar.sh" "$@"
