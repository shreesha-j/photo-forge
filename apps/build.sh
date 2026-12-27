#!/usr/bin/env bash
# Makes "Photo Looks.app" in the photo-forge folder from apps/photo-looks.applescript.
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -e "Photo Looks.app" ] && mkdir -p _old && mv "Photo Looks.app" "_old/Photo Looks-$(date +%Y%m%d-%H%M%S).app"
osacompile -o "Photo Looks.app" apps/photo-looks.applescript
echo "made $PWD/Photo Looks.app"
