#!/usr/bin/env bash
# Builds the release archives into dist/: bash scripts/release.sh v0.3.0
#
# -trimpath keeps the paths of the build machine out of the binaries. The version
# comes from the tag and must match main.go, so that `go install` reports the same.
set -euo pipefail

tag="${1:?usage: scripts/release.sh vX.Y.Z}"
version="${tag#v}"
cd "$(dirname "$0")/.."
if [[ ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]]; then
  echo "not a version tag: $tag" >&2
  exit 1
fi
if [[ "$version" != *-ci ]] && ! grep -q "^var version = \"$version\"$" main.go; then
  echo "main.go has another version than $version; update var version first" >&2
  exit 1
fi

rm -rf dist
mkdir -p dist
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

for target in linux/amd64 linux/arm64 darwin/amd64 darwin/arm64 windows/amd64 windows/arm64; do
  os="${target%/*}"
  arch="${target#*/}"
  name="ai-inf-scan_${version}_${os}_${arch}"
  exe="ai-inf-scan"
  [ "$os" = windows ] && exe="ai-inf-scan.exe"
  mkdir "$work/$name"
  CGO_ENABLED=0 GOOS="$os" GOARCH="$arch" go build -trimpath \
    -ldflags "-s -w -X main.version=$version" -o "$work/$name/$exe" .
  cp LICENSE README.md "$work/$name/"
  if [ "$os" = windows ]; then
    (cd "$work" && zip -qr - "$name") > "dist/$name.zip"
  else
    tar -czf "dist/$name.tar.gz" -C "$work" "$name"
  fi
done

(cd dist && sha256sum -- * > checksums.txt)
ls -l dist
