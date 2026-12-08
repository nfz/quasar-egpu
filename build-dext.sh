#!/bin/sh
# Compile only. Outputs and intermediate products remain under this workspace.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if ! xcrun --sdk driverkit --show-sdk-path >/dev/null 2>&1 || ! xcrun --find iig >/dev/null 2>&1; then
  echo "DriverKit SDK and iig are required. Set DEVELOPER_DIR to the full Xcode Developer directory." >&2
  exit 69
fi
project="$root/src/extra/usbgpu/tbgpu/installer/TinyGPUDriverExtension.xcodeproj"
exec xcodebuild -project "$project" -target TinyGPUDriver -configuration Release -sdk driverkit \
  ARCHS=arm64 CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO \
  OBJROOT="$root/build/dext/obj" SYMROOT="$root/build/dext/products" \
  DSTROOT="$root/build/dext/dst" SHARED_PRECOMPS_DIR="$root/build/dext/precomp" \
  CLANG_MODULE_CACHE_PATH="$root/build/dext/modules" build
