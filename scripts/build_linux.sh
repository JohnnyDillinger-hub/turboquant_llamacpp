#!/usr/bin/env bash
set -euo pipefail

cmake --preset default-debug
cmake --build --preset build-default-debug
ctest --preset test-default-debug
