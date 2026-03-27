$ErrorActionPreference = "Stop"

cmake --preset default-debug
cmake --build --preset build-default-debug
ctest --preset test-default-debug
