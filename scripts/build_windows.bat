@echo off
setlocal

cmake --preset default-debug || exit /b 1
cmake --build --preset build-default-debug || exit /b 1
ctest --preset test-default-debug || exit /b 1
