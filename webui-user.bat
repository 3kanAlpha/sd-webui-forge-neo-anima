@echo off

:: set PYTHON=
:: set GIT=
:: set VENV_DIR=

set "TRITON_CACHE_DIR=%~dp0cache\triton"
set "TORCHINDUCTOR_CACHE_DIR=%~dp0cache\inductor"

set COMMANDLINE_ARGS=--uv-local-cache --cuda-stream --cuda-malloc --use-ck-attention --pin-shared-memory

:: --xformers --sage --uv
:: --pin-shared-memory --cuda-malloc --cuda-stream
:: --skip-python-version-check --skip-torch-cuda-test --skip-version-check --skip-prepare-environment --skip-install

call webui.bat
