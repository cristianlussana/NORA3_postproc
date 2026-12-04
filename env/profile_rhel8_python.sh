#!/bin/bash
# profile_rhel8_python.sh  -- Python environment on PPI (RHEL8).
# Copy of the profile the job script expects at ~/etc/profile_rhel8_python.sh.
# Usage:  source ~/etc/profile_rhel8_python.sh [venv-name]

# --- make the 'module' command available (batch jobs may not have it) -------
if ! type module >/dev/null 2>&1; then
    for f in /etc/profile.d/modules.sh /etc/profile.d/lmod.sh /usr/share/Modules/init/bash; do
        [ -f "$f" ] && . "$f" && break
    done
fi

# --- Python module -----------------------------------------------------------
PY_MODULE=fou-modules/python/3.10.3
module use /modules/MET/rhel8/user-modules/
if ! module is-loaded "$PY_MODULE" 2>/dev/null; then
    module load "$PY_MODULE" || { echo "ERROR: could not load $PY_MODULE" >&2; return 1 2>/dev/null || exit 1; }
fi

# --- optional virtual environment: source profile_rhel8_python.sh <name> ----
if [ -n "$1" ]; then
    VENV=$HOME/venvs/$1
    if [ -f "$VENV/bin/activate" ]; then
        . "$VENV/bin/activate"
    else
        echo "WARNING: venv $VENV not found, using module Python" >&2
    fi
fi

case ":$PATH:" in
    *":$HOME/.local/bin:"*) ;;
    *) export PATH="$PATH:$HOME/.local/bin" ;;
esac

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
umask 002

if [[ $- == *i* ]]; then
    echo "python: $(command -v python3) ($(python3 -V 2>&1))${VIRTUAL_ENV:+  venv: $VIRTUAL_ENV}"
fi
