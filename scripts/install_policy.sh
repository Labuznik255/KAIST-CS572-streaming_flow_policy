#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 <lerobot_root>" >&2
  exit 1
fi

LEROBOT_ROOT="$1"
POLICIES_DIR="${LEROBOT_ROOT}/src/lerobot/policies"

if [[ ! -d "${LEROBOT_ROOT}" ]]; then
  echo "Error: LeRobot root does not exist: ${LEROBOT_ROOT}" >&2
  exit 1
fi

if [[ ! -d "${POLICIES_DIR}" ]]; then
  echo "Error: Expected LeRobot policies directory not found: ${POLICIES_DIR}" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
SRC_DIR="${REPO_ROOT}/policies/streaming_flow"
TARGET="${POLICIES_DIR}/streaming_flow"

if [[ ! -d "${SRC_DIR}" ]]; then
  echo "Error: Source policy directory missing: ${SRC_DIR}" >&2
  exit 1
fi

if [[ -L "${TARGET}" ]]; then
  EXISTING="$(readlink "${TARGET}")"
  if [[ "${EXISTING}" == "${SRC_DIR}" ]]; then
    echo "Symlink already up to date: ${TARGET} -> ${SRC_DIR}"
    exit 0
  fi
  rm "${TARGET}"
elif [[ -e "${TARGET}" ]]; then
  echo "Error: ${TARGET} already exists and is not a symlink. Remove or back it up first." >&2
  exit 1
fi

ln -s "${SRC_DIR}" "${TARGET}"
echo "Installed symlink: ${TARGET} -> ${SRC_DIR}"
