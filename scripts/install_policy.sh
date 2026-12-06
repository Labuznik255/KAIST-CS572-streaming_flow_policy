#!/usr/bin/env bash
set -euo pipefail

MODE="auto"
if [[ "${1:-}" == "--files" ]]; then
  MODE="files"
  shift
fi

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 [--files] <lerobot_root>" >&2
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

link_file() {
  local name="$1"
  local src="${SRC_DIR}/${name}"
  local dst="${TARGET}/${name}"
  if [[ -L "${dst}" ]] && [[ "$(readlink "${dst}")" == "${src}" ]]; then
    return 0
  fi
  ln -sf "${src}" "${dst}"
  echo "Linked ${dst} -> ${src}"
}

if [[ "${MODE}" == "auto" ]]; then
  if [[ -L "${TARGET}" ]]; then
    EXISTING="$(readlink "${TARGET}")"
    if [[ "${EXISTING}" == "${SRC_DIR}" ]]; then
      echo "Symlink already up to date: ${TARGET} -> ${SRC_DIR}"
      exit 0
    fi
    rm "${TARGET}"
    ln -s "${SRC_DIR}" "${TARGET}"
    echo "Installed symlink: ${TARGET} -> ${SRC_DIR}"
    exit 0
  elif [[ ! -e "${TARGET}" ]]; then
    ln -s "${SRC_DIR}" "${TARGET}"
    echo "Installed symlink: ${TARGET} -> ${SRC_DIR}"
    exit 0
  else
    # Pre-existing real directory in LeRobot checkout: link individual modules without clobbering extra files.
    MODE="files"
  fi
fi

mkdir -p "${TARGET}"
for mod in \
  interpolation.py \
  flow_utils.py \
  modeling_streaming_flow.py \
  modeling_streaming_flow_v2.py \
  processor_streaming_flow.py
do
  link_file "${mod}"
done

echo "Per-file install complete into ${TARGET}."
echo "Note: if ${TARGET}/configuration_streaming_flow.py defines additional subclasses needed by factory.py,"
echo "verify or merge the sfp_integrator / sfp_method / sfp_history_* fields from ${SRC_DIR}/configuration_streaming_flow.py."
