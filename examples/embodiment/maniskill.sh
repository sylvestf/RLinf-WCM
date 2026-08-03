#! /bin/bash

export PYTHONWARNINGS="ignore::FutureWarning"

export NVIDIA_DRIVER_CAPABILITIES=all
export VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json

export EMBODIED_PATH="$( cd "$(dirname "${BASH_SOURCE[0]}" )" && pwd )"
export REPO_PATH=$(dirname $(dirname "$EMBODIED_PATH"))
export SRC_FILE="${EMBODIED_PATH}/train_embodied_agent.py"

export MUJOCO_GL="egl"
export PYOPENGL_PLATFORM="egl"
export WCM_PATH="${WCM_PATH:-/inspire/hdd/global_user/feisenyu-253108140203/WCM/WCM}"
# Optional WCM checkpoint file or output directory (deploy.pt or checkpoints/).
export WCM_CHECKPOINT_PATH="${WCM_CHECKPOINT_PATH:-}"
# Number of VLM latent observations retained by the encoder-free WCM head.
# Override per run, e.g. ``WCM_MAX_HISTORY=5 bash maniskill.sh``.
export WCM_MAX_HISTORY="${WCM_MAX_HISTORY:-3}"
# WCM transformer/dynamics learning rate. Override per run when needed.
export WCM_VALUE_LR="${WCM_VALUE_LR:-5.0e-5}"
if [[ ! -f "${WCM_PATH}/world_critic/model.py" ]]; then
    echo "Warning: WCM source was not found at ${WCM_PATH}. Runs with add_value_head=true will fail until WCM_PATH is set; value-head-disabled runs can continue." >&2
fi
export PYTHONPATH="${WCM_PATH}:${REPO_PATH}:${ROBOTWIN_PATH}:${PYTHONPATH:-}"
echo "Using WCM_PATH=${WCM_PATH}"
echo "Using WCM_CHECKPOINT_PATH=${WCM_CHECKPOINT_PATH:-<none>}"
echo "Using WCM_MAX_HISTORY=${WCM_MAX_HISTORY}"
echo "Using WCM_VALUE_LR=${WCM_VALUE_LR}"

if [ -z "$1" ]; then
    CONFIG_NAME="maniskill_ppo_openvlaoft_wcm"
else
    CONFIG_NAME=$1
fi

# NOTE: Set the active robot platform (required for correct action dimension and normalization), supported platforms are LIBERO, ALOHA, BRIDGE, default is LIBERO
ROBOT_PLATFORM=${2:-${ROBOT_PLATFORM:-"LIBERO"}}

export ROBOT_PLATFORM

# Libero variant: standard, pro, plus
export LIBERO_TYPE=${LIBERO_TYPE:-"standard"}
if [ "$LIBERO_TYPE" == "pro" ]; then
    export LIBERO_PERTURBATION="all"  # all,swap,object,lan
    echo "Evaluation Mode: LIBERO-PRO | Perturbation: $LIBERO_PERTURBATION"
elif [ "$LIBERO_TYPE" == "plus" ]; then
    export LIBERO_SUFFIX="all"
    echo "Evaluation Mode: LIBERO-PLUS | Suffix: $LIBERO_SUFFIX"
else
    echo "Evaluation Mode: Standard LIBERO"
fi

echo "Using ROBOT_PLATFORM=$ROBOT_PLATFORM"

echo "Using Python at $(which python)"
LOG_DIR="${REPO_PATH}/logs/$(date +'%Y%m%d-%H:%M:%S')-${CONFIG_NAME}" #/$(date +'%Y%m%d-%H:%M:%S')"
MEGA_LOG_FILE="${LOG_DIR}/run_embodiment.log"
mkdir -p "${LOG_DIR}"
CMD="python ${SRC_FILE} --config-path ${EMBODIED_PATH}/config/ --config-name ${CONFIG_NAME} runner.logger.log_path=${LOG_DIR}"
if [[ "${CONFIG_NAME}" == *"openvlaoft"* ]]; then
    CMD="${CMD} actor.optim.value_lr=${WCM_VALUE_LR}"
fi
echo ${CMD} > ${MEGA_LOG_FILE}
${CMD} 2>&1 | tee -a ${MEGA_LOG_FILE}
