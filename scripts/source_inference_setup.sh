# HOLOHI modification notice: resolve the active environment's library path
# dynamically and avoid privileged firewall checks during activation.
# Detect script directory (works in both bash and zsh)
if [ -n "${BASH_SOURCE[0]}" ]; then
    SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
elif [ -n "${ZSH_VERSION}" ]; then
    SCRIPT_DIR=$( cd -- "$( dirname -- "${(%):-%x}" )" &> /dev/null && pwd )
fi
# Use CONDA_ENV_NAME if provided, otherwise default to "hsinference"
CONDA_ENV_NAME=${CONDA_ENV_NAME:-hsinference}
echo "conda environment name is set to: $CONDA_ENV_NAME"

source "${SCRIPT_DIR}/source_common.sh"
source "${CONDA_ROOT}/bin/activate" "$CONDA_ENV_NAME"

INFERENCE_SITE_PACKAGES="$(
    python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])'
)"
INFERENCE_LIBRARY_DIR="${INFERENCE_SITE_PACKAGES}/lib"

case ":${LD_LIBRARY_PATH:-}:" in
    *":${INFERENCE_LIBRARY_DIR}:"*)
        ;;
    *)
        export LD_LIBRARY_PATH="${INFERENCE_LIBRARY_DIR}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
        ;;
esac

unset INFERENCE_SITE_PACKAGES
unset INFERENCE_LIBRARY_DIR
