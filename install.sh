#!/bin/bash
#
#  PEAG — Private Enterprise AI Gateway
#  Installer v0.2.0
#
#  Usage:
#    curl -fsSL https://raw.githubusercontent.com/ade-daemon/peag/main/install.sh | sudo bash
#
#  Or from a checkout (uses the local manifests):
#    sudo ./install.sh
#
#  Options (environment variables):
#    PEAG_FAST_MODEL=qwen2.5:1.5b      model for the "fast" tier (skips the question)
#    PEAG_SMART_MODEL=llama3.1:8b      model for the "smart" tier (skips the question)
#    PEAG_YES=1                        don't ask anything; use defaults for unanswered questions
#    PEAG_REF=main                     git branch or tag to install manifests from
#    PEAG_GATEWAY_IMAGE=...            gateway image to run instead of ghcr.io/ade-daemon/peag-gateway:latest
#    PEAG_K3S_DATA_DIR=/mnt/data/k3s   where k3s keeps images and volumes (default /var/lib/rancher/k3s)
#    PEAG_USE_EXISTING_CLUSTER=1       skip k3s and install into the current kubectl context
#
set -eo pipefail

VERSION="0.2.0"
PEAG_REF="${PEAG_REF:-main}"
PEAG_RAW="https://raw.githubusercontent.com/ade-daemon/peag/${PEAG_REF}"
NS="ai"

RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

info()  { echo -e "${BLUE}$*${NC}"; }
ok()    { echo -e "${GREEN}$*${NC}"; }
warn()  { echo -e "${YELLOW}Warning: $*${NC}"; }
die()   { echo -e "${RED}Error: $*${NC}" >&2; exit 1; }

# Use the manifests next to this script when run from a checkout,
# otherwise fetch them from GitHub. (Under `curl | bash` there is no script file.)
SCRIPT_DIR=""
if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "${BASH_SOURCE[0]}" ]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
if [ -n "$SCRIPT_DIR" ] && [ -d "$SCRIPT_DIR/k8s/crds" ]; then
  SOURCE="$SCRIPT_DIR"
else
  SOURCE="$PEAG_RAW"
fi

# Path or URL of a file in the repo
src() { echo "$SOURCE/$1"; }

apply() { kubectl apply -f "$(src "$1")"; }

# Print a manifest or page from the checkout or GitHub
fetch() {
  if [ -d "$SOURCE" ]; then cat "$(src "$1")"; else curl -fsSL --retry 3 "$(src "$1")"; fi
}

# Prompt on the terminal, even when the script itself arrives on stdin (curl | bash).
# ask VAR "question"  → VAR is left empty when there is no terminal or PEAG_YES=1.
ask() {
  local __var="$1" __reply=""
  printf -v "$__var" '%s' ""
  [ "${PEAG_YES:-}" = "1" ] && return 0
  echo -e "$2"
  if read -r __reply < /dev/tty 2>/dev/null; then
    printf -v "$__var" '%s' "$__reply"
  fi
}

# ── Model catalogue ──────────────────────────────────────────────────────────
# Fields: ollama name | label | download size in GB | level | description
# The level is the model's place on the ladder of tiers, 1 (about 0.5B parameters) to 7
# (about 70B): peag-auto sends a prompt to the lowest tier at the level it needs or above.
FAST_OPTIONS=(
  "qwen2.5:1.5b|Qwen2.5 1.5B|1.0|2|Quick and multilingual"
  "gemma2:2b|Gemma2 2B|1.6|2|Google's compact model"
  "llama3.2:3b|Llama 3.2 3B|2.0|4|Better answers, a little slower"
  "phi3:mini|Phi-3 Mini 3.8B|2.2|3|Strong reasoning for its size"
  "smollm2:1.7b|SmolLM2 1.7B|1.8|2|Tiny but capable"
  "tinyllama|TinyLlama 1.1B|0.6|1|Fastest, basic Q&A only"
)
SMART_OPTIONS=(
  "llama3.1:8b|Llama 3.1 8B|4.9|4|Best all-rounder"
  "qwen2.5:7b|Qwen2.5 7B|4.7|4|Multilingual and code"
  "mistral:7b|Mistral 7B|4.1|4|Reasoning and code"
  "deepseek-r1:7b|DeepSeek-R1 7B|4.7|4|Step-by-step reasoning"
  "qwen2.5-coder:7b|Qwen2.5-Coder 7B|4.7|4|Code specialist"
  "gemma2:9b|Gemma2 9B|5.4|4|Google's larger model"
  "llama3.2:3b|Llama 3.2 3B|2.0|4|Light: for CPU-only or 8GB machines"
  "llama3.1:70b|Llama 3.1 70B|43|7|Near-frontier quality (48GB+ GPU)"
)
# The level of a model that isn't in the catalogue, by tier
DEFAULT_LEVEL_fast=2
DEFAULT_LEVEL_smart=4
FAST_DEFAULT=1                    # qwen2.5:1.5b
SMART_DEFAULT=1                   # llama3.1:8b; check_requirements may lower it to 7

print_banner() {
  echo -e "${BLUE}"
  echo "  ██████╗ ███████╗ █████╗  ██████╗ "
  echo "  ██╔══██╗██╔════╝██╔══██╗██╔════╝ "
  echo "  ██████╔╝█████╗  ███████║██║  ███╗"
  echo "  ██╔═══╝ ██╔══╝  ██╔══██║██║   ██║"
  echo "  ██║     ███████╗██║  ██║╚██████╔╝"
  echo "  ╚═╝     ╚══════╝╚═╝  ╚═╝ ╚═════╝ "
  echo -e "${NC}"
  echo "  Private Enterprise AI Gateway — installer v$VERSION"
  echo ""
  echo "  Your private AI — no cloud, no subscriptions, no data leaving your building."
  echo ""
}

check_requirements() {
  info "Checking system requirements..."

  if [ "${PEAG_USE_EXISTING_CLUSTER:-}" = "1" ]; then
    command -v kubectl >/dev/null || die "PEAG_USE_EXISTING_CLUSTER=1 needs kubectl on the PATH."
    kubectl cluster-info >/dev/null 2>&1 || die "kubectl cannot reach a cluster (context: $(kubectl config current-context 2>/dev/null || echo none))."
    ok "Using existing cluster: $(kubectl config current-context)"
  else
    [ "$(id -u)" -eq 0 ] || die "Run the installer as root, e.g.: curl -fsSL $PEAG_RAW/install.sh | sudo bash"
    command -v apt-get >/dev/null || die "Unsupported OS. PEAG requires Ubuntu or Debian."
  fi

  TOTAL_RAM=$(free -g | awk '/^Mem:/{print $2}')
  if [ "$TOTAL_RAM" -lt 8 ]; then
    warn "Less than 8GB RAM. Only small models will run reliably."
  else
    ok "RAM: ${TOTAL_RAM}GB"
  fi

  local data_dir="${PEAG_K3S_DATA_DIR:-/var/lib}"
  mkdir -p "$data_dir" 2>/dev/null || true
  FREE_DISK=$(df -BG "$data_dir" | awk 'NR==2{print $4}' | tr -d 'G')
  if compgen -G "${PEAG_K3S_DATA_DIR:-/var/lib/rancher/k3s}/storage/pvc-*_${NS}_*" >/dev/null; then
    # PEAG is already installed, so most of that space is in use by PEAG itself
    [ "$FREE_DISK" -ge 5 ] || warn "Less than 5GB free on $data_dir. There may be no room for updates or new models."
  elif [ "$FREE_DISK" -lt 20 ]; then
    die "Less than 20GB free on $data_dir. PEAG needs at least 20GB for images and models."
  fi
  ok "Disk: ${FREE_DISK}GB free on $data_dir"

  HAS_GPU=false
  if command -v nvidia-smi &> /dev/null && nvidia-smi >/dev/null 2>&1; then
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
    GPU_VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader 2>/dev/null | head -1)
    ok "GPU: $GPU_NAME ($GPU_VRAM)"
    HAS_GPU=true
  elif nvidia_card_present; then
    warn "This machine has an NVIDIA GPU, but its driver isn't working (nvidia-smi fails)."
    warn "Models will run on the CPU. To use the GPU, install the driver (sudo ubuntu-drivers install),"
    warn "restart the machine, and run this installer again."
  else
    warn "No NVIDIA GPU detected. Models will run on the CPU (slower)."
  fi

  # Without a GPU, an 8B model on a small machine is too slow or won't fit
  if [ "$HAS_GPU" = false ] && [ "$TOTAL_RAM" -lt 16 ]; then
    SMART_DEFAULT=7               # llama3.2:3b
  fi

  echo ""
}

# Find the models an existing install uses → sets CURRENT_FAST and CURRENT_SMART
find_current_models() {
  CURRENT_FAST=""; CURRENT_SMART=""
  if [ "${PEAG_USE_EXISTING_CLUSTER:-}" != "1" ]; then
    [ -f /etc/rancher/k3s/k3s.yaml ] || return 0     # nothing installed yet
    local -x KUBECONFIG=/etc/rancher/k3s/k3s.yaml
  fi

  local models
  if ! models=$(kubectl get modelconfigs -n $NS --request-timeout=20s --ignore-not-found \
                  -o jsonpath='{range .items[*]}{.metadata.name}={.spec.modelName}{"\n"}{end}' 2>&1); then
    # Without the ModelConfig type, PEAG isn't installed in this cluster
    [[ "$models" != *"doesn't have a resource type"* ]] || return 0
    [ "${PEAG_YES:-}" != "1" ] || [ -n "${PEAG_FAST_MODEL:-}" -a -n "${PEAG_SMART_MODEL:-}" ] \
      || die "Kubernetes isn't answering, so the models in use are unknown. Start it (systemctl start k3s), or set PEAG_FAST_MODEL and PEAG_SMART_MODEL."
    warn "Kubernetes isn't answering, so the models in use are unknown. Enter picks the defaults, which may replace yours."
    return 0
  fi
  CURRENT_FAST=$(sed -n 's/^fast=//p' <<< "$models")
  CURRENT_SMART=$(sed -n 's/^smart=//p' <<< "$models")
}

# choose_model TIER DEFAULT_INDEX OPTIONS_ARRAY_NAME CURRENT_MODEL → sets CHOSEN_MODEL and CHOSEN_SIZE
choose_model() {
  local tier="$1" default="$2" current="$4"
  local -n options="$3"
  local i=1 entry name label size level desc reply enter="for the default"

  for entry in "${options[@]}"; do
    IFS='|' read -r name label size level desc <<< "$entry"
    local star=""
    if [ -n "$current" ]; then
      [ "$name" = "$current" ] && star="  ★ in use"
    elif [ "$i" -eq "$default" ]; then
      star="  ★ default"
    fi
    printf "  [%d] %-18s %6sGB   %s%s\n" "$i" "$label" "$size" "$desc" "$star"
    i=$((i + 1))
  done
  echo ""
  [ -z "$current" ] || enter="to keep $current"
  ask reply "  Pick a number, type any Ollama model name, or press Enter $enter:"

  if [ -z "$reply" ]; then
    reply="${current:-$default}"
  fi
  if [[ "$reply" =~ ^[0-9]+$ ]]; then
    if [ "$reply" -lt 1 ] || [ "$reply" -gt "${#options[@]}" ]; then
      warn "No option $reply, using ${current:-the default}."
      reply="${current:-$default}"
    fi
  fi
  if [[ "$reply" =~ ^[0-9]+$ ]]; then
    IFS='|' read -r CHOSEN_MODEL label CHOSEN_SIZE level desc <<< "${options[$((reply - 1))]}"
  else
    CHOSEN_MODEL="$reply"
    CHOSEN_SIZE="$(catalogue_size "$reply")"   # if unknown, resources fall back to the tier's defaults
  fi
  echo -e "  ${GREEN}✓${NC} $tier: $CHOSEN_MODEL"
  echo ""
}

# Memory for a model pod: download size + 1GB to load it, doubled for the limit
model_resources() {
  local size="$1" fallback_req="$2"
  if [ -z "$size" ]; then
    MEM_REQ="$fallback_req"
  else
    MEM_REQ=$(awk -v s="$size" 'BEGIN{r=int(s+1.999); print (r<2?2:r)}')
  fi
  MEM_LIM=$((MEM_REQ * 2))
}

# Warn if Kubernetes won't have the memory to start the chosen models
check_model_memory() {
  local total_mb nodes=1 free_mb fast_gb smart_gb
  # Memory requests of PEAG's own services plus the k3s system pods
  local services_mb=2100

  if [ "${PEAG_USE_EXISTING_CLUSTER:-}" = "1" ]; then
    # A model has to fit on one node, so look at the largest
    read -r total_mb nodes < <(
      kubectl get nodes -o jsonpath='{range .items[*]}{.status.allocatable.memory}{"\n"}{end}' | awk '
        { mb = $1 / 1048576 }
        /Ki$/ { mb = $1 / 1024 }
        /Mi$/ { mb = $1 + 0 }
        /Gi$/ { mb = $1 * 1024 }
        { if (mb > max) max = mb }
        END { printf "%d %d\n", max, NR }')
  else
    total_mb=$(awk '/^MemTotal:/{printf "%d", $2 / 1024}' /proc/meminfo)
  fi
  free_mb=$((total_mb - services_mb))

  model_resources "$FAST_SIZE" 2;  fast_gb=$MEM_REQ
  model_resources "$SMART_SIZE" 6; smart_gb=$MEM_REQ

  local tier model need
  for tier in fast smart; do
    if [ "$tier" = fast ]; then model="$FAST_MODEL"; need=$fast_gb; else model="$SMART_MODEL"; need=$smart_gb; fi
    if [ $((need * 1024)) -gt "$free_mb" ]; then
      warn "$model needs ${need}GB of free memory and this machine won't have it. The $tier model won't start."
      echo "  To choose a smaller model, stop here and re-run the installer."
      return 0
    fi
  done
  local vram_mb="${GPU_VRAM%% *}"
  if [ "$HAS_GPU" = true ] && [[ "$vram_mb" =~ ^[0-9]+$ ]] && [ $((smart_gb * 1024)) -gt "$vram_mb" ]; then
    warn "$SMART_MODEL needs about ${smart_gb}GB and the GPU has $((vram_mb / 1024))GB. What doesn't fit runs on the CPU, slower."
  fi
  if [ "$nodes" -eq 1 ] && [ $(((fast_gb + smart_gb) * 1024)) -gt "$free_mb" ]; then
    warn "Not enough memory to run both models at once (${fast_gb}GB + ${smart_gb}GB)."
    echo "  While one is running, requests for the other by name will fail until the first"
    echo "  has been idle long enough to stop (5 to 10 minutes), and peag-auto answers with"
    echo "  the one that is running. Smaller models avoid this."
  fi
}

# Look up a model's download size in a catalogue, if it is listed
catalogue_size() {
  local model="$1" entry name label size level desc
  for entry in "${FAST_OPTIONS[@]}" "${SMART_OPTIONS[@]}"; do
    IFS='|' read -r name label size level desc <<< "$entry"
    [ "$name" = "$model" ] && { echo "$size"; return; }
  done
  echo ""
}

# catalogue_level MODEL TIER → the model's level in the catalogue, else the tier's default
catalogue_level() {
  local model="$1" tier="$2" entry name label size level desc default
  for entry in "${FAST_OPTIONS[@]}" "${SMART_OPTIONS[@]}"; do
    IFS='|' read -r name label size level desc <<< "$entry"
    [ "$name" = "$model" ] && { echo "$level"; return; }
  done
  default="DEFAULT_LEVEL_$tier"
  echo "${!default}"
}

select_models() {
  echo -e "${BOLD}${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
  echo -e "${BOLD}  Choose your models${NC}"
  echo -e "${BOLD}${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
  echo ""
  echo "  PEAG runs two models. Simple requests go to the fast one, harder"
  echo "  ones (and agents) to the smart one. Each starts when it is needed"
  echo "  and stops when idle. Change them later with: peag set-model"
  echo ""

  if [ -n "${PEAG_FAST_MODEL:-}" ]; then
    FAST_MODEL="$PEAG_FAST_MODEL"; FAST_SIZE="$(catalogue_size "$FAST_MODEL")"
    echo -e "  ${GREEN}✓${NC} fast: $FAST_MODEL (from PEAG_FAST_MODEL)"
  else
    echo -e "${CYAN}  FAST model — quick answers, runs well on a CPU${NC}"
    echo ""
    choose_model fast "$FAST_DEFAULT" FAST_OPTIONS "$CURRENT_FAST"
    FAST_MODEL="$CHOSEN_MODEL"; FAST_SIZE="$CHOSEN_SIZE"
  fi

  if [ -n "${PEAG_SMART_MODEL:-}" ]; then
    SMART_MODEL="$PEAG_SMART_MODEL"; SMART_SIZE="$(catalogue_size "$SMART_MODEL")"
    echo -e "  ${GREEN}✓${NC} smart: $SMART_MODEL (from PEAG_SMART_MODEL)"
  else
    echo -e "${CYAN}  SMART model — better reasoning, a GPU makes it much faster${NC}"
    echo ""
    choose_model smart "$SMART_DEFAULT" SMART_OPTIONS "$CURRENT_SMART"
    SMART_MODEL="$CHOSEN_MODEL"; SMART_SIZE="$CHOSEN_SIZE"
  fi

  local total
  total=$(awk -v a="${FAST_SIZE:-0}" -v b="${SMART_SIZE:-0}" 'BEGIN{printf "%.0f", a+b}')
  echo ""
  if [ "$FAST_SIZE" = "" ] || [ "$SMART_SIZE" = "" ]; then
    echo -e "${YELLOW}Model download: at least ~${total}GB (a custom model's size is unknown)${NC}"
  else
    echo -e "${YELLOW}Model download: ~${total}GB, plus ~5GB of container images${NC}"
  fi
  check_model_memory
  echo ""

  local confirm
  if [ "${PEAG_YES:-}" = "1" ]; then
    confirm=y
  else
    ask confirm "Proceed with installation? (y/n)"
    if [ -z "$confirm" ] && ! { : < /dev/tty; } 2>/dev/null; then
      die "No terminal to answer on. Re-run with PEAG_YES=1 to accept the defaults."
    fi
  fi
  if [ "$confirm" != "y" ] && [ "$confirm" != "Y" ]; then
    echo "Installation cancelled."
    exit 0
  fi
  echo ""
}

# An NVIDIA display or 3D controller on the PCI bus, whether or not its driver works
nvidia_card_present() {
  local dev
  for dev in /sys/bus/pci/devices/*; do
    [ "$(cat "$dev/vendor" 2>/dev/null)" = 0x10de ] && [[ "$(cat "$dev/class" 2>/dev/null)" == 0x03* ]] && return 0
  done
  return 1
}

install_dependencies() {
  info "Installing dependencies..."
  if ! command -v curl >/dev/null || [ ! -s /etc/ssl/certs/ca-certificates.crt ]; then
    # Ubuntu's automatic updates lock the package system for a while after booting
    apt-get update -qq
    apt-get install -y -qq -o DPkg::Lock::Timeout=600 curl ca-certificates >/dev/null
  fi
  ok "Dependencies ready."
  echo ""
}

# Settings that let k3s download images over slow or unreliable connections.
# Returns success if one is new and a k3s that is already running needs a restart.
configure_image_downloads() {
  local data="${PEAG_K3S_DATA_DIR:-/var/lib/rancher/k3s}" changed=false

  [ -d "$data/agent" ] || { mkdir -p "$data"; mkdir -m 700 "$data/agent"; }  # as k3s creates it

  # Download large layers in 16 MiB pieces. Registries such as ghcr.io end a download when
  # its link expires (5-10 minutes), so on a slow connection a layer of 1 GB (Open WebUI
  # has one) would otherwise start over forever.
  if write_setting "$data/agent/etc/containerd/config-v3.toml.d/peag.toml" "version = 3

[plugins.'io.containerd.cri.v1.images']
  concurrent_layer_fetch_buffer = 16777216"; then changed=true; fi

  # Look up names with Go's resolver. Some routers never answer IPv6 (AAAA) lookups, and
  # the C library built into k3s then fails the whole lookup, even with an IPv4 answer.
  if write_setting /etc/systemd/system/k3s.service.d/peag.conf "[Service]
Environment=GODEBUG=netdns=go"; then changed=true; fi

  [ "$changed" = true ] && systemctl is-active --quiet k3s 2>/dev/null
}

# write_setting FILE CONTENT → success if that changed the file
write_setting() {
  local content="# Written by the PEAG installer
$2"
  [ "$(cat "$1" 2>/dev/null)" != "$content" ] || return 1
  mkdir -p "$(dirname "$1")"
  echo "$content" > "$1"
}

# NVIDIA's container toolkit lets containers use the GPU. When k3s starts, it finds the
# toolkit and adds an "nvidia" runtime for them.
install_gpu_toolkit() {
  info "Installing NVIDIA's container toolkit..."
  local keyring=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  local repo=https://nvidia.github.io/libnvidia-container
  if ! command -v gpg >/dev/null; then
    apt-get install -y -qq -o DPkg::Lock::Timeout=600 gnupg >/dev/null || return 1
  fi
  curl -fsSL "$repo/gpgkey" | gpg --batch --yes --dearmor -o "$keyring" || return 1
  curl -fsSL "$repo/stable/deb/nvidia-container-toolkit.list" \
    | sed "s#deb https://#deb [signed-by=$keyring] https://#" \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list || return 1
  apt-get update -qq || return 1
  apt-get install -y -qq -o DPkg::Lock::Timeout=600 nvidia-container-toolkit >/dev/null || return 1
  ok "NVIDIA container toolkit installed."
}

install_k3s() {
  info "Installing Kubernetes (k3s)..."

  local node_type=cpu
  [ "$HAS_GPU" = true ] && node_type=gpu

  local k3s_args=(--disable traefik --disable servicelb --write-kubeconfig-mode 644
                  --node-label "node-type=$node_type" --node-label "peag=true")
  if [ -n "${PEAG_K3S_DATA_DIR:-}" ]; then
    k3s_args+=(--data-dir "$PEAG_K3S_DATA_DIR")
  fi

  local restart=false
  if configure_image_downloads; then restart=true; fi
  if [ "$HAS_GPU" = true ] && ! command -v nvidia-container-runtime >/dev/null; then
    if install_gpu_toolkit; then
      # k3s looks for NVIDIA's runtime when it starts
      systemctl is-active --quiet k3s 2>/dev/null && restart=true
    else
      warn "Couldn't install NVIDIA's container toolkit, so the models will run on the CPU."
    fi
  fi

  curl -sfL https://get.k3s.io | sh -s - "${k3s_args[@]}"
  if [ "$restart" = true ]; then
    systemctl daemon-reload
    systemctl restart k3s  # running containers are left alone
  fi

  export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
  echo "Waiting for the cluster..."
  until kubectl get nodes 2>/dev/null | grep -q " Ready"; do
    sleep 3
  done

  ok "Kubernetes ready."
  echo ""
}

# How many GPUs Kubernetes can give to pods, on all nodes together
schedulable_gpus() {
  kubectl get nodes -o jsonpath='{range .items[*]}{.status.allocatable.nvidia\.com/gpu}{"\n"}{end}' \
    | awk '{s+=$1} END{print s+0}'
}

# Let k3s give pods the GPU: NVIDIA's device plugin tells Kubernetes about it
enable_gpu() {
  local config="${PEAG_K3S_DATA_DIR:-/var/lib/rancher/k3s}/agent/etc/containerd/config.toml"
  if ! grep -Eqs "runtimes\.['\"]nvidia['\"]\]" "$config"; then
    warn "k3s has no NVIDIA runtime, so it can't give the GPU to the models."
    return 1
  fi
  info "Setting up the GPU for Kubernetes..."
  kubectl label nodes --all node-type=gpu --overwrite >/dev/null || return 1
  apply k8s/gpu/nvidia-device-plugin.yaml || return 1
  local i
  for i in $(seq 100); do
    [ "$(schedulable_gpus)" -eq 0 ] || return 0
    sleep 3
  done
  warn "Kubernetes still doesn't see the GPU after 5 minutes. What NVIDIA's device plugin says:"
  {
    # A plugin that couldn't start has no log, only the reason it couldn't
    kubectl get pods -n kube-system -l name=nvidia-device-plugin-ds -o jsonpath='{range .items[*].status.containerStatuses[*]}{.lastState.terminated.reason}: {.lastState.terminated.message}{"\n"}{end}'
    kubectl logs -n kube-system ds/nvidia-device-plugin-daemonset --tail=5
  } 2>&1 | grep -v '^: $' | sed 's/^/  /' >&2 || true
  return 1
}

# apply_modelconfig TIER MODEL SIZE HARDWARE
apply_modelconfig() {
  local tier="$1" model="$2" size="$3" hardware="$4"
  local cpu_req cpu_lim ttl behaviour concurrency replicas gpu_limit="" runtime="" runtime_line=""

  if [ "$tier" = fast ]; then
    model_resources "$size" 2
    cpu_req="500m"; cpu_lim="2"; ttl=600; behaviour=queue; concurrency=10; replicas=3
  else
    model_resources "$size" 6
    cpu_req="1"; cpu_lim="4"; ttl=300; behaviour=sse; concurrency=3; replicas=2
  fi
  if [ "$hardware" = gpu ]; then
    gpu_limit=$'\n      nvidia.com/gpu: "1"'
    # NVIDIA's runtime gives a container the GPU (k3s, and NVIDIA's GPU operator, call it nvidia)
    if kubectl get runtimeclass nvidia >/dev/null 2>&1; then
      runtime=nvidia
      runtime_line=$'\n  runtimeClassName: nvidia'
    fi
  fi

  local level previous p_model p_hardware p_runtime p_level
  level=$(catalogue_level "$model" "$tier")
  previous=$(kubectl get modelconfig "$tier" -n $NS -o jsonpath='{.spec.modelName}|{.spec.hardware}|{.spec.runtimeClassName}|{.spec.level}' 2>/dev/null || true)
  IFS='|' read -r p_model p_hardware p_runtime p_level <<< "$previous" || true
  if [ "$p_model|$p_hardware|$p_runtime" = "$model|$hardware|$runtime" ]; then
    # Its memory, idle time, level and so on may have been adjusted since. Tiers from
    # before there were levels get one; the model keeps running.
    if [ -z "$p_level" ]; then
      kubectl patch modelconfig "$tier" -n $NS --type=merge -p "{\"spec\":{\"level\":$level}}" >/dev/null
      echo "modelconfig/$tier is at level $level"
    else
      echo "modelconfig/$tier unchanged (exists)"
    fi
    return 0
  fi

  # A different model or hardware needs a fresh pod; the gateway recreates it on the next request
  if [ -n "$p_model" ]; then
    kubectl delete deployment "peag-$tier" -n $NS --ignore-not-found >/dev/null
  fi

  kubectl apply -f - <<EOF
apiVersion: peag.io/v1alpha1
kind: ModelConfig
metadata:
  name: $tier
  namespace: $NS
  labels:
    app: peag
spec:
  modelName: "$model"
  level: $level
  backend: ollama
  hardware: $hardware$runtime_line
  coldStartBehaviour: $behaviour
  idleTTLSeconds: $ttl
  resources:
    requests:
      cpu: "$cpu_req"
      memory: "${MEM_REQ}Gi"
    limits:
      cpu: "$cpu_lim"
      memory: "${MEM_LIM}Gi"$gpu_limit
  maxConcurrentRequests: $concurrency
  maxReplicas: $replicas
EOF
}

# Set GATEWAY_IMAGE to the exact version that "latest" is right now. The gateway can
# then restart without internet access, and re-running the installer updates it
# when there is a new version (and leaves it running when there isn't).
GATEWAY_REPO="ghcr.io/ade-daemon/peag-gateway"
select_gateway_image() {
  local token digest current
  GATEWAY_IMAGE="${PEAG_GATEWAY_IMAGE:-}"
  [ -z "$GATEWAY_IMAGE" ] || return 0

  token=$(curl -fsS -m 30 --retry 3 "https://ghcr.io/token?scope=repository:${GATEWAY_REPO#ghcr.io/}:pull" 2>/dev/null \
          | sed -n 's/.*"token":"\([^"]*\)".*/\1/p') || true
  digest=$(curl -fsSI -m 30 --retry 3 -H "Authorization: Bearer $token" \
             -H "Accept: application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.list.v2+json, application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json" \
             "https://ghcr.io/v2/${GATEWAY_REPO#ghcr.io/}/manifests/latest" 2>/dev/null \
           | tr -d '\r' | awk 'tolower($1)=="docker-content-digest:" {print $2}') || true
  if [[ "$digest" =~ ^sha256:[0-9a-f]{64}$ ]]; then
    GATEWAY_IMAGE="$GATEWAY_REPO@$digest"
    return 0
  fi

  current=$(kubectl get deployment peag-gateway -n $NS \
              -o jsonpath='{.spec.template.spec.containers[0].image}' 2>/dev/null || true)
  GATEWAY_IMAGE="${current:-$GATEWAY_REPO:latest}"
  [ -z "$current" ] || warn "Couldn't check for a newer gateway, so it stays on the version it has. Re-run the installer to update it."
}

install_peag() {
  info "Installing PEAG (manifests from $SOURCE)..."

  apply k8s/namespaces/ai-namespace.yaml

  # API keys for the gateway: one admin key and one for Open WebUI.
  # Kept if they already exist, so re-running the installer does not rotate them.
  if ! kubectl get secret peag-auth -n $NS >/dev/null 2>&1; then
    ADMIN_KEY="peag-$(head -c 24 /dev/urandom | od -An -tx1 | tr -d " \n")"
    WEBUI_KEY="peag-$(head -c 24 /dev/urandom | od -An -tx1 | tr -d " \n")"
    kubectl create secret generic peag-auth -n $NS \
      --from-literal=api-keys="$ADMIN_KEY,$WEBUI_KEY" \
      --from-literal=webui-key="$WEBUI_KEY"
  fi

  # Custom resources: model tiers and agents
  apply k8s/crds/modelconfig-crd.yaml
  apply k8s/crds/agentconfig-crd.yaml
  kubectl wait --for=condition=established --timeout=60s \
    crd/modelconfigs.peag.io crd/agentconfigs.peag.io >/dev/null

  # Storage for downloaded models and Open WebUI's data. PVC specs can't change
  # after creation, so existing ones are left alone.
  for pvc in ollama-models-fast ollama-models-smart open-webui-data peag-docs; do
    if kubectl get pvc "$pvc" -n $NS >/dev/null 2>&1; then
      echo "persistentvolumeclaim/$pvc unchanged (exists)"
    elif [ "$pvc" = open-webui-data ]; then
      apply k8s/open-webui/open-webui-pvc.yaml
    elif [ "$pvc" = peag-docs ]; then
      apply k8s/gateway/gateway-docs-pvc.yaml
    else
      kubectl apply -f "$(src k8s/base/ollama-model-pvcs.yaml)" -l "model=${pvc#ollama-models-}"
    fi
  done

  # Use a GPU only if Kubernetes can actually schedule one (needs the NVIDIA device plugin)
  local hardware=cpu
  if [ "$(schedulable_gpus)" -eq 0 ] && [ "$HAS_GPU" = true ] && [ "${PEAG_USE_EXISTING_CLUSTER:-}" != "1" ]; then
    enable_gpu || true
  fi
  if [ "$(schedulable_gpus)" -gt 0 ]; then
    hardware=gpu
    ok "The smart model will run on the GPU."
  elif [ "$HAS_GPU" = true ]; then
    if [ "${PEAG_USE_EXISTING_CLUSTER:-}" = "1" ]; then
      warn "This machine has a GPU, but Kubernetes can't use it yet (no NVIDIA device plugin)."
      warn "The smart model will run on the CPU. See the README to enable the GPU."
    else
      warn "The smart model will run on the CPU. Run the installer again to retry the GPU."
    fi
  fi
  apply_modelconfig fast  "$FAST_MODEL"  "$FAST_SIZE"  cpu
  apply_modelconfig smart "$SMART_MODEL" "$SMART_SIZE" "$hardware"

  # Isolated namespace where the code_runner tool executes untrusted code
  apply k8s/sandbox/sandbox.yaml

  apply k8s/redis/redis-deployment.yaml
  apply k8s/redis/redis-service.yaml

  apply k8s/gateway/gateway-rbac.yaml
  select_gateway_image
  fetch k8s/gateway/gateway-deployment.yaml \
    | sed "s|image: $GATEWAY_REPO:latest|image: $GATEWAY_IMAGE|" | kubectl apply -f -
  apply k8s/gateway/gateway-service.yaml

  # Agent Studio: the page goes in a ConfigMap that nginx serves
  local html
  html="$(mktemp)"
  fetch agent-studio.html > "$html"
  kubectl create configmap agent-studio-html -n $NS --from-file=index.html="$html" \
    --dry-run=client -o yaml | kubectl apply --server-side --force-conflicts -f -
  rm -f "$html"
  apply k8s/agent-studio/agent-studio.yaml

  # Plain Ollama, for API calls that don't name one of the model tiers
  apply k8s/ollama/ollama-deployment.yaml
  apply k8s/ollama/ollama-service.yaml

  echo ""
  echo "Waiting for PEAG to start (the first run downloads several GB of images)..."
  wait_for redis        900
  wait_for peag-gateway 900
  wait_for agent-studio 900
  wait_for ollama       1800

  # Open WebUI last: the node downloads images one at a time, and its image is big.
  # The models need Ollama's image, so they can download while this one does.
  apply k8s/open-webui/open-webui-deployment.yaml
  apply k8s/open-webui/open-webui-service.yaml
  echo ""
}

finish_startup() {
  echo "Waiting for Open WebUI..."
  wait_for open-webui 2400

  if [ -n "$NOT_READY" ]; then
    warn "Still starting:$NOT_READY. They will come up on their own; check with: peag status"
  else
    ok "PEAG installed."
  fi
  echo ""
}

# wait_for DEPLOYMENT SECONDS: wait until it runs the version just applied. Not fatal,
# because a slow image download only delays a component. (`kubectl rollout status` gives
# up at the Deployment's 10-minute progress deadline, so keep asking until our own.)
NOT_READY=""
wait_for() {
  local deployment="$1" timeout="$2" start=$SECONDS left
  echo "  $deployment..."
  while left=$(( timeout - (SECONDS - start) )); [ "$left" -gt 0 ]; do
    if kubectl rollout status "deployment/$deployment" -n $NS --timeout="${left}s" >/dev/null 2>&1; then
      echo -e "  ${GREEN}✓${NC} $deployment ($(( SECONDS - start ))s)"
      return 0
    fi
    sleep 5
  done
  echo -e "  ${YELLOW}✗${NC} $deployment is not ready after ${timeout}s"
  NOT_READY="$NOT_READY $deployment"
}

install_cli() {
  info "Installing the peag CLI..."

  CLI_DIR=/usr/local/bin
  if [ ! -w "$CLI_DIR" ]; then
    CLI_DIR="$HOME/.local/bin"
    mkdir -p "$CLI_DIR"
  fi

  cat > "$CLI_DIR/peag" << 'CLISCRIPT'
#!/bin/bash
# peag — manage a PEAG install
set -eo pipefail
NS=ai

if [ -z "${KUBECONFIG:-}" ] && [ ! -f "$HOME/.kube/config" ] && [ -f /etc/rancher/k3s/k3s.yaml ]; then
  export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
fi

die() { echo "Error: $*" >&2; exit 1; }

tier_names() {
  kubectl get modelconfigs -n $NS --sort-by=.spec.level -o jsonpath='{range .items[*]}{.metadata.name} {end}'
}

tier_arg() {
  [ -n "$1" ] && kubectl get modelconfig "$1" -n $NS >/dev/null 2>&1 \
    || die "There is no tier '$1'. The tiers: $(tier_names)"
}

# Memory (GiB) and disk for a tier's model, by level: about what models of that size need
LEVEL_MEMORY=(0 2 2 3 6 10 21 44)
LEVEL_DISK=(0 10 10 10 15 20 40 80)

add_tier() {
  local name="$1" model="$2" level="$3" i mem disk largest
  [ -n "$name" ] && [ -n "$model" ] && [ -n "$level" ] \
    || die "Usage: peag add-tier <name> <ollama-model> <level>, e.g. peag add-tier large qwen2.5:32b 6"
  [[ "$name" =~ ^[a-z]([a-z0-9-]{0,28}[a-z0-9])?$ ]] \
    || die "A tier's name is lowercase letters, digits and hyphens, at most 30, starting with a letter."
  [ "$name" != peag-auto ] && [ "$name" != auto ] || die "'$name' is taken: it is how PEAG picks a tier itself."
  [[ "$level" =~ ^[1-9][0-9]?$ ]] || die "The level is a whole number: 1 for the smallest models, 7 for about 70B."
  ! kubectl get modelconfig "$name" -n $NS >/dev/null 2>&1 \
    || die "There is already a tier '$name'. To change its model: peag set-model $name <model>"
  i=$(( level < 7 ? level : 7 ))
  mem=${LEVEL_MEMORY[$i]}; disk=${LEVEL_DISK[$i]}

  largest=$(kubectl get nodes -o jsonpath='{range .items[*]}{.status.allocatable.memory}{"\n"}{end}' | awk '
    { gib = $1 / 1073741824 } /Ki$/ { gib = $1 / 1048576 } /Mi$/ { gib = $1 / 1024 } /Gi$/ { gib = $1 + 0 }
    { if (gib > max) max = gib } END { printf "%d", max }')
  if [ "${largest:-0}" -gt 0 ] && [ "$mem" -gt "$largest" ]; then
    echo "Warning: a level-$level model needs about ${mem}GB of memory, and this machine has ${largest}GB for PEAG." >&2
    echo "  It won't start here. Remove it with: peag remove-tier $name" >&2
  fi

  kubectl apply -f - >/dev/null <<TIER
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: ollama-models-$name
  namespace: $NS
  labels:
    app: peag
    tier: storage
    model: $name
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: ${disk}Gi
---
apiVersion: peag.io/v1alpha1
kind: ModelConfig
metadata:
  name: $name
  namespace: $NS
  labels:
    app: peag
spec:
  modelName: "$model"
  level: $level
  backend: ollama
  hardware: cpu
  volume: ollama-models-$name
  coldStartBehaviour: sse
  idleTTLSeconds: 300
  resources:
    requests:
      cpu: "1"
      memory: "${mem}Gi"
    limits:
      cpu: "4"
      memory: "$((mem * 2))Gi"
  maxConcurrentRequests: 3
  maxReplicas: 1
TIER
  echo "Added the tier $name: $model at level $level."
  download "$name" || { echo "Retry the download with: peag download $name" >&2; return 1; }
  echo "peag-auto sends a prompt to the lowest tier at the level it needs or above: see peag models."
  echo "Its memory and CPU limits: kubectl edit modelconfig $name -n $NS"
}

remove_tier() {
  local name="$1" volume
  [ -n "$name" ] || die "Usage: peag remove-tier <name>"
  case "$name" in
    fast|smart) die "fast and smart are the installer's tiers. To change their model: peag set-model $name <model>" ;;
  esac
  tier_arg "$name"
  volume=$(kubectl get modelconfig "$name" -n $NS -o jsonpath='{.spec.volume}')
  kubectl delete deployment "peag-$name" -n $NS --ignore-not-found >/dev/null
  kubectl delete service "peag-$name" -n $NS --ignore-not-found >/dev/null
  kubectl delete modelconfig "$name" -n $NS >/dev/null
  # Kubernetes keeps a volume while any pod refers to it, a finished download's too
  kubectl delete job "peag-download-$name" -n $NS --ignore-not-found --wait=true >/dev/null
  # Only its own volume, which holds its model and nothing else
  if [ "$volume" = "ollama-models-$name" ]; then
    kubectl delete pvc "$volume" -n $NS --ignore-not-found >/dev/null
  fi
  echo "Removed the tier $name."
}

# A dual-stack node lists an IPv4 and an IPv6 address: prefer IPv4, bracket IPv6 for URLs
node_ip() {
  local ips ip
  ips=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')
  ip=$(echo "$ips" | tr ' ' '\n' | grep -m1 -E '^[0-9]+(\.[0-9]+){3}$' || true)
  [ -n "$ip" ] || ip="[${ips%% *}]"
  echo "$ip"
}

# Documents agents can read: in the peag-docs volume, at /data/docs in the gateway
DOCS=/data/docs
DOC_TYPES="txt md csv pdf json yaml yml html py js"

in_gateway() { kubectl exec -i -n $NS deploy/peag-gateway -- "$@"; }

docs() {
  local sub="${1:-list}" name failed=0
  [ $# -eq 0 ] || shift
  case "$sub" in
    list)
      in_gateway python -c '
import os, sys
docs = sys.argv[1]
found = []
for root, dirs, files in os.walk(docs):
    dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "lost+found")
    for f in sorted(files):
        if not f.startswith("."):
            path = os.path.join(root, f)
            found.append((os.path.relpath(path, docs), os.path.getsize(path)))
if not found:
    print("No documents yet. Add some with: peag docs add <file>...")
for name, size in found:
    print(f"{size / 1e6:8.1f} MB  {name}" if size >= 100_000 else f"{size / 1e3:8.1f} KB  {name}")
' "$DOCS"
      ;;
    add)
      [ $# -gt 0 ] || die "Usage: peag docs add <file>..."
      for file in "$@"; do
        name=$(basename "$file")
        if [ ! -f "$file" ]; then
          echo "Not added: $file is not a file." >&2; failed=1; continue
        fi
        case " $DOC_TYPES " in
          *" $(echo "${name##*.}" | tr A-Z a-z) "*) ;;
          *) echo "Not added: agents can't read $name. They read: $DOC_TYPES" >&2; failed=1; continue ;;
        esac
        case "$name" in
          .*) echo "Not added: $name starts with a dot, and agents don't see those." >&2; failed=1; continue ;;
        esac
        # Written whole or not at all, so an agent never reads half a file
        in_gateway sh -c 'cat > "$1.part" && mv "$1.part" "$1"' sh "$DOCS/$name" < "$file"
        echo "Added $name"
      done
      return $failed
      ;;
    remove)
      [ $# -gt 0 ] || die "Usage: peag docs remove <name>..."
      for name in "$@"; do
        case "$name" in
          ""|*/*|.*) echo "Not removed: give the name 'peag docs' shows, like report.pdf" >&2; failed=1; continue ;;
        esac
        if in_gateway sh -c '[ -f "$1" ] && rm -f -- "$1"' sh "$DOCS/$name"; then
          echo "Removed $name"
        else
          echo "Not removed: there is no document $name. See: peag docs" >&2; failed=1
        fi
      done
      return $failed
      ;;
    *) die "Usage: peag docs [add <file>... | remove <name>...]" ;;
  esac
}

# Download a tier's model into its volume, so the first request doesn't wait for it
download() {
  local tier="$1" model pvc job
  model=$(kubectl get modelconfig "$tier" -n $NS -o jsonpath='{.spec.modelName}') \
    || die "No ModelConfig '$tier'."
  # Same choice of volume as the gateway makes for the model pod (scheduler.py)
  pvc=$(kubectl get modelconfig "$tier" -n $NS -o jsonpath='{.spec.volume}')
  if [ -z "$pvc" ]; then
    case "$tier" in
      fast|smart) pvc="ollama-models-$tier" ;;
      *) if [ "$(kubectl get modelconfig "$tier" -n $NS -o jsonpath='{.spec.hardware}')" = gpu ]; then
           pvc=ollama-models-smart
         else
           pvc=ollama-models-fast
         fi ;;
    esac
  fi
  job="peag-download-$tier"

  echo "Downloading $model for the $tier tier..."
  kubectl delete job "$job" -n $NS --ignore-not-found >/dev/null
  kubectl apply -f - >/dev/null <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  name: $job
  namespace: $NS
  labels:
    app: peag-download
spec:
  backoffLimit: 4
  ttlSecondsAfterFinished: 3600
  template:
    metadata:
      labels:
        app: peag-download
    spec:
      restartPolicy: OnFailure
      containers:
        - name: ollama
          image: ollama/ollama:0.40.22
          imagePullPolicy: IfNotPresent
          command:
            - sh
            - -c
            - |
              ollama serve >/dev/null 2>&1 &
              until ollama list >/dev/null 2>&1; do sleep 1; done
              ollama pull "\$0"
            - "$model"
          volumeMounts:
            - name: models
              mountPath: /root/.ollama
      volumes:
        - name: models
          persistentVolumeClaim:
            claimName: $pvc
EOF

  local start=$SECONDS succeeded failed minutes last_report=0
  while true; do
    succeeded=$(kubectl get job "$job" -n $NS -o jsonpath='{.status.succeeded}' 2>/dev/null || true)
    failed=$(kubectl get job "$job" -n $NS -o jsonpath='{.status.conditions[?(@.type=="Failed")].status}' 2>/dev/null || true)
    if [ "$succeeded" = "1" ]; then
      echo "✓ $model downloaded ($(( (SECONDS - start) / 60 ))m)."
      return 0
    fi
    if [ "$failed" = "True" ]; then
      echo "Download of $model failed. Last log lines:" >&2
      kubectl logs "job/$job" -n $NS --tail=5 2>/dev/null | tr '\r' '\n' | tail -5 >&2
      echo "Check the model name at https://ollama.com/library, then: peag download $tier" >&2
      return 1
    fi
    sleep 15
    minutes=$(( (SECONDS - start) / 60 ))
    if [ "$minutes" -gt "$last_report" ]; then
      if kubectl get pods -n $NS -l "job-name=$job" \
          -o jsonpath='{.items[*].status.containerStatuses[*].state.waiting.reason}' 2>/dev/null | grep -q ImagePull; then
        echo "  ...can't download Ollama itself yet, still retrying. Check the internet connection (${minutes}m)"
      else
        echo "  ...still downloading $model (${minutes}m)"
      fi
      last_report=$minutes
    fi
  done
}

# Measuring each tier's level on this machine (gateway/calibration.py), run in the gateway
CALIBRATE_PY='
import json, os, sys, time, urllib.error, urllib.request
sub, args = sys.argv[1], sys.argv[2:]
key = os.environ.get("PEAG_API_KEYS", "").split(",")[0].strip()
def call(method, path, body=None):
    request = urllib.request.Request(
        "http://localhost:8000" + path, method=method, data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as reply:
            return json.load(reply)
    except urllib.error.HTTPError as e:
        detail = json.load(e).get("detail", "")
        if e.code == 409:
            return None
        sys.exit("Error: " + str(detail))
def tally(levels):
    return "  ".join("{}: {}/{}".format(l, t["passed"], t["passed"] + t["failed"]) for l, t in sorted(levels.items(), key=lambda kv: int(kv[0])))
def table(status):
    if status["state"] == "never":
        print("No calibration yet. Start one with: peag calibrate")
        return
    print("Calibration {}, cases version {}. A level counts once {:.0%} of its cases are right,".format(
        status["state"], status["version"], status["pass_share"]))
    print("along with every level below it. Right/asked, by level of the cases:")
    print()
    print("{:<10} {:<20} {:>6} {:>8}   {}".format("TIER", "MODEL", "LEVEL", "MEASURED", "BY LEVEL"))
    for t in status["tiers"]:
        measured = "-" if t["level"] is None else str(t["level"])
        print("{:<10} {:<20} {:>6} {:>8}   {}".format(t["tier"], t["model"], t["level_before"], measured, tally(t["levels"])))
        if t["error"]:
            print("           stopped: " + t["error"])
if sub == "run":
    fresh = "--fresh" in args
    tiers = [a for a in args if a != "--fresh"]
    started = call("POST", "/v1/calibrate", {"tiers": tiers, "fresh": fresh})
    print("Following the calibration that is already running." if started is None else
          "Calibrating {}. Each tier answers the cases level by level, so this takes".format(", ".join(t["tier"] for t in started["tiers"])))
    if started is not None:
        print("minutes for small models and longer for big ones on a CPU.")
    print("It runs in the gateway: Ctrl-C stops watching, not the run (peag calibrate stop does).")
    print()
    shown = {}
    while True:
        status = call("GET", "/v1/calibrate")
        for t in status["tiers"]:
            line = "  {}: {}".format(t["tier"], tally(t["levels"]) or "waiting")
            if t["now"]:
                line += "  (now: {})".format(t["now"])
            elif t["level"] is not None:
                line += "  -> level {}".format(t["level"])
            if t["levels"] and shown.get(t["tier"]) != line:
                print(line, flush=True)
                shown[t["tier"]] = line
        if status["state"] != "running":
            break
        time.sleep(float(os.environ.get("PEAG_POLL_SECONDS", 5)))
    print()
    table(status)
elif sub == "status":
    table(call("GET", "/v1/calibrate"))
elif sub == "failures":
    status = call("GET", "/v1/calibrate?replies=true")
    for t in status.get("tiers", []):
        if args and t["tier"] not in args:
            continue
        for f in sorted(t.get("failures", []), key=lambda f: f["level"]):
            print("== {} failed {} (level {}): {}".format(t["tier"], f["id"], f["level"], f["why"]))
            print(f["reply"].strip())
            print()
elif sub == "stop":
    table(call("DELETE", "/v1/calibrate"))
elif sub == "levels":
    status = call("GET", "/v1/calibrate")
    for t in status.get("tiers", []):
        if t["level"] and not t["error"] and t["level"] != t["level_before"]:
            print(t["tier"], t["level"])
'

calibrate() {
  local sub=run levels tier level answer=""
  case "${1:-}" in
    status|failures|stop) sub="$1"; shift ;;
    -h|--help|help) die "Usage: peag calibrate [--fresh] [tier...] | status | failures [tier...] | stop" ;;
  esac
  in_gateway python -c "$CALIBRATE_PY" "$sub" "$@" || return
  [ "$sub" = run ] || [ "$sub" = stop ] || return 0
  levels=$(in_gateway python -c "$CALIBRATE_PY" levels)
  [ -n "$levels" ] || return 0
  echo ""
  echo "Measured levels that differ from the tiers' levels now:"
  echo "$levels" | while read -r tier level; do echo "  $tier: $level"; done
  if [ -n "${PEAG_YES:-}" ]; then
    answer=y
  elif ( : </dev/tty ) 2>/dev/null; then
    read -r -p "Set them? peag-auto then sends requests by them. [y/N] " answer </dev/tty || answer=""
  fi
  case "$answer" in
    y|Y|yes|YES)
      echo "$levels" | while read -r tier level; do
        kubectl patch modelconfig "$tier" -n $NS --type=merge -p "{\"spec\":{\"level\":$level}}" >/dev/null
        echo "Set $tier to level $level"
      done
      ;;
    *) echo "Not set. To set one: kubectl patch modelconfig <tier> -n $NS --type=merge -p '{\"spec\":{\"level\":<level>}}'" ;;
  esac
}

# What peag-auto learned from escalations (gateway/learning.py), asked of the gateway
learned() {
  local sub="${1:-show}"
  case "$sub" in
    show|cases|forget) ;;
    *) die "Usage: peag learned [cases | forget]" ;;
  esac
  in_gateway python -c '
import json, os, sys, time, urllib.request
sub = sys.argv[1]
key = os.environ.get("PEAG_API_KEYS", "").split(",")[0].strip()
def call(method, path):
    request = urllib.request.Request("http://localhost:8000" + path, method=method,
                                     headers={"Authorization": "Bearer " + key})
    with urllib.request.urlopen(request, timeout=30) as reply:
        return json.load(reply)
if sub == "forget":
    call("DELETE", "/v1/learned")
    print("Forgotten. peag-auto goes by the router alone until it learns again.")
    sys.exit()
learned = call("GET", "/v1/learned?escalations=1000")
if sub == "cases":
    levels = {t["name"]: t["level"] for t in call("GET", "/v1/tiers")["tiers"]}
    print("# Prompts that were escalated, for tests/routing_cases.yaml. Each level is a guess,")
    print("# the level of the tier that answered after the escalation: check it before adding.")
    done = set()
    for e in learned["escalations"]:
        if e["prompt"] in done or not e["prompt"].strip():
            continue
        done.add(e["prompt"])
        print("  - {{level: {}, prompt: {}}}  # router said {level}; {from} -> {to}, {reason}".format(
            levels.get(e["to"], e["level"]), json.dumps(e["prompt"]), **e))
    sys.exit()
kinds = learned["kinds"]
print("Answers and escalations over the last {days} days. A tier is skipped for a kind".format(**learned))
print("of request once it answered it {skip_after} times and {skip_rate:.0%} of those were escalated.".format(**learned))
print()
if not kinds:
    print("Nothing counted yet: peag-auto counts as people use it.")
else:
    width = max(len(k["kind"]) for k in kinds)
    print("{:<{w}}  {:<10} {:<18} {:>8} {:>10}".format("KIND", "TIER", "MODEL", "ANSWERED", "ESCALATED", w=width))
    for k in kinds:
        rate = "{:.0%}".format(k["escalated"] / k["answered"]) if k["answered"] else "-"
        print("{kind:<{w}}  {tier:<10} {model:<18} {answered:>8} {escalated:>5} {rate:>4}{skipped}".format(
            w=width, rate=rate, **{**k, "skipped": "  skipped" if k["skipped"] else ""}))
latest = learned["escalations"][:10]
if latest:
    print()
    print("Latest escalations:")
    for e in latest:
        prompt = " ".join(e["prompt"].split())
        print("  {when}  {from} -> {to:<8} {reason:<12} {prompt}".format(
            when=time.strftime("%Y-%m-%d %H:%M", time.localtime(e["at"])),
            **{**e, "prompt": prompt[:60] + "..." if len(prompt) > 60 else prompt}))
' "$sub"
}

case "$1" in
  status)
    kubectl get pods -n $NS
    echo ""
    kubectl get modelconfigs -n $NS
    ;;
  models|tiers)
    kubectl get modelconfigs -n $NS --sort-by=.spec.level \
      -o custom-columns='TIER:.metadata.name,LEVEL:.spec.level,MODEL:.spec.modelName,HARDWARE:.spec.hardware,MEMORY:.spec.resources.limits.memory'
    ;;
  add-tier)
    add_tier "$2" "$3" "$4"
    ;;
  remove-tier)
    remove_tier "$2"
    ;;
  set-model)
    [ -n "$2" ] && [ -n "$3" ] || die "Usage: peag set-model <tier> <ollama-model>"
    tier_arg "$2"
    kubectl patch modelconfig "$2" -n $NS --type=merge -p "{\"spec\":{\"modelName\":\"$3\"}}" >/dev/null
    # The running pod serves the old model; the gateway starts a new one on the next request
    kubectl delete deployment "peag-$2" -n $NS --ignore-not-found >/dev/null
    download "$2"
    echo "The $2 tier now uses $3. Its memory limits are unchanged: kubectl edit modelconfig $2 -n $NS"
    ;;
  download)
    [ -n "$2" ] || die "Usage: peag download <tier>"
    tier_arg "$2"
    download "$2"
    ;;
  key)
    kubectl get secret peag-auth -n $NS -o jsonpath='{.data.api-keys}' | base64 -d | cut -d, -f1
    echo ""
    ;;
  docs)
    shift
    docs "$@"
    ;;
  learned)
    learned "$2"
    ;;
  calibrate)
    shift
    calibrate "$@"
    ;;
  urls)
    IP=$(node_ip)
    echo "Open WebUI:    http://$IP:30000"
    echo "Agent Studio:  http://$IP:30080"
    echo "Gateway API:   http://$IP:30800"
    ;;
  start)
    systemctl start k3s
    echo "PEAG started."
    ;;
  stop)
    systemctl stop k3s
    # Stopping the k3s service leaves its containers running; this stops them too
    [ -x /usr/local/bin/k3s-killall.sh ] && /usr/local/bin/k3s-killall.sh >/dev/null 2>&1
    echo "PEAG stopped."
    ;;
  *)
    echo "PEAG — Private Enterprise AI Gateway"
    echo ""
    echo "Commands:"
    echo "  peag status                           Show running services and model tiers"
    echo "  peag models                           Show the tiers, by level, and the model each uses"
    echo "  peag add-tier <name> <model> <level>  Add a tier, e.g. peag add-tier large qwen2.5:32b 6"
    echo "  peag remove-tier <name>               Remove a tier and its downloaded model"
    echo "  peag set-model <tier> <model>         Switch a tier to another Ollama model"
    echo "  peag download <tier>                  Re-download a tier's model"
    echo "  peag docs                             List the documents agents can read"
    echo "  peag docs add <file>...               Add documents (txt, md, csv, pdf, json, yaml, html)"
    echo "  peag docs remove <name>...            Remove documents"
    echo "  peag calibrate [tier...]              Measure each tier's level on this machine, and set it"
    echo "  peag calibrate status | failures | stop"
    echo "  peag learned                          What peag-auto learned from wrong answers"
    echo "  peag learned cases                    Escalated prompts, as cases for the routing tests"
    echo "  peag learned forget                   Forget it; the router alone decides again"
    echo "  peag key                              Print the admin API key"
    echo "  peag urls                             Print the web addresses"
    echo "  peag start | stop                     Start or stop PEAG (k3s installs)"
    echo ""
    echo "Models: https://ollama.com/library"
    ;;
esac
CLISCRIPT

  chmod +x "$CLI_DIR/peag"
  PEAG_CLI="$CLI_DIR/peag"
  ok "CLI installed at $PEAG_CLI"
  echo ""
}

download_models() {
  info "Downloading models (this can take a while)..."
  echo ""
  "$PEAG_CLI" download fast  || warn "Retry later with: peag download fast"
  "$PEAG_CLI" download smart || warn "Retry later with: peag download smart"
  echo ""
}

print_success() {
  local ips ip
  ips=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')
  ip=$(echo "$ips" | tr ' ' '\n' | grep -m1 -E '^[0-9]+(\.[0-9]+){3}$' || true)
  [ -n "$ip" ] || ip="[${ips%% *}]"

  echo ""
  echo -e "${GREEN}${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
  if [ -n "$NOT_READY" ]; then
    echo -e "${GREEN}${BOLD}  PEAG is installed (still starting:$NOT_READY)${NC}"
  else
    echo -e "${GREEN}${BOLD}  PEAG is ready!${NC}"
  fi
  echo -e "${GREEN}${BOLD}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
  echo ""
  echo -e "  ${BOLD}Open WebUI:${NC}    http://$ip:30000   (the first account created becomes the admin)"
  echo -e "  ${BOLD}Agent Studio:${NC}  http://$ip:30080"
  echo -e "  ${BOLD}Gateway API:${NC}   http://$ip:30800"
  echo ""
  echo -e "  ${BOLD}Models:${NC}"
  echo -e "    ${GREEN}✓${NC} fast:  $FAST_MODEL"
  echo -e "    ${GREEN}✓${NC} smart: $SMART_MODEL"
  echo ""
  echo -e "  ${BOLD}API key${NC} for Agent Studio and API clients (send as 'Authorization: Bearer <key>'):"
  echo -e "    ${CYAN}peag key${NC}"
  echo ""
  echo -e "  ${BOLD}More:${NC} ${CYAN}peag status${NC}, ${CYAN}peag models${NC}, ${CYAN}peag set-model smart mistral:7b${NC}"
  echo ""
  echo -e "${BLUE}  Your data stays on this machine. Always.${NC}"
  echo ""
}

# ── Run installer ─────────────────────────────────────────────────────────────
print_banner
check_requirements
find_current_models
select_models
if [ "${PEAG_USE_EXISTING_CLUSTER:-}" != "1" ]; then
  install_dependencies
  install_k3s
fi
install_peag
install_cli
download_models
finish_startup
print_success
