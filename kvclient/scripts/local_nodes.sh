#!/bin/bash
# scripts/local_nodes.sh <work dir> [N=20] [K1=1] [K2=N/K1] [R=K1] [port=21000]
set -e
W=${1:?work dir}; N=${2:-20}; K1=${3:-1}; K2=${4:-$((N / K1))}; R=${5:-$K1}; PORT=${6:-21000}
BIN=${KVC_NODE:-./kvc-node}
mkdir -p "$W"
{ echo "grid $K1 $K2 $R"; for ((i = 0; i < N; i++)); do echo "127.0.0.1 $((PORT + i))"; done; } > "$W/cluster.txt"
trap 'kill $(jobs -p) 2>/dev/null' EXIT
trap exit INT TERM
for ((i = 0; i < N; i++)); do "$BIN" --cluster "$W/cluster.txt" --self $i --dir "$W/node$i" --cap-gb "${CAP_GB:-5}" & done
wait