#!/bin/bash
# Runs on every machine of the job
#   run_machine_v3.sh info                    prints: rank host address device cpu-key cpu-model
#   run_machine_v3.sh build                   builds kvc-bench and kvc-node for this machine's CPU
#   run_machine_v3.sh run <name> <args...>    this machine's kvc-node processes + kvc-bench <args...>

RANK=$SLURM_PROCID
ME=${SLURMD_NODENAME:-$(hostname -s)}
# a build only suits cpu with same instructions
KEY=$(lscpu | sed -n 's/^Flags: *//p' | tr ' ' '\n' | sort | md5sum | cut -c1-8)
# every job builds and runs its own programs: several jobs can run at the same time
BUILD=$LOGS/build-$KEY

fail() { echo "$ME: $*" >&2; exit 1; }

case $1 in
info)
    if [ -n "$IFACE" ]; then
        DEV=$IFACE
        ADDR=$(ip -4 -o addr show dev "$DEV" 2>/dev/null | awk '{ sub("/.*", "", $4); print $4; exit }')
    else
        for h in $HOSTS; do [ "$h" != "$ME" ] && OTHER=$h && break; done
        PEER=$(getent ahostsv4 "$OTHER" | awk '{ print $1; exit }')
        read -r DEV ADDR < <(ip -4 -o route get "$PEER" 2>/dev/null |
            awk '{ for (i = 1; i < NF; i++) { if ($i == "dev") d = $(i + 1); if ($i == "src") s = $(i + 1) } print d, s }')
    fi
    case $ADDR in ""|127.*) fail "no usable network address (device '$DEV'); set IFACE in the slurm script";; esac
    echo "$RANK $ME $ADDR $DEV $KEY $(lscpu | sed -n 's/^Model name: *//p' | head -1)"
    ;;

build)
    # rm -rf "$BUILD"
    cmake -S "$BENCH_DIR" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release &&
        cmake --build "$BUILD" -j "${SLURM_CPUS_PER_TASK:-4}" --target kvc-bench kvc-node || fail "build failed"
    ;;

run)
    NAME=$2; shift 2
    BENCH=$(find "$BUILD" -type f -name kvc-bench | head -1)
    NODE=$(find "$BUILD" -type f -name kvc-node | head -1)
    [ -x "$BENCH" ] && [ -x "$NODE" ] || fail "no program in $BUILD"
    MACHINES=$(wc -w <<< "$HOSTS")
    DIR=$WORK/$NAME-$RANK       
    mkdir -p "$DIR" || fail "cannot create $DIR"
    FREE_GB=$(df -Pk "$DIR" | awk 'NR == 2 { print int($4 / 1048576) }')
    [ "$FREE_GB" -ge 10 ] || echo "WARNING: $ME has only $FREE_GB GB free in $WORK, a run may need about 5 GB"

    # every user keeps a connection to every node: 64 users on 4 machines need more than the usual limit of 1024 files
    ulimit -n "$(ulimit -Hn)" 2>/dev/null
    NEED=$(((USERS / MACHINES + 1) * USERS + 200))
    [ "$(ulimit -n)" = unlimited ] || [ "$(ulimit -n)" -ge "$NEED" ] || fail "at most $(ulimit -n) open files, $USERS users need $NEED"

    PIDS=()
    cleanup() { trap '' INT TERM; kill "${PIDS[@]}" 2>/dev/null; wait 2>/dev/null; rm -rf "${DIR:?}"; rmdir "$WORK" 2>/dev/null; }
    trap cleanup EXIT
    trap 'exit 1' INT TERM

    # node i = user i, on machine i % MACHINES
    for ((i = RANK; i < USERS; i += MACHINES)); do
        "$NODE" --cluster "$CLUSTER" --self "$i" --dir "$DIR/node$i" --cap-gb 5 >> "$LOGS/$NAME.nodes-$ME.log" 2>&1 &
        PIDS+=($!)
    done
    address() { awk -v n="$1" '$1 != "grid" { if (k++ == n) print $1 }' "$CLUSTER"; }
    ADDR=$(address "$RANK")
    k=0
    for ((i = RANK; i < USERS; i += MACHINES)); do
        for ((t = 0; t < 50; t++)); do
            (exec 3<> "/dev/tcp/$ADDR/$((PORT + i))") 2>/dev/null && break
            sleep 0.2
        done
        [ $t -lt 50 ] && kill -0 "${PIDS[$k]}" 2>/dev/null || fail "node $i did not start on $ADDR:$((PORT + i)), see $LOGS/$NAME.nodes-$ME.log"
        k=$((k + 1))
    done

    # each user's own view of the cluster: its own node on the disk, its neighbours (same machine) through the relay
    if [ "$RELAY" = 1 ]; then
        PREV=$(((RANK + MACHINES - 1) % MACHINES)); PREV_ADDR=$(address "$PREV"); NEXT_ADDR=$(address $(((RANK + 1) % MACHINES)))
        SPEC=
        for ((i = PREV; i < USERS; i += MACHINES)); do SPEC+=${SPEC:+,}$ADDR:$((PORT + USERS + 1 + i))=$PREV_ADDR:$((PORT + i)); done
        "$BENCH" --relay "$SPEC" 2>> "$LOGS/$NAME.relay-$ME.log" &
        PIDS+=($!); RELAY_PID=$!
        for ((t = 0; t < 50; t++)); do
            (exec 3<> "/dev/tcp/$ADDR/$((PORT + USERS + 1 + PREV))") 2>/dev/null && break
            sleep 0.2
        done
        [ $t -lt 50 ] && kill -0 "$RELAY_PID" 2>/dev/null || fail "the relay did not start, see $LOGS/$NAME.relay-$ME.log"
    else
        NEXT_ADDR=
    fi
    for ((u = RANK; u < USERS; u += MACHINES)); do
        awk -v u="$u" -v m="$MACHINES" -v relay="$NEXT_ADDR" -v base="$((PORT + USERS + 1))" -v dir="$DIR/node$u" '
            $1 == "grid"                  { print; next }
            i == u                        { print $1, $2, dir; i++; next }
            relay != "" && i % m == u % m { print relay, base + i; i++; next }
                                          { print; i++ }' i=0 "$CLUSTER" > "$DIR/cluster-$u.txt"
    done

    COORD=$(awk '$1 != "grid" { print $1; exit }' "$CLUSTER"):$((PORT + USERS))
    [ "$NET_LOG" = 1 ] && [[ $NAME != probe* ]] && set -- "$@" --net-log "$LOGS/$NAME.net-$ME.csv"
    "$BENCH" --rank "$RANK" --ranks "$MACHINES" --coord "$COORD" --token "kvc-$JOB-$NAME" \
        --cluster "$DIR/cluster-{user}.txt" --work "$DIR/clients" "$@" 2> "$LOGS/$NAME.bench-$ME.err" &
    PIDS+=($!)
    wait $! || { tail -n 3 "$LOGS/$NAME.bench-$ME.err" >&2; fail "kvc-bench failed, see $LOGS/$NAME.bench-$ME.err"; }
    ;;
*)  fail "unknown command: $1";;
esac
