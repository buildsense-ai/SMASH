#!/bin/sh
# Isolated AppWorld v2 sandbox for SMASH 417-TC Contrastive Branch.
# During `run`, only task dbs + specs.json (never ground_truth/) are mounted.
# Official `grade` runs in a separate namespace after execution finishes.
set -eu

mode=$1
root=$2

if [ "$mode" = "dump_meta" ]; then
    out_dir=$3
    mkdir -p "$out_dir/datasets" "$out_dir/api_docs/standard" "$out_dir/tasks"
    cp "$root/bench/data/datasets/train.txt" "$out_dir/datasets/"
    cp "$root/bench/data/datasets/dev.txt" "$out_dir/datasets/"
    cp "$root/bench/data/datasets/test_normal.txt" "$out_dir/datasets/"
    cp "$root/bench/data/datasets/test_challenge.txt" "$out_dir/datasets/"
    cp "$root/bench/data/api_docs/standard/"*.json "$out_dir/api_docs/standard/"
    for split in train dev test_normal test_challenge; do
        while IFS= read -r tid || [ -n "$tid" ]; do
            tid=$(printf '%s' "$tid" | tr -d '\r')
            [ -n "$tid" ] || continue
            if [ -f "$root/bench/data/tasks/$tid/specs.json" ]; then
                mkdir -p "$out_dir/tasks/$tid"
                cp "$root/bench/data/tasks/$tid/specs.json" "$out_dir/tasks/$tid/specs.json"
            fi
        done < "$root/bench/data/datasets/${split}.txt"
    done
    printf 'DUMP_META_OK\n'
    exit 0
fi

attempt=$3
task=$4
exp_name=$5
repo_exp=$6
assets=$7
seconds=$8

stage="$(dirname "$root")/smash-tc417-$attempt"

if [ "$mode" = "cleanup" ]; then
    rm -rf -- "$stage"
    exit 0
fi

if [ "$mode" = "check_stage" ]; then
    [ -d "$stage/outputs/$exp_name/tasks/$task" ] && printf 'STAGE_OK\n'
    exit 0
fi

if [ "$mode" = "copy_m0" ]; then
    dest_dir=$9
    src_m0="$stage/outputs/$exp_name/tasks/$task/m0"
    if [ -d "$src_m0" ]; then
        mkdir -p "$dest_dir"
        cp -r "$src_m0/." "$dest_dir/"
    fi
    exit 0
fi

if [ "$mode" = "run" ]; then
    mkdir -m 700 "$stage"
    task_dir="$stage/data/tasks/$task"
    mkdir -p "$task_dir" "$stage/data/base_dbs" "$stage/data/api_docs" "$stage/outputs" \
        "$stage/run/user" "$stage/run/wheels" "$stage/grade/user"
    cp -r "$root/bench/data/tasks/$task/dbs" "$task_dir/"
    cp "$root/bench/data/tasks/$task/specs.json" "$task_dir/"
    cp "$root/bench/data/version.txt" "$stage/data/"
    mkdir "$stage/data/datasets"
    cp "$root/bench/data/datasets/train.txt" "$stage/data/datasets/"
    cp "$root/bench/data/datasets/dev.txt" "$stage/data/datasets/"
    cp "$root/bench/data/datasets/test_normal.txt" "$stage/data/datasets/"
    cp "$root/bench/data/datasets/test_challenge.txt" "$stage/data/datasets/"
    cp "$repo_exp/sandbox_worker.py" "$stage/run/"
    cp "$repo_exp/sandbox_worker.py" "$stage/grade/"
    cp "$repo_exp/../appworld-stage1/m0.py" "$stage/run/"
    cp "$repo_exp/../appworld-stage1/vendor_official/instructions.txt" "$stage/run/instructions.txt"
    for wheel in "$assets"/[jJ]inja2-*.whl "$assets"/[mM]arkup[sS]afe-*.whl; do
        [ -f "$wheel" ] && python3 -m zipfile -e "$wheel" "$stage/run/wheels"
    done
    chown 65534:65534 "$stage/outputs" "$stage/run/user" "$stage/grade/user"
fi

if [ "$mode" = "run" ] || [ "$mode" = "grade" ]; then
    exec timeout -k 5 "$seconds" unshare --net --mount --propagation private --pid -f \
        sh "$0" "inner-$mode" "$root" "$attempt" "$task" "$exp_name" "$repo_exp" "$assets" "$seconds"
fi

bind_ro() {
    mount --bind "$1" "$2"
    mount -o remount,bind,ro "$2"
}

bind_ro "$root" "$root"
mount --bind /dev/null "$root/dev/null"
mount --bind /dev/urandom "$root/dev/urandom"
mount -t tmpfs -o nosuid,nodev,mode=1777 tmpfs "$root/tmp"
mkdir "$root/tmp/appworld"

case "$mode" in
    inner-run)
        bind_ro "$root/bench/data/base_dbs" "$stage/data/base_dbs"
        bind_ro "$root/bench/data/api_docs" "$stage/data/api_docs"
        mount --rbind "$stage/data" "$root/bench/data"
        mount -o remount,bind,ro "$root/bench/data"
        [ -e "$root/bench/data-0.2.0.bundle" ] && bind_ro /dev/null "$root/bench/data-0.2.0.bundle"
        mount -t tmpfs -o nosuid,nodev,mode=0755 tmpfs "$root/bench/experiments"
        mkdir "$root/bench/experiments/outputs"
        mount --bind "$stage/outputs" "$root/bench/experiments/outputs"
        operation=run
        ;;
    inner-grade)
        if [ -n "$(find "$stage/outputs" ! -type f ! -type d -print -quit)" ]; then
            exit 1
        fi
        bind_ro "$stage/outputs" "$root/bench/experiments/outputs"
        operation=grade
        ;;
    *)
        exit 2
        ;;
esac

mount --bind "$stage/$operation" "$root/tmp/appworld"
cd "$root/bench"
exec chroot "$root" /usr/bin/env -i PATH=/usr/bin:/bin LANG=C.UTF-8 \
    HOME=/tmp/appworld/user TMPDIR=/tmp/appworld/user APPWORLD_ROOT=/bench \
    APPWORLD_CACHE=/tmp/appworld/user/cache IPYTHONDIR=/tmp/appworld/user/ipython \
    PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/tmp/appworld:/tmp/appworld/wheels \
    /usr/bin/setpriv --reuid=65534 --regid=65534 --clear-groups --no-new-privs \
    /bench/venv/bin/python -u /tmp/appworld/sandbox_worker.py "$operation" "$task" "$exp_name"
