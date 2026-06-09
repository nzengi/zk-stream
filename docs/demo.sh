#!/usr/bin/env bash
# Real run captured for the README GIF (docs/demo.gif) — nothing is faked;
# both invocations execute under the same enforced 256 MB cgroup, swap off.
#
# Regenerate the GIF:
#   cargo +nightly build --release
#   asciinema rec --overwrite -c "bash docs/demo.sh" /tmp/zk.cast
#   agg --theme github-dark --cols 112 --rows 18 --idle-time-limit 1 \
#       --speed 1.5 --last-frame-duration 3 /tmp/zk.cast docs/demo.gif
set +e
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)" || exit 1
BIN=./target/release/zk-stream
CG="systemd-run --user --scope -q -p MemoryMax=256M -p MemorySwapMax=0 --"
p() { printf '%s\n' "$*"; }

sleep 0.7
p "# zk-stream: a STARK whose trace does not fit in the RAM budget."
p "# Fibonacci, 2^20 rows, under an enforced 256 MB cgroup (swap off)."
p ""
sleep 1.1

p "\$ # 1) in-core prover — holds trace + LDE + Merkle trees in RAM:"
sleep 0.4
p "\$ systemd-run -p MemoryMax=256M -p MemorySwapMax=0 -- zk-stream starkin 20"
sleep 0.5
# background it and reap with `wait $! 2>/dev/null`: the shell's own "Killed"
# job notice is emitted by wait, so redirecting wait's stderr swallows it and
# we print our own clean line from the exit code
$CG "$BIN" starkin 20 >/dev/null 2>&1 &
wait $! 2>/dev/null
rc=$?
sleep 0.3
[ $rc -eq 137 ] && p "  ✗  Killed — out of memory (needs ~1.8 GB; the cap is 256 MB)."
p ""
sleep 1.3

p "\$ # 2) out-of-core prover — same statement, streamed to NVMe:"
sleep 0.4
p "\$ systemd-run -p MemoryMax=256M -p MemorySwapMax=0 -- zk-stream stark 20"
sleep 0.5
$CG "$BIN" stark 20
sleep 0.5
p ""
p "# Same proof, verified — in tens of MB. RAM is a dial, not a wall."
sleep 1.8
