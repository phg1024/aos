#!/bin/bash
# The node check before each piece of work on the card. Usage: AOS_LEFTOVER_PATTERN=<text> health.sh
# Passes when nvidia-smi works; Ray gave this job exactly one card, by UUID; that card's name contains
# $AOS_GPU_NAME (spaces in the card's name match underscores); its driver is $AOS_EXPECT_DRIVER; no
# compute process is on it; and no process whose command line contains AOS_LEFTOVER_PATTERN survives
# from an earlier run. The pattern comes in the environment so that this script's own command line,
# and its subshells', cannot match it. CUDA_VISIBLE_DEVICES is Ray's: it is read, never set.
# Prints what it found as key=value lines. Exit status: 0 healthy, 1 not, 2 usage.
set -u
: "${AOS_LEFTOVER_PATTERN:?}" "${AOS_GPU_NAME:?}" "${AOS_EXPECT_DRIVER:?}"
fail() { echo "health=fail reason=$*"; exit 1; }

card=${CUDA_VISIBLE_DEVICES-}
[[ -n $card ]] || fail "CUDA_VISIBLE_DEVICES is unset or empty: Ray gave this job no card"
[[ $card == GPU-* && $card != *,* ]] || fail "CUDA_VISIBLE_DEVICES is $card, want one card's UUID"
row=$(nvidia-smi --id="$card" --query-gpu=uuid,name,driver_version --format=csv,noheader 2>&1) ||
  fail "nvidia-smi: $row"
[[ $(printf '%s\n' "$row" | wc -l) -eq 1 ]] || fail "nvidia-smi listed more than one card: $row"
IFS=, read -r uuid name driver <<< "$row"
name=${name# } driver=${driver# }
echo "card=$uuid"
echo "name=${name// /_}"
echo "driver=$driver"
[[ ${name// /_} == *"$AOS_GPU_NAME"* ]] || fail "the card is $name, want $AOS_GPU_NAME"
[[ $driver == "$AOS_EXPECT_DRIVER" ]] || fail "driver $driver, want $AOS_EXPECT_DRIVER"
apps=$(nvidia-smi --id="$card" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>&1) ||
  fail "nvidia-smi compute apps: $apps"
[[ -z $apps ]] || fail "compute processes on the card: ${apps//$'\n'/; }"
left=$(pgrep -f -- "$AOS_LEFTOVER_PATTERN" | tr '\n' ' ')
[[ -z $left ]] || fail "processes from an earlier run survive: $left"
echo "health=ok"
