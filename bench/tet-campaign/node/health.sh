#!/bin/bash
# The node check before each piece of work on the card. Usage: AOS_CH13_RUNS=<runs dir> health.sh
# Passes when nvidia-smi works; Ray gave this job exactly one card, by UUID; that card's name contains
# $AOS_GPU_NAME (spaces in the card's name match underscores); its driver is $AOS_EXPECT_DRIVER; no
# compute process is on it; and nothing from an earlier run survives. Our work runs in process groups
# whose ids the jobs record in <runs>/<run>/fit.pgid while they run, with AOS_CH13_RUN in their
# environment. A leftover is a live member of a recorded group, or any process of this user with that
# variable in its environment. Where /proc shows a recorded group's member without the variable, the
# group id was reused by something else, which is not ours. Command lines are never matched, so a
# `tail -f` of a run's log is not a leftover. An active ch13-round-* scope (a campaign round's) is one too.
# The caller's own run is not a leftover: health.sh also runs inside a job's group (job.sh's run_in_group,
# then preflight_rounds.py, the scripted model and campaign.sh), with that job's AOS_CH13_RUN. A process
# with the caller's own AOS_CH13_RUN and in the caller's session is the caller's run, and so is a recorded
# group that is the caller's own process group; one with another run's marker, or in another session (a
# setsid), or in another recorded group, is still a leftover.
# CUDA_VISIBLE_DEVICES is Ray's: it is read, never set.
# Prints what it found as key=value lines. Exit status: 0 healthy, 1 not, 2 usage.
set -u
: "${AOS_CH13_RUNS:?}" "${AOS_GPU_NAME:?}" "${AOS_EXPECT_DRIVER:?}"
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
marked() { { tr '\0' '\n' < "/proc/$1/environ"; } 2>/dev/null | grep -q '^AOS_CH13_RUN='; }
marker() { { tr '\0' '\n' < "/proc/$1/environ"; } 2>/dev/null | sed -n 's/^AOS_CH13_RUN=//p' | head -1; }
self_run=${AOS_CH13_RUN-}
self_pgid=$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ')
self_sid=$(ps -o sid= -p $$ 2>/dev/null | tr -d ' ')
session() { ps -o sid= -p "$1" 2>/dev/null | tr -d ' '; }
ours() { [[ -n $self_run && -n $self_sid && $(marker "$1") == "$self_run" && $(session "$1") == "$self_sid" ]]; }
# A zombie holds nothing (no memory, no card) and only waits for its parent to reap it.
running() { local state; state=$(ps -o stat= -p "$1" 2>/dev/null); [[ -n $state && $state != Z* ]]; }
left=
for file in "$AOS_CH13_RUNS"/*/fit.pgid; do
  [[ -r $file ]] || continue
  pgid=$(< "$file")
  [[ $pgid =~ ^[0-9]+$ ]] || continue
  [[ $pgid == "$self_pgid" ]] && continue
  for pid in $(pgrep -g "$pgid" 2>/dev/null); do
    running "$pid" || continue
    ours "$pid" && continue
    if [[ ! -d /proc/$pid ]] || marked "$pid"; then left="$left $pid(${file%/fit.pgid})"; fi
  done
done
for dir in /proc/[0-9]*; do
  [[ -O $dir ]] || continue
  pid=${dir#/proc/}
  marked "$pid" && running "$pid" && ! ours "$pid" && [[ $left != *" $pid("* ]] && left="$left $pid"
done
[[ -z $left ]] || fail "processes from an earlier run survive:$left"
# A campaign round runs in a systemd scope of its own (campaign.sh); one still active outlived its round,
# whatever its processes did to their group or environment.
if command -v systemctl > /dev/null; then
  units=$(systemctl --user list-units --no-legend --plain --state=active 'ch13-round-*' 2>/dev/null | awk '{print $1}')
  [[ -z $units ]] || fail "round scopes still active: ${units//$'\n'/ }"
fi
echo "health=ok"
