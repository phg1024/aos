#!/bin/bash
# The Ray entrypoint for booktiles.py (Book's tiles of Part 2 on the high-quality reference). Run by Eval as one
# Ray job with the whole campaign GPU (one GPU, 8 CPUs, the campaign's entrypoint resources), after Ch 14's sizing,
# outside the quiet windows. Usage:
#   AOS_CH13_SCRATCH=<scratch> booktiles.sh OUT_DIR [booktiles.py's --cand/--bake/--diff/--gsplat/--views ...]
# It refuses to start in or near a quiet window (an hour's span), while a campaign round or driver runs, or if
# OUT_DIR exists. Like the pilot's sheet.sh, which Eval ran as job ch13-p2-visuals-n1.
set -u
S=${AOS_CH13_SCRATCH:?AOS_CH13_SCRATCH is the scratch directory}
C=$S/code PY=$S/envs/tet/bin/python3
out=${1:?the output directory}; shift
unset ANTHROPIC_API_KEY AOS_LLM_API_KEY OPENAI_API_KEY
wait=$($PY -I "$C/node/windows.py" --seconds 3600 2>/dev/null | tail -1)
[ "$wait" = 0 ] || { echo "booktiles: would cross a quiet window (wait $wait s); stop" >&2; exit 8; }
if systemctl --user list-units 'ch13-round-*' --state=active --no-legend 2>/dev/null | grep -q .; then
  echo "booktiles: a campaign round is running; stop" >&2; exit 7
fi
pgrep -u "$(id -u)" -f 'campaign/campaign\.sh' > /dev/null && { echo "booktiles: a campaign driver is running; stop" >&2; exit 7; }
[ -e "$out" ] && { echo "booktiles: $out exists; stop" >&2; exit 7; }
echo "booktiles: start $(date '+%F %T %Z') commit $(cat "$C/COMMIT") card ${CUDA_VISIBLE_DEVICES:-}"
t0=$(date +%s)
"$PY" -I "$C/hqref/booktiles.py" --scratch "$S" --out "$out" "$@"
rc=$?
echo "booktiles: exit $rc end $(date '+%F %T %Z') wall $(( $(date +%s) - t0 )) s"
exit $rc
