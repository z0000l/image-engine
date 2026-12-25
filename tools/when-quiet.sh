#!/bin/bash
# when-quiet.sh <command...>: run a model job only when no other model is loaded.
# Jobs started through this script queue on one lock, in the order they started to wait; inside the lock it also
# waits until no other python holds 3 GB or more (gen.py, ComfyUI, someone else's test).
# 24 GB of memory hold one model at a time.
# The lock is the one engine/worker.py takes itself (flock on the same file; AIGC_MODEL_LOCK moves it). The command
# runs under this lock, so it is told with AIGC_MODEL_LOCK_HELD=<pid of the command>: a worker started here then
# neither takes the lock again (it would wait for this script for ever) nor releases it.
lock=${AIGC_MODEL_LOCK:-/tmp/aigc-model.lock}
[ $# -gt 0 ] || { echo "usage: $0 <command...>" >&2; exit 2; }
marker="$lock.wanted"
# The order: each waiter has a ticket <lock>.queue/<number> holding its pid and process start time, and only the
# oldest live one goes on to lockf. ln makes a ticket in one step and fails when the number is taken. Workers and
# older copies of this script know nothing of tickets and compete for the lock itself as before.
queue="$lock.queue"

# " <start time>" of a live process, nothing for a dead one or a zombie (the start time tells a reused pid apart).
stamp() { LC_ALL=C TZ=UTC0 ps -o stat= -o lstart= -p "$1" 2>/dev/null | awk '$1 !~ /^Z/ { $1 = ""; print }'; }

# The oldest ticket of a live process; dead ones met on the way are removed.
oldest() {
  local t line pid
  for t in "$queue"/[0-9]*; do
    read -r line 2>/dev/null < "$t" || continue
    pid=${line%% *}
    [ "$line" = "$pid$(stamp "$pid")" ] && { echo "$t"; return; }
    rm -f "$t"
  done
}

# Sets ticket, or leaves it empty when the queue cannot be written (then this caller just competes for the lock).
take() {
  local last failed=0
  ticket=
  while [ "$failed" -lt 5 ]; do
    mkdir -p "$queue" 2>/dev/null
    { echo "$mine" > "$queue/.new.$me"; } 2>/dev/null || { failed=$((failed + 1)); continue; }
    for last in "$queue"/[0-9]*; do :; done   # zero-padded, so the last name is the highest number
    last=${last##*/}
    [ "$last" = '[0-9]*' ] && last=0
    last=$queue/$(printf %08d $((10#$last + 1)))
    ln "$queue/.new.$me" "$last" 2>/dev/null && { ticket=$last; break; }
    [ -e "$last" ] || failed=$((failed + 1))
  done
  rm -f "$queue/.new.$me"
}

# Gives up the ticket. A marker naming this caller goes to the next in line, so it never goes missing while somebody
# waits; with nobody left it is removed.
leave() {
  local line next f
  [ -n "$ticket" ] && read -r line 2>/dev/null < "$ticket" && [ "$line" = "$mine" ] && rm -f "$ticket"
  rm -f "$queue/.new.$me"
  next=$(oldest)
  if [ "$(cat "$marker" 2>/dev/null)" = "$me" ]; then
    if [ -n "$next" ] && read -r line 2>/dev/null < "$next"; then
      echo "${line%% *}" > "$marker"
    else
      rm -f "$marker"
    fi
  fi
  for f in "$queue"/.new.*; do
    [ -e "$f" ] && ! kill -0 "${f##*.}" 2>/dev/null && rm -f "$f"
  done
  rmdir "$queue" 2>/dev/null
}

if [ -z "$WHEN_QUIET_LOCKED" ]; then
  export WHEN_QUIET_LOCKED=1
  me=$$
  toucher=
  ticket=
  started=$(stamp "$me")
  mine="$me$started"
  stop_waiting() {
    [ -n "$toucher" ] && kill "$toucher" 2>/dev/null
    leave
  }
  trap stop_waiting EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  # Wait for our turn. Without a start time (ps not allowed) there is no telling who is alive, so no queue.
  [ -n "$started" ] && take
  while [ -n "$ticket" ]; do
    read -r line 2>/dev/null < "$ticket" && [ "$line" = "$mine" ] || { take; continue; }
    [ "$(oldest)" = "$ticket" ] && break
    sleep 1
  done
  # lockf blocks until it has the lock, so while it waits a small loop keeps <lock>.wanted fresh (this script's pid,
  # touched every second): an idle engine worker that holds the lock sees it and lets go (engine-protocol.md, Model lock).
  ( while kill -0 "$me" 2>/dev/null; do echo "$me" > "$marker"; sleep 1; done ) >/dev/null 2>&1 &
  toucher=$!
  # The command below gets the lock first, then stops the loop and gives up the ticket, so the next in line moves up.
  WHEN_QUIET_TOUCHER=$toucher WHEN_QUIET_MARKER_PID=$me WHEN_QUIET_TICKET=$ticket WHEN_QUIET_MINE=$mine \
    lockf "$lock" "$0" "$@"
  exit $?
fi
if [ -n "$WHEN_QUIET_TOUCHER" ]; then
  kill "$WHEN_QUIET_TOUCHER" 2>/dev/null
  me=$WHEN_QUIET_MARKER_PID ticket=$WHEN_QUIET_TICKET mine=$WHEN_QUIET_MINE
  leave
  unset WHEN_QUIET_TOUCHER WHEN_QUIET_MARKER_PID WHEN_QUIET_TICKET WHEN_QUIET_MINE
fi
export AIGC_MODEL_LOCK_HELD=$$
while true; do
  busy=$(top -l 1 -o mem -n 12 -stats pid,command,mem | awk '$2 ~ /^[Pp]ython/ && $3 ~ /G/ { v=$3; sub(/G.*/, "", v); if (v+0 >= 3) print $1 }')
  [ -z "$busy" ] && break
  echo "waiting for python $busy $(date +%H:%M:%S)"
  sleep 20
done
exec "$@"
