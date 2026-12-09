#!/bin/bash
# Dampier Nitro++ Phoenix — Daily runner.
# 1. Fetch Yahoo data for 14 macros + SQQQ + VIX
# 2. Fetch VectorVest data (QQQ, TQQQ OHLC + timing table)
# 3. Sync 6 shared files from the sibling Nitro project (Nitro = source of truth)
# 4. Freshness check (aborts run if any file stale)
# 5. Generate today's signal (replays engine + previews tomorrow's open)
# 6. Commit & push data files
# Logs to logs/daily-YYYY-MM-DD_HHMMSS.log, emails heartbeat or failure.

set -eo pipefail

# Load credentials: VECTORVEST_EMAIL/PASSWORD, GOOGLE_EMAIL/APP_PASSWORD,
# STOCKS_DIR, GIT_TOKEN, PHOENIX_SMS_NUMBERS (optional).
source "$HOME/.bash_profile"

# Retry policy (added 2026-12-02): VectorVest StockViewer often hasn't posted the
# day's bar by 15:06, so fetch + freshness + signal (steps 1-5) are retried every
# RETRY_MINS minutes, up to MAX_ATTEMPTS attempts in total, before the run fails.
# 2026-12-03: raised 10→18 (~15:06–19:30); StockViewer posted at ~18:40 on 12/02.
MAX_ATTEMPTS="${PHOENIX_MAX_ATTEMPTS:-18}"
RETRY_MINS="${PHOENIX_RETRY_MINS:-15}"
# Watchdog must outlast every wait between attempts plus ~5 min per attempt (+30 slack).
WATCHDOG_MINS=$(( (MAX_ATTEMPTS - 1) * RETRY_MINS + MAX_ATTEMPTS * 5 + 30 ))

# Reliability guard (see ~/stocks/job_guard.sh): force a full wake, stay awake,
# wait for a working network, watchdog (sized for the retries), iMessage alerts.
if [ -f "$HOME/stocks/job_guard.sh" ]; then
    source "$HOME/stocks/job_guard.sh"
    job_guard_start "Phoenix" "$WATCHDOG_MINS" || exit 1
else
    echo "WARN: ~/stocks/job_guard.sh missing — running without wake/network/watchdog guard" >&2
    imessage_alert() { :; }
fi

PROJECT_SUBDIR="${PHOENIX_PROJECT_SUBDIR:-NitroPhoenix}"
NITRO_SUBDIR="${PHOENIX_NITRO_SUBDIR:-Nitro}"

if [ -z "$STOCKS_DIR" ]; then
    echo "ERROR: STOCKS_DIR is not set. Add 'export STOCKS_DIR=...' to ~/.bash_profile." >&2
    exit 1
fi

ROOT_DIR="$STOCKS_DIR/$PROJECT_SUBDIR"
if [ ! -d "$ROOT_DIR" ]; then
    echo "ERROR: project directory does not exist: $ROOT_DIR" >&2
    exit 1
fi

# Sibling Nitro project — source of truth for the 6 shared history files.
NITRO_DIR="$STOCKS_DIR/$NITRO_SUBDIR"

cd "$ROOT_DIR"

# Sanity check: Backtester/phoenix.py must exist (imported by phoenix_daily_signal.py)
if [ ! -f "$ROOT_DIR/Backtester/phoenix.py" ]; then
    echo "ERROR: Backtester/phoenix.py not found at $ROOT_DIR/Backtester/" >&2
    exit 1
fi

# Prefer the project venv if present; fall back to system python3.
if [ -x "$ROOT_DIR/.venv/bin/python3" ]; then
    PY="$ROOT_DIR/.venv/bin/python3"
else
    PY="$(command -v python3)"
fi

LOG_DIR="$ROOT_DIR/logs"
mkdir -p "$LOG_DIR"
TS="$(date '+%Y-%m-%d_%H%M%S')"
LOG_FILE="$LOG_DIR/daily-${TS}.log"

# ── Email alert helper ────────────────────────────────────────────────────────
# Recipients for the "started" and "FAILED" emails (2026-12-09: Mike + Dan).
# The success heartbeat still goes to GOOGLE_EMAIL only; the signal report itself
# goes to PHOENIX_TO_EMAIL from phoenix_daily_signal.py.
PHOENIX_ALERT_TO_EMAIL="${PHOENIX_ALERT_TO_EMAIL:-dampiermike@gmail.com,ddampier777@gmail.com}"

# send_alert SUBJECT BODY_FILE [COMMA,SEPARATED,RECIPIENTS]  (default: GOOGLE_EMAIL)
send_alert() {
    local subject="$1"
    local body_file="$2"
    local to="${3:-$GOOGLE_EMAIL}"
    "$PY" -c '
import os, sys, smtplib
from email.mime.text import MIMEText
user = os.environ.get("GOOGLE_EMAIL", "")
pw   = os.environ.get("GOOGLE_APP_PASSWORD", "")
if not (user and pw):
    print("send_alert: GOOGLE_EMAIL/GOOGLE_APP_PASSWORD not set — skipping", file=sys.stderr)
    sys.exit(0)
subject = sys.argv[1]
with open(sys.argv[2], "r") as f:
    body = f.read()
to = [a.strip() for a in (sys.argv[3] or user).split(",") if a.strip()]
msg = MIMEText(body)
msg["Subject"] = subject
msg["From"]    = user
msg["To"]      = ", ".join(to)
try:
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=60) as s:
        s.login(user, pw)
        s.sendmail(user, to, msg.as_string())
    print(f"alert sent to {to}: {subject}")
except Exception as e:
    print(f"alert email failed: {e}", file=sys.stderr)
' "$subject" "$body_file" "$to"
}

# ── Git publish helper ────────────────────────────────────────────────────────
git_publish() {
    if [ -z "$GIT_TOKEN" ];    then echo "WARN: GIT_TOKEN not set — skipping git push";   return 1; fi
    if [ -z "$GOOGLE_EMAIL" ]; then echo "WARN: GOOGLE_EMAIL not set — skipping git push"; return 1; fi

    git add data/csv/daily data/csv/history || return 1
    if git diff --cached --quiet; then
        echo "No data changes to commit."
        return 0
    fi
    git -c user.email="$GOOGLE_EMAIL" -c user.name="$GOOGLE_EMAIL" \
        commit -m "Daily data update — $(date '+%Y-%m-%d')" || return 1

    local encoded_user="${GOOGLE_EMAIL//@/%40}"
    local push_url="https://${encoded_user}:${GIT_TOKEN}@github.com/dampiermike/NitroPhoenix.git"
    git -c credential.helper= push "$push_url" HEAD:main || return 1
    echo "Pushed to origin/main."
}

# ── Nitro shared-file sync helper ─────────────────────────────────────────────
# Six history files also live in the sibling Nitro project. Nitro runs its own
# daily fetch and is the source of truth for them, so after our own fetch steps
# we overwrite our copies with Nitro's (whenever Nitro has the file).
NITRO_SHARED_FILES=(
    qqq-from-vv.csv
    sqqq-from-yahoo.csv
    synthetic-tqqq-ohlc-1999-2010.csv
    tqqq-from-vv.csv
    vectorvest-views-w3place-precision.csv
    vix-from-yahoo.csv
)

sync_from_nitro() {
    local src_dir="$NITRO_DIR/data/csv/history"
    local dst_dir="$ROOT_DIR/data/csv/history"
    if [ ! -d "$src_dir" ]; then
        echo "WARN: Nitro history dir not found ($src_dir) — skipping sync."
        return 0
    fi
    mkdir -p "$dst_dir"
    local copied=0 missing=0
    for f in "${NITRO_SHARED_FILES[@]}"; do
        if [ -f "$src_dir/$f" ]; then
            if cp -p "$src_dir/$f" "$dst_dir/$f"; then
                echo "  copied  $f"
                copied=$((copied + 1))
            else
                echo "  WARN: failed to copy $f"
            fi
        else
            echo "  skip    $f (not present in Nitro — keeping existing copy)"
            missing=$((missing + 1))
        fi
    done
    echo "Nitro sync: $copied copied, $missing not present in Nitro."
}

# ── Failure trap ──────────────────────────────────────────────────────────────
on_failure() {
    local rc=$?
    local alert_body="/tmp/${PROJECT_SUBDIR}_fail_$$.txt"
    {
        echo "Phoenix daily run FAILED"
        echo "Exit code: $rc"
        echo "Timestamp: $(date)"
        echo "Log file:  $LOG_FILE"
        echo ""
        echo "─── Last 50 log lines ───"
        tail -n 50 "$LOG_FILE" 2>/dev/null || echo "(no log available)"
    } > "$alert_body"
    imessage_alert "❌ Phoenix daily FAILED (rc=$rc) — check logs"
    send_alert "❌ Phoenix daily FAILED (rc=$rc)" "$alert_body" "$PHOENIX_ALERT_TO_EMAIL"
    rm -f "$alert_body"
    exit $rc
}
trap on_failure ERR

# ── Start notice ──────────────────────────────────────────────────────────────
start_body="/tmp/${PROJECT_SUBDIR}_start_$$.txt"
{
    echo "Phoenix daily run started."
    echo "Started:  $(date)"
    echo "Retries:  up to $MAX_ATTEMPTS attempts, ${RETRY_MINS} min apart"
    echo "          (last attempt starts around $(date -v+"$(( (MAX_ATTEMPTS - 1) * RETRY_MINS ))"M '+%H:%M %Z'))"
    echo "Log file: $LOG_FILE"
    echo ""
    echo "You will get the signal email when it finishes, or a FAILED email if it gives up."
} > "$start_body"
send_alert "▶️ Phoenix daily started — $(date '+%a %m/%d %H:%M')" "$start_body" "$PHOENIX_ALERT_TO_EMAIL" || true
rm -f "$start_body"

# ── Pipeline ──────────────────────────────────────────────────────────────────
{
    echo "=========================================="
    echo "  Phoenix Daily Run — $(date '+%Y-%m-%d %H:%M:%S')"
    echo "  python: $PY"
    echo "  root:   $ROOT_DIR"
    echo "  retry:  up to $MAX_ATTEMPTS attempts, ${RETRY_MINS} min apart (watchdog ${WATCHDOG_MINS} min)"
    echo "=========================================="

    # Steps 1-5 as one attempt. Every step is checked explicitly with `|| return`
    # (set -e does not apply inside a function whose status is being tested).
    # Re-running is safe: fetches are idempotent, and phoenix_daily_signal.py only
    # emails/texts at the very end, after everything else has succeeded.
    run_attempt() {
        echo
        echo "── Step 1/6: Yahoo daily fetch (14 macros + SQQQ + VIX) ──"
        "$PY" fetch_yahoo_daily.py || return 11

        echo
        echo "── Step 1b: Backfill ^IRX/^TNX/^VIX9D gap (2026-06-15..17) ──"
        # Idempotent: only adds target dates absent from history, never overwrites.
        # No-ops permanently once Yahoo backfills these index symbols. Must not
        # abort the run, so failures are downgraded to a warning.
        "$PY" backfill_index_gap.py || echo "WARN: index gap backfill failed (continuing)"

        echo
        echo "── Step 2/6: VectorVest daily fetch (QQQ, TQQQ, timing) ──"
        "$PY" fetch_vv_daily.py || return 12

        echo
        echo "── Step 3/6: Sync from Nitro — DISABLED 2026-11-30 (Nitro job cancelled) ──"
        # Nitro no longer runs daily, so its copies go stale and would overwrite the
        # fresh rows Phoenix fetched itself in steps 1-2. Phoenix is now self-sufficient.
        # sync_from_nitro

        echo
        echo "── Step 4/6: Freshness check (fails the attempt if any file stale) ──"
        "$PY" validate_freshness.py || return 14

        echo
        echo "── Step 5/6: Phoenix daily signal ──"
        "$PY" phoenix_daily_signal.py || return 15
    }

    attempt=1
    while :; do
        echo
        echo "################ Attempt $attempt/$MAX_ATTEMPTS — $(date '+%H:%M:%S') ################"
        set +e
        run_attempt
        rc=$?
        set -e
        if [ "$rc" -eq 0 ]; then
            echo "Attempt $attempt/$MAX_ATTEMPTS succeeded."
            break
        fi
        echo "Attempt $attempt/$MAX_ATTEMPTS failed (rc=$rc)."
        if [ "$attempt" -ge "$MAX_ATTEMPTS" ]; then
            echo "ERROR: giving up after $MAX_ATTEMPTS attempts."
            exit "$rc"
        fi
        echo "Retrying in ${RETRY_MINS} min (at $(date -v+"${RETRY_MINS}"M '+%H:%M'))..."
        sleep $(( RETRY_MINS * 60 ))
        if declare -f job_wait_for_network >/dev/null; then
            job_wait_for_network || echo "WARN: network check failed — trying anyway"
        fi
        attempt=$((attempt + 1))
    done

    echo
    echo "── Step 6/6: Commit & push data ──"
    git_publish || echo "WARN: git commit/push failed (continuing)"

    echo
    echo "=========================================="
    echo "  Done — $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=========================================="
} 2>&1 | tee "$LOG_FILE"

# ── Heartbeat on success ──────────────────────────────────────────────────────
alert_body="/tmp/${PROJECT_SUBDIR}_ok_$$.txt"
{
    echo "Phoenix daily run completed successfully."
    echo "Timestamp: $(date)"
    echo "Log file:  $LOG_FILE"
    echo ""
    echo "─── Last 40 log lines ───"
    tail -n 40 "$LOG_FILE"
} > "$alert_body"
send_alert "✅ Phoenix daily OK" "$alert_body"
rm -f "$alert_body"
