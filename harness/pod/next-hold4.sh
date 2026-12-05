# Run on the pod 2026-12-04: after the 2-trial full-clock queue and its watchdog finish, run trials t3 and t4
# under a new watchdog (pass.sh skips finished trials).
while pgrep -f "^bash /usr/local/lib/rsi/pod/watchdog.sh" >/dev/null; do sleep 30; done
exec bash /usr/local/lib/rsi/pod/watchdog.sh haiku env RSI_TRIALS=4 bash /usr/local/lib/rsi/pod/pass.sh haiku hold
