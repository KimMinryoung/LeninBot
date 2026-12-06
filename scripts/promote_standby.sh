#!/usr/bin/env bash
# Repoint this VM's services at the promoted standby — the second half of a
# failover. The first half runs ON the standby (Hetzner web console is enough):
#
#     sudo bash /opt/leninbot/scripts/standby_promote.sh
#
# then here:
#
#     bash scripts/promote_standby.sh --dry-run        # what would change
#     bash scripts/promote_standby.sh --after-promote  # do it
#
# Since 2026-12-06 this VM holds no key that opens a shell on the standby, so
# nothing here SSHes there; the standby's state is checked over the tailnet.
#
# SCOPE: this handles "the database is gone but this VM is fine" — a wedged or
# corrupted leninbot-pg, a bad volume, a botched migration. It does NOT handle
# "the whole VM is gone": everything that serves traffic (nginx, frontend, the
# APIs, neo4j, the embedding server) lives here, and the standby has 3.8 GB of
# RAM and none of it installed. See dev_docs/standby_operations.md.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STANDBY_HOST=100.124.58.85
STANDBY_PORT=5434
PRIMARY_CTR=leninbot-pg
PG_IMAGE=pgvector/pgvector:pg17
MAIN_ENV="$ROOT/.env"
FRONTEND_DIR=/home/grass/frontend
FRONTEND_ENV="$FRONTEND_DIR/.env"
SERVICES=(leninbot-api leninbot-telegram leninbot-a2a-api leninbot-email-api leninbot-roleplay novel-writer-api)

DRY_RUN=0
case "${1:-}" in
  --dry-run) DRY_RUN=1 ;;
  --after-promote) ;;
  *) echo "usage: $0 --dry-run | --after-promote   (먼저 standby에서 standby_promote.sh)" >&2; exit 2 ;;
esac

say()  { printf '%s\n' "$*"; }
step() { printf '\n==> %s\n' "$*"; }
run()  { if [[ $DRY_RUN -eq 1 ]]; then printf '   [dry-run] %s\n' "$*"; else eval "$@"; fi; }
die()  { printf 'ABORT: %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- preflight
step "사전 점검"
docker run --rm --network host "$PG_IMAGE" pg_isready -q -t 8 -h "$STANDBY_HOST" -p "$STANDBY_PORT" \
  || die "standby DB($STANDBY_HOST:$STANDBY_PORT)가 응답하지 않는다. tailnet과 standby를 먼저 확인할 것."
say "   standby DB 응답 OK"

# Whether the standby really took writes is printed by standby_promote.sh;
# reading pg_is_in_recovery() from here needs the DB password, which lives in
# the services' encrypted systemd credentials. So the operator confirms it.
if [[ $DRY_RUN -eq 0 ]]; then
  say "   standby에서 standby_promote.sh가 「승격 완료」를 출력했으면 PROMOTED 입력:"
  read -r answer
  [[ "$answer" == "PROMOTED" ]] || die "입력이 PROMOTED가 아니다. 아무것도 바꾸지 않았다."
fi

# ------------------------------------------------------------- old primary
# The old primary must never take a write again: stop it before anything
# points anywhere, so a service that still has the old address fails instead.
step "옛 primary 정지"
run "docker update --restart=no $PRIMARY_CTR >/dev/null 2>&1 || true"
run "docker stop $PRIMARY_CTR >/dev/null 2>&1 || true"

# ------------------------------------------------------------------ backup
step "설정 백업"
stamp="$(date +%Y%m%d-%H%M%S)"
run "cp -a '$MAIN_ENV' '$MAIN_ENV.bak-promote-$stamp'"
run "cp -a '$FRONTEND_ENV' '$FRONTEND_ENV.bak-promote-$stamp'"
say "   .bak-promote-$stamp 로 보관"

# ------------------------------------------------------------------ repoint
step "DB 주소를 standby로"
run "sed -i 's|^DB_HOST=.*|DB_HOST=$STANDBY_HOST|; s|^DB_PORT=.*|DB_PORT=$STANDBY_PORT|; s|^WRITER_DB_HOST=.*|WRITER_DB_HOST=$STANDBY_HOST|; s|^WRITER_DB_PORT=.*|WRITER_DB_PORT=$STANDBY_PORT|' '$MAIN_ENV'"
run "sed -i 's|^DB_HOST=.*|DB_HOST=$STANDBY_HOST|; s|^DB_PORT=.*|DB_PORT=$STANDBY_PORT|' '$FRONTEND_ENV'"

# The frontend's three containers (app, chat gateway, admin MCP) take .env at
# `docker run`, so they are recreated; deploy does that without a 502 window.
step "frontend 컨테이너 재생성"
run "'$FRONTEND_DIR/scripts/deploy' --restart --restart-chat --restart-mcp"

step "서비스 재시작"
for svc in "${SERVICES[@]}"; do
  run "sudo systemctl restart $svc"
done

# --------------------------------------------------------------- aftermath
step "확인"
if [[ $DRY_RUN -eq 0 ]]; then
  sleep 5
  say "   서비스 상태:"
  for svc in "${SERVICES[@]}"; do printf '     %-24s %s\n' "$svc" "$(systemctl is-active "$svc")"; done
  curl -s -o /dev/null -w "     cyber-lenin.com HTTP %{http_code}\n" --max-time 25 "https://cyber-lenin.com/?cb=$RANDOM" || true
fi

cat <<'AFTER'

════════════════════════════════════════════════════════════════════
승격 후 남은 일 — 자동으로 되지 않는다

1. 이제 스탠바이가 없다. 복제·백업 구성이 전부 옛 primary를 가리킨다:
   - 슬롯 standby_hel1, max_slot_wal_keep_size
   - 일일 백업 3종 (leninbot-pg 컨테이너명 하드코딩)
   - leninbot-replication-health.timer → 계속 실패 알림이 온다.
   - 옛 primary(leninbot-pg)는 멈추고 자동 재시작을 껐다. 켜지 말 것.
     새 구성을 세우기 전까지는 멈춰 둘 것:
       sudo systemctl stop leninbot-replication-health.timer

2. 새 스탠바이를 세우거나, 옛 primary를 고쳐 역방향 복제를 구성한다.
   옛 primary는 그냥 재기동해서는 복제에 합류하지 못한다 (타임라인 분기).
   pg_rewind 또는 새 base backup이 필요하다.

3. 워치독의 데드맨 스위치는 백업 잡이 안 돌면 곧 알림을 보낸다. 정상이다.

4. 롤백하려면 .bak-promote-* 파일을 되돌리고 서비스를 재시작한다.
   단 승격 후 스탠바이에 들어간 쓰기는 옛 primary에 없다.
════════════════════════════════════════════════════════════════════
AFTER
