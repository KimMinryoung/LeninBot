# 스탠바이 운영

`leninbot-standby`(Hetzner hel1, tailnet `100.124.58.85`)에서 도는 물리 스트리밍 레플리카를 **어떻게 쓰는가**에 대한 문서. DB 구성·백업과 접속 경계는 [db_migration_plan.md](db_migration_plan.md)에 있다.

## 구성

| 항목 | 값 |
|---|---|
| 호스트 | `ubuntu-4gb-hel1-2`, 2 vCPU / 3.8 GB / 38 GB |
| 접속 | `ssh root@100.124.58.85` (tailnet 전용, 공인 인바운드 0) |
| 컨테이너 | `leninbot-pg-standby` (primary와 **동일 이미지 digest**, PG 17.12, 2026-12-23 패치) |
| compose | `/root/pgstandby/docker-compose.yml` |
| 볼륨 | `leninbot_standby_pg_data` |
| passfile | `/root/pgstandby/pgpass` (0600, uid 999) |
| 슬롯 | primary의 `standby_hel1` |
| 퍼블리시 포트 | `100.124.58.85:5434` (tailnet 전용) |

```bash
# 조회는 항상 이 형태
ssh root@100.124.58.85 'docker exec leninbot-pg-standby psql -U postgres -d leninbot -c "..."'
```

## 할 수 있는 일

### 1. 하드웨어·호스트 장애 시 서비스 복구 (주 목적)

RPO는 사실상 0이다. 절차는 아래 "승격 런북".

### 2. 무거운 읽기 쿼리 오프로드

`hot_standby=on`이라 읽기 전용 질의가 된다. 통계 집계, 대량 export, 조사성 스캔을 프로덕션 I/O를 건드리지 않고 돌릴 수 있다.

```bash
ssh root@100.124.58.85 'docker exec -i leninbot-pg-standby psql -U postgres -d leninbot -At' <<'SQL'
SELECT count(*) FROM tool_audit_log WHERE created_at > now() - interval '30 days';
SQL
```

**단, 오래 걸리는 쿼리는 복제와 충돌한다.** WAL 재생이 그 쿼리가 읽는 행을 지우려 하면 Postgres가 둘 중 하나를 선택한다 — 기본값(`max_standby_streaming_delay=30s`)에서는 30초까지 재생을 미루고, 그래도 안 되면 **쿼리를 취소한다**. 몇 분짜리 분석을 돌리려면 그 값을 늘려야 하고, 늘린 만큼 복제 지연이 커진다. 2 vCPU / 3.8 GB라 애초에 무거운 분석에는 맞지 않는다.

### 3. 백업을 primary 대신 여기서 뜨기

2026-09-23부터 main/legacy/writer 일일 덤프는 여기서 뜬다(`leninbot-standby-{main,writer}-backup.timer`, `/opt/leninbot`). KG는 Neo4j가 main에만 있어 main에 남는다. 구성과 갱신 절차는 [db_migration_plan.md](db_migration_plan.md)의 "백업과 복구".

### 4. 조용한 손상 탐지

primary와 스탠바이의 행수·체크섬을 비교하면 논리적 이상을 잡을 수 있다. 물리 복제는 바이트 단위 사본이므로 **동일한 WAL 재생 시점의 일관된 snapshot을 비교해야 일치 여부를 판단할 수 있다. primary에 쓰기가 계속되거나 standby에 복제 지연이 있으면 서로 다른 시점의 행수 차이만으로 손상을 단정할 수 없다.**

```bash
# 양쪽에서 같은 질의를 돌려 비교
docker exec leninbot-pg psql -U postgres -d leninbot -tAc "SELECT count(*) FROM lenin_corpus;"
ssh root@100.124.58.85 'docker exec leninbot-pg-standby psql -U postgres -d leninbot -tAc "SELECT count(*) FROM lenin_corpus;"'
```

### 5. 복구 드릴 호스트

2026-09-23부터 매주 일요일 05:00 KST에 `leninbot-standby-restore-drill.timer`가 R2의 최신 덤프를 내려받아 일회용 컨테이너에 복원·검증한다. 3.8 GB RAM에 맞춰 4 GB 스왑(`vm.swappiness=10`)을 붙이고 `--jobs 1 --maintenance-work-mem 128MB`로 돌린다. 성공하면 watchdog `restore-drill`에 핑한다.

같은 유닛이 PG 드릴 다음에 `scripts/restore_kg_drill.py --from-r2 --max-age-days 2`로 KG도 검증한다(2026-10-10 추가). Neo4j는 main에만 있어서 KG 백업이 운영 밖에서 실제로 적재되는지 확인하는 곳은 여기뿐이다. R2의 최신 `kg-backup-*.tar.gz`를 받아 일회용 Neo4j(main과 같은 이미지 digest, `--memory 1600m`, `127.0.0.1` 임의 포트)에 `restore_kg.py --clear`로 넣고, 고유 키 기준 건수(entities·RELATES_TO·MENTIONS)와 라벨 분포·추가 속성 보유 노드 수·`RELATES_TO.episodes` NULL 수를 백업 JSON과 비교한다. 첫 실행은 14k 엔티티·39k 엣지에 약 40초, 피크 450 MB였다. 백업이 텍스트 전용이라 벡터 검색은 검증 범위 밖이다. PG 드릴은 백업 매니페스트와 테이블별 행 수도 대조한다([db_migration_plan.md](db_migration_plan.md)). 드릴 컨테이너는 익명 볼륨까지 지운다(`docker rm -f -v`). 디스크가 갑자기 줄면 `docker volume ls -qf dangling=true`부터 본다. 핑은 하나라서 PG 드릴이 실패하면 KG 드릴은 돌지 않는다 — 어느 쪽이 깨졌는지는 `journalctl -u leninbot-standby-restore-drill`로 본다.

## 할 수 없는 일 / 함정

- **쓰기 불가.** 읽기 전용이다. 스테이징으로 쓰려면 스탠바이 자체가 아니라 별도 사본을 떠야 한다.
- **논리적 실수를 막지 못한다.** `DROP TABLE`은 1초 뒤 스탠바이에도 반영된다. 그 방어는 일일 덤프와 (도입한다면) PITR의 몫이다.
- **같은 DC(hel1)다.** DC 단위 장애에는 primary와 함께 죽는다. 그 층은 R2 오프사이트가 담당한다.
- **승격은 되돌리기 어렵다.** 자세한 것은 아래 런북.
- **메인 VM이 통째로 죽으면 승격만으로 사이트가 살아나지 않는다.** 앱 계층이 전부 거기 있다. 아래 런북의 시나리오 B 참고.

## 승격 런북

> 콘솔로 급히 들어왔으면 요약판 [emergency_console.md](emergency_console.md)부터.

> 자동 failover는 없다. 이 규모에서 자동화는 스플릿브레인 위험만 늘린다.
>
> **승격은 최후 수단이다.** 재시작은 되돌릴 수 있고 승격은 되돌릴 수 없다. 아래 분류를 건너뛰고 바로 승격하지 말 것.

### 0. 어떤 알림이 왔나

| 텔레그램 | 의미 |
|---|---|
| 🔴 `cyber-lenin.com 응답 이상` (5분 내) | 사이트가 안 보인다. 원인은 아직 모름 |
| 🔴 `... 콘텐츠 이상 — DB 유래 링크 0개` | 응답은 오는데 DB에서 글이 안 나온다 |
| 🔴 `복제 상태 점검` 실패 (15분 주기) | DB 또는 스탠바이 문제 — **먼저 "복제가 끊겼을 때" 절로 갈 것.** 승격도 재시드도 아닌 경우가 대부분이다 |
| 🔴 `복제 상태 점검 무소식 N분` (1시간 내) | **메인 VM이 죽었다** — 데드맨 스위치 |

여러 알림이 **같은 시각에** 왔다면 개별 원인을 쫓지 말고 호스트 전체를 먼저 의심한다. 2026-08-10이 그랬다 — 사이트 응답 이상과 복제 실패가 같은 뿌리(메모리 고갈로 인한 호스트 정지)에서 나왔다. `scripts/diagnose-stall.sh` 참고.

### 1. 분류: VM이 살아 있나

```bash
ssh grass@100.122.248.77 'uptime'      # tailnet 경유
```

붙으면 **A**, 안 붙으면 **B**.

### 2. (A) 정말 DB 문제인지 먼저 확인

```bash
docker exec leninbot-pg psql -U postgres -c 'SELECT 1;'
```

**응답이 오면 DB 문제가 아니다. 승격하지 말 것.** 2026-08-01 장애가 그랬듯 방화벽·nginx·frontend 쪽일 가능성이 크다.

```bash
docker ps
systemctl status nginx
curl -sI -k -H "Host: cyber-lenin.com" https://127.0.0.1/    # origin 자체는 사나
```

origin이 200인데 밖에서 안 보이면 **Hetzner 방화벽**을 본다 (인바운드 80/443, Cloudflare 대역).

### 3. (A) DB가 응답 없으면 — 재시작이 먼저

```bash
docker logs --tail 50 leninbot-pg
docker restart leninbot-pg
```

컨테이너가 엉킨 정도면 여기서 끝난다. 되돌릴 수 있는 조치를 먼저 소진한다.

### 4. (A) 그래도 안 살아나면 — 승격 vs 복원

여기서 갈린다. **둘 다 정답일 수 있다.**

| | 승격 | 백업 복원 (`restore_db.py`) |
|---|---|---|
| 데이터 손실 | **0** | 최대 24시간 (03:40 KST 이후분) |
| 소요 | 몇 분 | 10분 내외 |
| 이후 상태 | **스탠바이가 없어진다.** 복제 구성 재구축 필요 | 구성 그대로 유지 |

오늘치 쓰기가 아까우면 승격, 어제 상태로 충분하면 복원이다. 참고로 2026-08-01 기준 하루 쓰기는 대화 0건·원고 0건이고 대부분 `tool_audit_log`와 재생성 가능한 큐레이션이었다 — **그런 날에는 복원이 덜 번거롭다.** 승격은 그 대가로 복제 구성을 통째로 다시 세우게 만든다.

### 5. (A) 승격을 택했다면

승격은 standby에서, 앱 재배선은 메인 VM에서 한다(2026-12-06부터 메인 VM에는 standby 셸을 여는 키가 없다). standby는 운영자 PC의 SSH나 **Hetzner Console**로 들어간다.

```bash
# standby (grass 로그인)
sudo /root/pgstandby/promote.sh --dry-run
# 메인 VM — primary가 살아 있으면 standby 스크립트가 거부한다
docker stop leninbot-pg
# standby
sudo /root/pgstandby/promote.sh --confirm=PROMOTE_STANDBY
# 메인 VM
bash scripts/promote_standby.sh --dry-run          # 계획 확인
bash scripts/promote_standby.sh --after-promote    # standby가 승격 완료를 냈으면 PROMOTED 입력
```

`--after-promote`는 standby DB가 응답하는지(`pg_isready`)만 직접 본다. 승격 여부를 읽으려면 DB 비밀번호가 필요한데 그것은 서비스의 암호화된 systemd 자격 증명에만 있어서, 운영자가 standby 출력을 보고 확인 단어를 넣는다. 그다음 옛 primary를 멈추고 자동 재시작을 끈 뒤, 두 `.env`를 `100.124.58.85:5434`로 바꾸고, frontend 컨테이너 셋을 `scripts/deploy --restart --restart-chat --restart-mcp`로 다시 띄우고, API 서비스들을 재시작한다.

승격 직후 반드시:

```bash
sudo systemctl stop leninbot-replication-health.timer      # 스탠바이가 없으니 계속 알림이 온다
```

### 6. (B) 메인 VM이 통째로 죽었다

**승격만으로는 사이트가 살아나지 않는다.** nginx·frontend·API·neo4j·임베딩 서버가 전부 그 VM에 있고, 스탠바이는 RAM 3.8 GB에 그중 아무것도 깔려 있지 않다.

1. Hetzner Console에서 VM 상태 확인 — 재부팅으로 살아나면 그게 제일 빠르다
2. 안 되면 **스탠바이에서 단독 승격**한다. `scripts/promote_standby.sh`는 메인 VM에 있어서 이 상황에서는 접근조차 못 한다:
   운영자 PC의 SSH(`grass@100.124.58.85`) 또는 Hetzner Console로 standby에 들어가서:
   ```bash
   sudo /root/pgstandby/promote.sh --dry-run
   sudo /root/pgstandby/promote.sh --confirm=PROMOTE_STANDBY
   ```
   이 스크립트는 승격만 하고 멈춘다. 그 시점에는 앱이 돌 호스트가 아직 없을 수 있기 때문이다. 다음 할 일을 마지막에 출력한다.
3. 새 VM 발급 → Docker·Tailscale 설치 → 저장소 클론 → DB 주소를 `100.124.58.85:5434`로
4. Cloudflare DNS를 새 origin IP로, 방화벽에 80/443(Cloudflare 대역) 규칙

몇 시간짜리 작업이다. **스탠바이가 줄이는 것은 복구 시간이 아니라 데이터 손실이다.**

> **콘솔 로그인**: 두 VM 모두 Hetzner Console에 grass + 비밀번호로 로그인된다(2026-12-06 확인). SSH 키는 콘솔에서 통하지 않는다.

### 승격 스크립트가 둘인 이유

| 상황 | 쓸 것 | 하는 일 |
|---|---|---|
| 메인 VM 살아 있음, DB만 이상 | 스탠바이의 `promote.sh`, 이어서 **메인 VM**의 `scripts/promote_standby.sh --after-promote` | 승격 / 앱 재배선 + 서비스 재시작 |
| 메인 VM 사망 | **스탠바이**의 `/root/pgstandby/promote.sh` | 승격만. 앱 재배선은 이후 별도 |

두 번째가 필요한 이유는 단순하다 — 첫 번째는 메인 VM에 있다. **승격이 가장 절실한 상황이 바로 그 스크립트에 닿을 수 없는 상황이다.** 스탠바이 쪽 사본은 아무것에도 의존하지 않는다.

저장소 원본은 `scripts/standby/promote_self.sh`이고 스탠바이의 `/root/pgstandby/promote.sh`로 배포한다. **고치면 다시 배포해야 한다.**

둘 다 스플릿브레인을 차단하고, `--dry-run`은 primary가 건강해도 계획 전체를 보여준다.

### A 시나리오 상세: `scripts/promote_standby.sh --after-promote`

standby가 승격된 뒤 메인 VM에서 돈다. 하는 일: standby DB 응답 확인 → 운영자 확인 단어 → **옛 primary 정지·자동 재시작 끔** → `.env` 2개 백업 → 메인 `.env`와 frontend `.env`를 standby 주소로 → `scripts/deploy --restart --restart-chat --restart-mcp`로 **frontend 컨테이너 셋 재생성** → 서비스 재시작 → 사후 체크리스트 출력. 스플릿브레인 차단과 `--confirm=PROMOTE_STANDBY`는 승격하는 쪽인 standby의 `promote.sh`가 맡는다. `--dry-run`은 바꾸는 것 없이 계획을 보여 준다(2026-12-06 확인).

**frontend를 재생성하는 이유**: 자체 `.env`를 갖고 있고 컨테이너명(`leninbot-pg`)으로 DB에 붙는다. env는 `docker run` 시점에 박히므로 **restart로는 안 바뀐다.** 2026-07-28에 정확히 이걸 놓쳐 사이트 콘텐츠가 전부 사라졌다. 2026-12-06부터는 직접 `docker run`하지 않고 frontend의 `scripts/deploy`로 다시 띄운다(앱·채팅 게이트웨이·관리 MCP 세 컨테이너가 모두 `.env`를 읽는다).

### 승격은 되돌리기 어렵다

승격하면 타임라인이 갈라진다. 옛 primary는 재기동만으로는 복제에 합류하지 못하고 `pg_rewind`나 새 base backup이 필요하다. **훈련 삼아 승격하지 말 것.**

## 복제가 끊겼을 때 — 먼저 `wal_status`를 본다

`🔴 복제 상태 점검` 알림이 오면 재시드부터 떠올리기 쉬운데, **대개는 재시드가 필요 없다.** 갈림길은 하나뿐이다.

```bash
docker exec leninbot-pg psql -U postgres -c "
  SELECT slot_name, active, wal_status,
         pg_size_pretty(pg_wal_lsn_diff(pg_current_wal_lsn(), restart_lsn)) AS retained
  FROM pg_replication_slots;"
```

| `wal_status` | 뜻 | 할 일 |
|---|---|---|
| `lost` | 스탠바이가 `max_slot_wal_keep_size`(8 GB)를 넘겨 뒤처졌다. WAL이 이미 지워졌다 | 아래 "재시드" |
| `reserved` / `extended` | **WAL은 그대로 있다.** 스탠바이가 붙지 못하고 있을 뿐이다 | 아래 "붙지 못할 때" — 재시드하지 말 것 |

`reserved`인데 `active=f`라면 데이터는 한 바이트도 안 잃었다. 원인만 치우면 walreceiver가 5초 안에 다시 붙어 즉시 따라잡는다.

### 붙지 못할 때 — 스탠바이 로그가 이유를 말해 준다

```bash
ssh root@100.124.58.85 'docker logs --tail 5 leninbot-pg-standby'
```

`could not connect to the primary server`에 붙은 뒷말이 그대로 진단이다.

**`no pg_hba.conf entry for replication connection from host "172.18.0.1"`** — 출발지 IP가 재작성됐다. 2026-08-10에 이걸로 3시간을 잃었다.

pg_hba는 복제를 스탠바이의 tailnet 주소로만 좁혀 두었다:

```
host  replication  replicator  100.124.58.85/32  scram-sha-256
```

이 한 줄은 **"Docker 퍼블리싱을 지나도 출발지 IP가 보존된다"는 전제 위에 서 있다.** 그 전제가 깨지면 복제만 조용히 죽는다. 다른 연결은 `host all all 172.16.0.0/12` catch-all에 걸려 멀쩡하기 때문에 더 헷갈린다.

원인은 tailscale의 SNAT 마스커레이드였다. `NoSNAT=false`면 tailscaled가 이 규칙을 넣는다:

```
-A ts-postrouting -m mark --mark 0x40000/0xff0000 -j MASQUERADE
```

tailnet에서 들어온 패킷이 Docker DNAT로 컨테이너에 **포워딩**되는 순간 이 마크가 붙고, 나가는 인터페이스인 브리지의 주소(`172.18.0.1`)로 출발지가 바뀐다. 확인과 조치:

```bash
tailscale debug prefs | grep -E "NoSNAT|AdvertiseRoutes"
# AdvertiseRoutes: null 이면 이 노드는 서브넷 라우터가 아니므로 SNAT 규칙이 할 일이 없다
sudo tailscale set --snat-subnet-routes=false
```

이 노드는 서브넷 라우트를 광고하지 않고 exit node도 아니라 부작용이 없다. prefs라 재부팅에도 유지된다.

> **함정: psql로 흉내 낸 확인은 못 믿는다.** `psql "... replication=database"`로 찔러 보면 psql이 그 키워드를 실제로 보내지 않아 일반 연결이 되고, catch-all `172.16.0.0/12`에 걸려 "password authentication failed"가 돌아온다. 출발지 IP가 멀쩡한 것처럼 보이지만 착각이다. 진짜로 보려면 primary 로그를 직접 보거나 스탠바이에서 `tcpdump -nni tailscale0 'tcp port 5434'`로 나가는 SYN의 출발지를 본다.

**다른 뒷말이라면**: `Connection refused`는 primary의 5434 퍼블리싱이나 컨테이너를, `timeout`은 tailnet 경로(`tailscale status`)를 본다.

### 그 사건의 진짜 원인은 복제가 아니었다

2026-08-10 04:17~04:23 UTC, 호스트가 5분간 멈췄다. Claude Code가 anon-rss 8.74 GiB까지 부풀어 시스템 파일 캐시를 6.5 GB에서 4 MB로 밀어냈고, 모든 프로세스가 실행 페이지를 디스크에서 다시 읽느라 초당 1 GB 읽기와 load 120이 났다. nginx·sshd가 스케줄을 못 받아 사이트는 522, SSH는 무응답이 됐다. 04:23:10 전역 OOM 킬러가 죽이며 자동 복구됐다.

복제가 끊긴 것(`walsender timeout`, 04:18:00)은 그 정지의 **증상**이고, 3시간 동안 다시 못 붙은 것은 정지가 풀린 뒤 tailscaled가 netfilter 규칙을 다시 깔면서 위의 마스커레이드가 적용됐기 때문이다.

교훈: **`🔴 복제 상태 점검` 실패는 DB 문제가 아닐 수 있다.** 같은 시각 사이트·SSH도 이상했다면 호스트 전체를 먼저 의심하고 `sar -q`(load), `sar -r`(메모리), `journalctl -k`(OOM)를 본다. `scripts/diagnose-stall.sh`가 그 셋을 한 번에 뽑는다.

재발 방지로 `scripts/setup-session-limits.sh`가 대화형 세션에 cgroup 상한을 건다(`user-1000.slice`, high 6G / max 8G). leninbot 서비스는 `system.slice` 소속이라 영향받지 않는다. `scripts/watch-session-memory.sh --report`로 추이를 본다.

## 패치 릴리스 올리기 (2026-12-23)

PostgreSQL 패치 릴리스(17.x → 17.y)는 데이터 형식이 같아 이미지만 바꿔 다시 띄운다. 덤프도 재시드도 필요 없다.

1. primary: frontend 저장소의 `ops/patch-datastore pg`(보기만) → `ops/patch-datastore pg --apply`. `pgvector/pgvector:pg17` 태그가 가리키는 새 이미지로 `leninbot-pg`만 다시 만든다(10~30초 중단, `--rollback`으로 직전 이미지). Redis는 `ops/patch-datastore redis`.
2. primary가 쓰는 digest를 읽는다: `docker image inspect pgvector/pgvector:pg17 --format '{{join .RepoDigests "\n"}}'`.
3. 스탠바이는 digest로 고정돼 있으므로 compose의 `image:` 줄을 그 digest로 바꾼다.

```bash
ssh root@100.124.58.85
cd /root/pgstandby
cp docker-compose.yml docker-compose.yml.before-patch
sed -i 's#pgvector/pgvector@sha256:[0-9a-f]\{64\}#pgvector/pgvector@sha256:<새 digest>#' docker-compose.yml
docker compose pull && docker compose up -d
docker exec leninbot-pg-standby postgres -V
```

4. primary에서 `SELECT state, sent_lsn = replay_lsn FROM pg_stat_replication;`가 `streaming|t`인지 본다. 슬롯이 남아 있어 내려가 있던 동안의 변경은 자동으로 이어받는다.
5. 이 문서의 digest(위 표와 아래 재시드의 `IMG=`)를 새 값으로 고친다.

이미지에 든 확장 라이브러리가 함께 올라가면(2026-12-23: pgvector 0.8.5 → 1.0.0) primary의 해당 DB마다 `ALTER EXTENSION vector UPDATE;`를 돌린다. 카탈로그만 바뀌고 색인은 다시 만들지 않으며, 스탠바이에는 복제로 전해진다. pgvector 1.0은 HNSW 반복 색인 탐색(`hnsw.iterative_scan`)이 기본으로 켜진다: 거리 조건(`WHERE embedding <=> … < x`)을 쓰는 쿼리가 느려지면 `ALTER DATABASE … SET hnsw.iterative_scan = off;`로 끈다(지금 코드에는 그런 쿼리가 없다).

## 재시드 (슬롯이 무효화됐을 때)

`check_replication_health.py`가 `wal_status=lost`를 보고하면 스탠바이가 `max_slot_wal_keep_size`(8 GB)를 초과해 뒤처진 것이다. primary는 무사하고 스탠바이만 다시 만들면 된다.

```bash
ssh root@100.124.58.85
docker compose -f /root/pgstandby/docker-compose.yml down
docker volume rm leninbot_standby_pg_data && docker volume create leninbot_standby_pg_data

IMG=pgvector/pgvector@sha256:5b07d56d9dff59b4dcfa6bb385f1870c9c4a2f30389bab4444e8d361e0739061
docker run --rm \
  -v leninbot_standby_pg_data:/var/lib/postgresql/data \
  -v /root/pgstandby/pgpass:/var/lib/postgresql/pgpass:ro \
  "$IMG" bash -c '
    chown postgres:postgres /var/lib/postgresql/data && chmod 700 /var/lib/postgresql/data
    su postgres -c "PGPASSFILE=/var/lib/postgresql/pgpass pg_basebackup \
      -h 100.122.248.77 -p 5434 -U replicator \
      -D /var/lib/postgresql/data -Fp -Xs -P -R -S standby_hel1"'

docker compose -f /root/pgstandby/docker-compose.yml up -d
```

슬롯이 이미 있으므로 primary 쪽에서 새로 만들 것은 없다. 완료 후 `venv/bin/python scripts/check_replication_health.py`로 확인한다.

## 상태 확인 전용 키 (2026-12-06)

main VM의 `grass`는 standby에 셸로 들어갈 수 없다(호스트·사용자 키를 mldsa44-ed25519로 바꾸면서 접속 키는 운영자 PC에만 둠). 대신 `~/.ssh/standby_status`(접속 이름 `standby-status`) 키가 standby `grass`의 `authorized_keys`에 `command="sudo -n /usr/local/sbin/leninbot-status",from=<tailnet>,restrict`로 등록되어 있고, sudo는 `/etc/sudoers.d/leninbot-status`가 그 명령 하나만 인자 없이 허용한다. `ssh standby-status`는 무슨 명령을 보내든 타이머, `leninbot-standby-*` 작업의 결과와 8일치 주요 로그, 복제 지연, 디스크만 보여 준다. 설치 스크립트는 main VM의 `/home/grass/standby-status-install.sh`. 그래서 승격(`/root/pgstandby/promote.sh`)은 standby에서 하고, 메인 VM의 `scripts/promote_standby.sh --after-promote`는 앱 재배선만 한다.
