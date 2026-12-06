# PostgreSQL 운영과 복구

2026-09-07 저장소 코드·unit 정의 기준으로 정리했다. 설치된 서비스의 상태나 외부 계정 해지 여부를 새로 확인한 기록은 아니다. 기존 참조를 위해 파일명은 유지한다.

## 구성과 접속

- `docker-compose.neo4j.yml`의 `pg` 서비스가 `leninbot-pg` 컨테이너와 `leninbot_pg_data` 볼륨을 관리한다. 이미지 `pgvector/pgvector:pg17`, `shm_size: 1g`, `shared_buffers=2GB`다.
- `leninbot-neo4j.service`가 PostgreSQL·Neo4j·Redis를 함께 관리하므로 이 unit을 중지하면 메인 DB도 내려간다.
- 호스트 앱은 `127.0.0.1:5434`, 복제는 tailnet `100.122.248.77:5434`를 사용한다. unit은 Tailscale 주소가 나타날 때까지 기다린다. 부팅 시 dockerd가 restart 정책으로 먼저 띄운 `leninbot-pg`가 tailnet 주소 부재로 네트워크 없이 남을 수 있어(2026-09-23 Tailscale 키 만료 때 발생), unit의 `ExecStartPost`가 두 게시 포트를 호스트에서 확인하고 죽어 있으면 `pg`를 `--force-recreate`한다.
- 활성 DB는 `leninbot`과 `writer`, 보관 DB는 읽기 전용 `legacy_game`이다. 테스트 DB `leninbot_test`·`writer_test`는 운영 백업 범위에 포함하지 않는다.
- 메인 풀은 `db.py`의 `DB_*` (`DB_SSL` 기본 `prefer`), writer 풀은 `WRITER_DB_*` (`WRITER_DB_SSLMODE` 기본 `disable`)로 분리된다. 시크릿 로딩은 [secret_management.md](secret_management.md)를 따른다.
- 로컬 SQL 진입점은 `scripts/psql-main`이다. 개발 진단은 기본 MCP `inspect`, SQL이 필요하면 `operator`의 `readonly_query_db` 또는 `scripts/query-db`(읽기 전용 계정 `leninbot_ro`로 접속, sudo 불필요)를 사용한다. 구 `psql-supabase` 심링크는 없다.
- frontend는 별도 저장소 `/home/grass/frontend`와 자체 DB 설정을 사용한다. 컨테이너에서는 `leninbot-pg:5432`, DB `leninbot`, 전용 `frontend` 역할을 쓴다. DB 접속 변경 시 backend 설정만 고쳐서는 부족하다.

## 백업과 복구

| 대상 | timer / 스크립트 | 보관 |
|---|---|---|
| main + legacy | standby의 `leninbot-standby-main-backup.timer`, 매일 03:40 KST → `scripts/backup_main_db_to_r2.py` | standby 로컬 3일, R2 15일 |
| writer | standby의 `leninbot-standby-writer-backup.timer`, 매일 03:20 KST → `scripts/backup_writer_db_to_r2.py` | standby 로컬 3일, R2 15일 |
| 복원 드릴 | standby의 `leninbot-standby-restore-drill.timer`, 매주 일요일 05:00 KST → `scripts/restore_db.py drill --from-r2`, 이어서 KG `scripts/restore_kg_drill.py --from-r2` | — |

2026-09-23부터 main/writer 덤프와 복원 드릴은 standby(`/opt/leninbot`, root, unit 원본 `systemd/standby/`)에서 돈다. 스크립트는 `BACKUP_PG_CONTAINER=leninbot-pg-standby`로 hot standby 복제본을 덤프하므로 primary의 I/O·스냅샷을 쓰지 않는다. standby에는 `hot_standby_feedback=on`(ALTER SYSTEM)이 걸려 있어 덤프가 WAL 재생과 충돌해 취소되지 않는다. main VM의 `leninbot-main-backup`·`leninbot-writer-backup` unit은 이전 전 경로로 남아 있으며 타이머는 끈다. 로컬 사본은 standby의 `/opt/leninbot/data/*_db_backups/`에 있고, main에서 복원할 때는 `--from-r2`를 쓴다. standby 갱신은 운영자 PC에서 `ssh -t grass@100.124.58.85 "sudo git -C /opt/leninbot pull"`(2026-12-06부터 키는 운영자 PC에만 있고 main VM의 키로는 셸이 열리지 않는다) 후 unit이 바뀌었으면 `systemd/standby/`를 `/etc/systemd/system/`에 복사하고 daemon-reload. standby venv는 전체 requirements가 아니라 `requests`·`boto3`·`python-dotenv`·`neo4j`(KG 드릴용, `requirements.lock.txt`와 같은 버전)만 있다. 드릴·백업 스크립트에 새 의존성을 넣으면 standby venv에도 설치한다.

백업은 Postgres custom dump와 archive TOC 검증을 사용한다. 업로드는 `scripts/_r2_backup.py`의 `r2_put`이 R2 S3 API(boto3, 64MiB 멀티파트)로 한다. 자격 증명은 버킷 한정 Object Read & Write 토큰의 `r2_s3_access_key_id`·`r2_s3_secret_access_key`이고, R2 목록·다운로드·삭제(`r2_retention.py`, 드릴)도 같은 키를 쓰므로 백업 경로에는 계정 단위 `r2_cf_api_token`이 필요 없다. main과 standby는 각자 별도 키를 가진다. Cloudflare REST 객체 API는 약 300MiB 넘는 본문을 413으로 거부해 main 덤프가 2026-09-20~23 업로드되지 못했다. 로컬 사본은 업로드 전에 저장하고, main 스크립트는 한 DB가 실패해도 나머지를 계속 뜬 뒤 실패로 끝난다. `scripts/r2_retention.py`는 날짜 형식이 일치하는 prefix만 정리하고, 목록 조회 실패 또는 최소 보관 수 미달이면 삭제하지 않는다. KG 백업은 [knowledge_graph_design.md](knowledge_graph_design.md)를 따른다.

2026-10-17부터 main/legacy/writer 백업은 덤프 직전과 직후에 테이블별 정확한 행 수를 세어 `<덤프 이름>.manifest.json`(`rows_before`·`rows_after`)으로 덤프 옆에 함께 둔다(로컬, R2). 셀 때는 `_r2_backup.ROW_COUNT_SQL`을 쓴다. 임시 테이블 없이 `query_to_xml`로 세므로 읽기 전용 복제본에서도 돌며, main 108개 테이블에 1초가 걸린다. 1000행 이상이던 테이블이 직전 매니페스트보다 절반 넘게 줄었거나 사라지면 덤프는 그대로 올린다. 대신 그날은 R2 만료 삭제를 건너뛰어 손실 전 덤프를 남기고, 마지막에 unit을 실패로 끝낸다. 그러면 워치독 핑이 빠져 최대 27시간 뒤 「메인 DB 백업」/「writer DB 백업」 무소식 알림이 온다. 원인은 `journalctl -u leninbot-standby-main-backup`의 `WARNING: tables shrank` 줄에 있다. 의도한 대량 삭제였다면 다음 날 백업은 줄어든 수치와 비교하므로 저절로 정상으로 돌아온다. 백업 호스트 디스크가 85% 이상이어도 같은 방식으로 실패한다(2026-10 드릴 볼륨 누수로 standby가 81%까지 찼다). 행 수 세기가 실패해도 덤프는 올리고 unit만 실패로 끝낸다.

writer DB는 며칠씩 쓰기가 없어 같은 79 MB 덤프를 매일 올리고 있었다(R2 1.3 GB). 읽기 전용 legacy_game도 매일 같은 덤프였다. 2026-10-17부터 세 DB 백업(main 스크립트의 main·legacy, writer 스크립트)은 모두 덤프를 매일 뜨고 검증하며 로컬 사본도 매일 남긴다. 다만 헤더(생성 시각이 든 앞 64바이트)를 뺀 sha256(`_r2_backup.dump_digest`, 매니페스트의 `content_sha256`)이 직전 매니페스트와 같고 그 매니페스트의 `archive` 덤프가 R2에 있으면, 덤프는 올리지 않는다. 대신 그날 매니페스트의 `archive`가 그 이전 덤프를 가리킨다. 행 수 세기가 실패한 날은 포인터를 남길 수 없으므로 덤프를 올린다. `restore_db.py --from-r2`는 가장 새 덤프와 가장 새 매니페스트 중 날짜가 같거나 매니페스트가 더 새면 매니페스트의 `archive`를 받고, 나이(`--max-age-days`)는 매니페스트 날짜로 잰다. main은 매일 바뀌므로 사실상 매일 올라가고, writer·legacy는 바뀐 날에만 올라간다. 만료 삭제는 오늘 매니페스트가 가리키는 덤프를 `protect`로 남긴다. 그 덤프만 남으면 `min_keep` 미달이라 아무것도 지우지 않는다.

R2 만료 삭제가 거부된 객체(버킷 잠금 등)는 경고만 남기고 건너뛴다. 버킷 잠금 규칙은 R2 → `cyber-lenin-backups` → Settings → Bucket lock rules에서 날짜형 백업 prefix에 14일 보존으로 건다. 15일 보관보다 짧아야 만료 삭제가 막히지 않는다. 2026-10-17에 네 prefix(`main-db-backup-`·`writer-db-backup-`·`legacy-game-db-backup-`·`kg-backup-`)에 걸었고, 스탠바이 키로 삭제하면 `ObjectLockedByBucketPolicy`로 거부되는 것을 확인했다. 잠금은 덮어쓰기도 막으므로 같은 날 백업을 손으로 다시 돌리면 같은 키 업로드가 실패한다. 확인용 `*-locktest-20261017.txt` 4개는 날짜형이 아니라 만료 삭제 대상이 아니므로 10-31 이후 손으로 지운다.

복구 검증은 프로젝트 venv로 실행한다:

```bash
venv/bin/python scripts/restore_db.py drill
```

기본 드릴은 최신 로컬 main/legacy/writer 백업을 일회용 Postgres 17 컨테이너에 복원하고 테이블 행수·인덱스·시퀀스·HNSW·legacy 체크섬·writer 소유권/본문을 검증한다. 덤프 옆에 매니페스트가 있으면 복원된 테이블별 행 수가 백업 때 센 범위(`rows_before`~`rows_after`, 여유 10행) 안에 있는지도 검사한다. 범위를 벗어나거나 테이블이 빠졌으면 FAIL이고, 매니페스트가 없으면 SKIP을 출력한다. `--from-r2`는 매니페스트도 함께 내려받는다. 드릴 컨테이너는 `docker rm -f -v`로 지운다. `-v`가 없으면 이미지의 익명 데이터 볼륨이 매주 약 3 GB씩 남는다(2026-09-23~10-17에 standby에 17.6 GB가 쌓여 10-17에 정리했다). `--scope {all,main,legacy,writer}`, 개별 `--*-backup`, `--keep-container`를 지원한다. 로컬 사본 드릴만으로 R2 다운로드 경로까지 검증했다고 간주하지 않는다. `--from-r2`는 R2에서 가장 최근 날짜의 덤프를 `/var/tmp`로 내려받아 쓰고, `--max-age-days N`은 최신 덤프가 N일보다 오래되면 실패시킨다. 작은 호스트용으로 `--jobs`(pg_restore 병렬도 상한)와 `--maintenance-work-mem`이 있다. 주간 드릴은 `--from-r2 --max-age-days 2 --jobs 1 --maintenance-work-mem 128MB`로 돈다.

실제 복구는 `restore --target-container <name> --confirm RECREATE_DATABASES`로 선택 DB를 drop/create한다. 활성 DB client가 남아 있으면 거부한다. 운영 컨테이너에는 추가로 `--force-production --confirm RECREATE_LENINBOT_PRODUCTION`이 필요하다. `/dev/shm` 1GiB와 Postgres major version 17을 검사한다.

writer/frontend 역할 복구에는 기존 credential 또는 암호만 담은 0600 `--writer-password-file`/`--frontend-password-file`이 필요하다. frontend의 CONNECT·schema USAGE·table/sequence·default privileges도 복구 대상이다. 서비스를 중지하면 `/run/credentials/<unit>/` 마운트가 사라지므로 복구에 필요한 credential의 가용성을 먼저 확인한다.

## 스트리밍 스탠바이

기존 운영 기록상 `leninbot-standby` (`100.124.58.85`, Hetzner hel1)는 `/root/pgstandby/`의 `leninbot-pg-standby`로 물리 복제한다. 자동 failover는 없다. 승격·재시드·복제 진단은 [standby_operations.md](standby_operations.md), 알림은 [monitoring.md](monitoring.md)가 소유한다.

- primary와 standby 모두 `jit=off`(ALTER SYSTEM, `postgresql.auto.conf`, 2026-10-10)다. JIT가 걸리던 쿼리는 사실상 CommuLingo planner뿐이었고, 상관 서브쿼리로 비용 추정이 부풀어 실행 약 0.1초에 컴파일 약 0.5초를 매번 더했다(8일간 pipeline 쿼리 DB 시간의 41%). `postgresql.auto.conf`는 복제되지 않으므로 재시드·새 primary 구축 때 다시 설정한다.
- primary/standby는 동일 Postgres 이미지 digest를 사용한다. 별도 VM이지만 같은 DC이므로 R2 오프사이트 백업을 유지한다.
- `max_slot_wal_keep_size=8GB`로 primary의 WAL 무한 증가를 제한한다. 슬롯 무효화 시 재시드가 필요하다.
- 복제 인증은 `replicator` 역할, standby IP `/32`, 데이터 디렉터리 밖의 0600 passfile을 사용한다. Tailscale SNAT로 출발지 IP가 바뀌면 인증이 실패할 수 있다.
- 기존 `pg_hba` 운영 설정은 Docker `172.16.0.0/12`, tailnet `100.64.0.0/10`, replication `100.124.58.85/32`다. 호스트 접속은 Docker 브리지 주소로 보일 수 있다. 규칙 변경은 신규 연결로 검증한다.
- 방화벽은 서버별로 분리한다. 공유 방화벽 수정은 primary에도 적용된다. standby의 공용 인바운드를 차단하려면 빈 규칙의 방화벽을 붙이는 구성을 유지한다.
- 물리 복제는 논리적 삭제도 전달하므로 일일 dump의 대체가 아니다. pgBackRest/WAL 아카이빙 기반 PITR는 아직 도입 완료를 확인할 근거가 없다.

## 쓰기 가드와 테스트 DB

`db.py`는 ad-hoc 연결을 `default_transaction_read_only=on`으로 연다. `_writes_allowed`는 `INVOCATION_ID`, `LENINBOT_SERVICE=1`, 명시적 `LENINBOT_ALLOW_WRITE=1`, 또는 DB 이름 `*_test`에서 쓰기를 허용한다. 이 플래그는 사고 방지용이며 직접 psql을 막는 보안 경계가 아니다. `.env`에 쓰기 opt-in을 상시 넣지 않는다.

서비스 밖 프로세스(운영 스크립트, `restart_guard`, MCP 게이트웨이)에는 `DB_PASSWORD`가 없다. 이때 `db.py`는 읽기 전용 계정 `leninbot_ro`(`pg_read_all_data`, 기본 read-only 트랜잭션)로 로그인한다. 비밀번호는 `~/.config/leninbot/db_ro_password`(0600, `DB_RO_PASSWORD_FILE`로 변경 가능)에 있고 `scripts/setup_readonly_db_role.sh`가 만들거나 교체한다. 서비스(`INVOCATION_ID`)와 쓰기 opt-in 프로세스는 이 계정을 쓰지 않는다. 승인된 쓰기는 `scripts/psql-main`으로 한다. writer DB 풀도 같은 조건에서 `leninbot_ro`로 읽는다.

`writer` 로그인 비밀번호는 `.env`가 아니라 systemd credstore(`/etc/credstore.encrypted/writer_db_password.cred`)에만 있고, 이 로그인을 쓰는 `novel-writer-api.service`만 마운트한다(`scripts/migrate_secrets_to_credstore.py`의 `SERVICE_CREDS`). 교체는 root로 `scripts/rotate_writer_db_password.sh`를 실행한다. writer 백업은 `docker exec pg_dump`라 비밀번호가 필요 없다.

테스트는 `DB_NAME=leninbot_test` / `WRITER_DB_NAME=writer_test`를 사용한다. `scripts/refresh_test_db.sh`는 테스트 DB를 drop/create하고 스키마만 다시 적재한다. 서비스 startup DDL은 없으며 스키마 변경은 `scripts/schema_migrations.py`로 적용한다.

## 접속 변경 시 확인

다음 이전에서는 `pg_stat_activity.application_name`으로 frontend를 포함한 접속 주체를 확인한다. 외부 덤프의 RLS·역할·권한을 비-superuser로 검증하고, 컨테이너 환경 변경 후에는 재생성이 필요한지 확인한다.
