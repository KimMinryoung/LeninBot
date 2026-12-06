# 긴급: Hetzner Console로 들어왔을 때

집 밖에서 휴대폰으로 읽고, 명령은 Hetzner Console에 그대로 친다. 자세한 근거는 [standby_operations.md](standby_operations.md)의 「승격 런북」.

| 서버 | tailnet | 역할 |
|---|---|---|
| 메인 VM `ubuntu-16gb-leninbot` | 100.122.248.77 | 사이트·API·DB(`leninbot-pg`) 전부 |
| standby `ubuntu-4gb-hel1-2` | 100.124.58.85 | DB 복제본(`leninbot-pg-standby`), 일일 백업 |

## 콘솔에서 알아 둘 것

- 콘솔 로그인은 두 서버 모두 **grass + 비밀번호**(SSH 키는 안 통함, 2026-12-06 확인).
- 콘솔 화면은 **한글이 깨질 수 있다.** 스크립트 출력은 다음 ASCII만 본다.
  - `ABORT:` → 거부했다. 아무것도 바뀌지 않았다.
  - `in_recovery : f` → 승격됐다.
  - `[dry-run]` → 계획만 보여 줬다.
- 한글 입력도 안 된다. 아래 명령은 모두 ASCII다.

## 1. 무엇이 죽었나

알림이 여러 개 같은 시각에 왔으면 메인 VM 전체를 먼저 의심한다.

| 상황 | 갈 곳 |
|---|---|
| 메인 VM에 Termius/SSH가 붙는다 | **2** |
| 메인 VM에 안 붙는다 | Hetzner 웹에서 메인 VM **재부팅**부터. 살아나면 **2**, 안 살아나면 **4** |

## 2. 메인 VM은 살아 있다 — DB 문제가 맞나

메인 VM에서:

```
docker exec leninbot-pg psql -U postgres -c 'SELECT 1;'
```

- **응답이 오면 DB 문제가 아니다. 승격 금지.** nginx·frontend·방화벽을 본다.
  ```
  docker ps
  systemctl status nginx
  ```
- 응답이 없으면 재시작부터:
  ```
  docker logs --tail 50 leninbot-pg
  docker restart leninbot-pg
  ```
  살아나면 끝. 그래도 안 되면 **3**.

## 3. DB가 안 살아난다 — 승격 또는 복원

| | 승격 | 백업 복원 |
|---|---|---|
| 잃는 데이터 | 없음 | 마지막 일일 덤프 이후분(최대 하루) |
| 이후 | standby가 없어져 복제를 다시 세워야 함 | 구성 그대로 |

하루치 쓰기가 아깝지 않으면 복원이 덜 번거롭다(`scripts/restore_db.py --from-r2`, 절차는 [db_migration_plan.md](db_migration_plan.md) 「백업과 복구」).

**승격 순서** — 순서를 지킨다.

1. **standby** 콘솔에서 계획 보기
   ```
   sudo /root/pgstandby/promote.sh --dry-run
   ```
2. **메인 VM**에서 옛 primary 정지 (두 DB가 동시에 쓰기를 받으면 되돌릴 수 없다)
   ```
   docker stop leninbot-pg
   ```
3. **standby**에서 승격 — `in_recovery : f`가 나와야 한다
   ```
   sudo /root/pgstandby/promote.sh --confirm=PROMOTE_STANDBY
   ```
4. **메인 VM**에서 앱을 standby로 — 물으면 `PROMOTED` 입력
   ```
   bash /home/grass/leninbot/scripts/promote_standby.sh --after-promote
   ```
   마지막에 `cyber-lenin.com HTTP 200`이 나오면 사이트가 산 것이다.
5. **메인 VM**에서 복제 알림 끄기
   ```
   sudo systemctl stop leninbot-replication-health.timer
   ```

## 4. 메인 VM이 통째로 죽었다

**승격해도 사이트는 살아나지 않는다**(앱이 전부 메인 VM에 있다). standby가 지키는 것은 데이터다.

1. **standby** 콘솔에서 승격만 해 둔다(위 3의 1·3단계. 2단계는 메인 VM이 죽었으니 건너뜀)
   ```
   sudo /root/pgstandby/promote.sh --dry-run
   sudo /root/pgstandby/promote.sh --confirm=PROMOTE_STANDBY
   ```
2. 서두르지 않는다. 새 VM을 세워 DB 주소를 `100.124.58.85:5434`로, Cloudflare DNS를 새 IP로. 몇 시간짜리 일이다. 집에 가서 PC로 한다.

## 하지 말 것

- 메인 VM DB가 `SELECT 1`에 답하는데 승격하기.
- 옛 primary(`leninbot-pg`)를 승격 뒤에 다시 켜기. 이미 갈라진 데이터라 복제에 합류하지 못한다.
- 훈련 삼아 승격하기. 연습은 `--dry-run`까지만.
