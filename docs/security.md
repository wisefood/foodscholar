# FoodScholar security and robustness controls

What the December 2026 audit (findings FS-1 to FS-15) changed, what each control needs from the
gateway and the deployment, and the order to switch things on. All of it is safe to deploy before
anything else changes: controls that need another service are opt-in.

## 1. Signed identity from the gateway (FS-6)

FoodScholar has no authentication of its own. Until this change it believed the `user_id`,
`member_id`, `user_sub` and `is_admin` it found in bodies and query strings, so anything that could
reach port 8001 could act as anyone. Now the gateway signs who the caller is, and FoodScholar
verifies it.

### Contract

```
X-WiseFood-Identity: v1.<payload_b64>.<sig_hex>
```

- `payload`: compact JSON, keys sorted (`json.dumps(obj, separators=(",", ":"), sort_keys=True)`),
  UTF-8, base64url **without padding**:
  `{"aud": "foodscholar", "exp": <unix seconds>, "member": "<member_id or null>", "roles": [<lowercased, sorted, de-duplicated>], "sub": "<keycloak sub>"}`
- `sig`: hex HMAC-SHA256 with key `FOODSCHOLAR_ASSERTION_SECRET` over the ASCII string
  `"v1." + payload_b64`.
- FoodScholar accepts it when the version is `v1`, the signature matches (constant-time compare),
  `aud == "foodscholar"`, and `now - 30 s < exp <= now + 600 s`.
- `src/identity.py:sign()` is the reference implementation (the gateway can copy it).
- Roles are the realm roles plus the wisefood-api client roles, as in `X-User-Roles`.

### Behaviour

| `FOODSCHOLAR_ASSERTION_SECRET` | Header | Result |
|---|---|---|
| unset | anything | Behaviour as before (body identity trusted); warning at startup |
| set | absent | Anonymous: public routes only; any body/query `user_id`/`member_id` is 403 |
| set | invalid (bad signature, expired, wrong audience, malformed) | 401 on every route |
| set | valid | User, member and roles come only from the assertion; a body/query `user_id`, `member_id` or `user_sub` that differs is 403 |

Each route's policy is declared once in `src/access.py` (`ROUTE_POLICIES`): public, user, not-guest,
or roles (`admin`, `admin,expert`), mirroring the gateway's `auth()` gates. A test fails if a route
has no entry.

- Public: `/`, `/health*`, Q&A ask and stream (FoodChat calls these too), models, runtime info,
  starter questions, tips, quiz, graph reads, search health.
- Staff (`admin` or `expert`): question and feedback review lists, enrichment, guideline tooling,
  the source integrator, worker status.
- Admin: cache clears, worker restart, guideline enqueue and activation, graph reindex.
- On review and list routes `user_id` / `member_id` are **filters**, not identity, and are not
  compared with the assertion.

### What the gateway must do (wisefood-api)

1. Sign the header on every proxied FoodScholar call (`backend/foodscholar.py` `_headers()` is the
   single place), with `member` = the member it verified (`verify_member_access`), or null.
2. Background calls (guest reaper, report jobs) carry no request context. Routes they use:
   - `DELETE /api/v1/privacy/users/{sub}` (new, see section 4): sign an assertion for that `sub`
     (the gateway holds the key in the background too). Unsigned calls are refused once enforcing.
   - `GET /api/v1/qa/requests/{id}` (analytics reports): staff route; if it is ever called outside a
     staff request, sign it with the reviewer's roles or it will be refused once enforcing.
3. **FoodChat** calls `POST /api/v1/qa/ask` directly with `member_id` and no assertion. Once the
   secret is set on FoodScholar that call is refused (403) unless it carries an assertion. Before
   setting the secret, either have the gateway also sign an `aud=foodscholar` assertion for FoodChat
   turns that FoodChat forwards verbatim, or give FoodChat the secret and have it sign with the member
   and the owner's sub.

### Deploy order

1. Deploy FoodScholar with this change (secret unset: no behaviour change; startup warning).
2. Deploy the gateway signing change (FoodScholar ignores the header while unset).
3. Make FoodChat forward or sign an assertion for its Q&A calls.
4. Set the same `FOODSCHOLAR_ASSERTION_SECRET` on the gateway (and FoodChat if it signs), then on
   FoodScholar. Watch for `identity.rejected` log lines and 401/403 rates.
5. Add a NetworkPolicy so only the gateway (and FoodChat) reach FoodScholar's port.

Rollback: unset the secret on FoodScholar.

## 2. Neo4j least privilege (FS-7)

FoodScholar used the Neo4j server's own admin secret (`neo4j-auth`, also the server's `NEO4J_AUTH`)
on a server it shares with RecipeWrangler. Now every session names the database
(`KG_NEO4J_DATABASE`, env `KG_NEO4J_DATABASE` or `NEO4J_DATABASE`, default `neo4j`) and opens with
read access (`KG_NEO4J_ACCESS_MODE=read`). Startup warns while the user is `neo4j`.

Nothing in this service writes the graph (it is built offline). Create a read-only user
(Enterprise edition; run as admin against the `system` database):

```cypher
CREATE USER foodscholar_ro SET PASSWORD '<generated>' CHANGE NOT REQUIRED;
CREATE ROLE foodscholar_reader IF NOT EXISTS;
GRANT ACCESS ON DATABASE neo4j TO foodscholar_reader;
GRANT MATCH {*} ON GRAPH neo4j TO foodscholar_reader;
GRANT ROLE foodscholar_reader TO foodscholar_ro;
ALTER USER foodscholar_ro SET HOME DATABASE neo4j;
```

Then give FoodScholar its own secret: set `KG_NEO4J_USER=foodscholar_ro` and `KG_NEO4J_PASSWORD`
from it, and stop passing `KG_NEO4J_AUTH` from `neo4j-auth`. The offline graph build keeps a
writer credential (`GRANT WRITE ON GRAPH neo4j` to a separate builder role) and sets
`KG_NEO4J_ACCESS_MODE=write` only in that job. If the edition turns out to be Community (no RBAC),
the database name and read access mode still apply.

Related, not changed here: a read-only Elasticsearch API key for the KG indices (`KG_ES_API_KEY`
is already supported) plus a writer key for reindex, and a Postgres role limited to the
`foodscholar` schema.

## 3. Probes, timeouts and workers (FS-9)

- Liveness: `GET /health/live` (no I/O). Readiness: `GET /health/ready` (503 until startup has
  finished; reports Redis and Postgres checks without failing on them). `/health` stays
  informational.
- Timeouts (all env-configurable): Groq `QA_MODEL_TIMEOUT_SECONDS=60` per network read and
  `QA_MODEL_MAX_RETRIES=2`; Redis `REDIS_CONNECT_TIMEOUT_SECONDS=2`,
  `REDIS_SOCKET_TIMEOUT_SECONDS=5`, `REDIS_MAX_CONNECTIONS=50` (blocking pool,
  `REDIS_POOL_WAIT_SECONDS=5`); Elasticsearch `ES_REQUEST_TIMEOUT_SECONDS=10`; whole answer
  `QA_ANSWER_DEADLINE_SECONDS=240`.
- Threads: `API_THREADPOOL_WORKERS=64` for blocking work on the request path;
  `LEARN_THREADPOOL_WORKERS=4` for tips, quiz and starter questions.
- For the deployment owner: add the two probes, CPU and memory requests and limits, and run the
  four background workers as their own Deployment (`ENABLE_BACKGROUND_WORKER`,
  `ENABLE_ENRICHMENT_JOB_WORKER`, `ENABLE_GUIDELINE_EXTRACTION_WORKER`,
  `ENABLE_GUIDELINE_ENRICHMENT_WORKER`, `ENABLE_GUIDE_EXPORT_WORKER` set to `false` on the API
  pods).

## 4. Account erasure (FS-12)

`DELETE /api/v1/privacy/users/{sub}?member_id=<id>&member_id=<id>` deletes the user's questions
(`qa_requests` by user or member) and the feedback on them, strips identity and comment from
feedback they left elsewhere, and deletes their FoodScholar chat sessions and Q&A thread memory.
It returns counts and is idempotent.

Gateway change: call it from `erasure.purge_user` before the household is deleted (the member ids
are still known), signed for `sub` (section 1), and record the result in the erasure summary.
Langfuse traces are not reached (separate system); the privacy notice already says so.

## 5. Other settings introduced

| Setting | Default | Purpose |
|---|---|---|
| `DEBUG` | `false` (was `true`) | FastAPI debug mode |
| `SQL_ECHO` | `false` | SQL statement logging, parameters always hidden |
| `CACHE_ENABLED` | `false` (one source now) | Shared answer cache; safe whatever its value (FS-2) |
| `CORS_ALLOW_ORIGINS` | empty | Cross-origin access (was `*` with credentials) |
| `QA_LEARN_GENERATIONS_PER_HOUR` | `30` | Tips/quiz/question generations per caller per hour |
| `KG_MAX_DEPTH` | `10` | Deepest graph level a filter may request |

## 6. Production settings to set explicitly

- `DEBUG=false` (now the default, but set it).
- `CACHE_ENABLED` may stay `false`; turning it on is now safe.
- After section 1's rollout: `FOODSCHOLAR_ASSERTION_SECRET`.
- After section 2: `KG_NEO4J_USER`, `KG_NEO4J_PASSWORD` from a FoodScholar-only secret.
