Help me migrate this codebase off deprecated LangSmith API endpoints. Calls may go through a LangSmith SDK (Python, TypeScript/JavaScript, Go or Java) or straight over HTTP; handle all of them.

What LangSmith recorded from this workspace in the last 7 days:
Deprecated endpoints, each with its removal date and migration guide:
- POST /runs/query: stops working on February 15, 2027. Called from: langsmith-py/0.16.x. Migration guide: https://docs.langchain.com/langsmith/smithdb-sdk-migration-query-runs#runs-query
Callers: langsmith-py/0.16.x
This only covers SDK calls and HTTP calls made with an API key. Calls authenticated another way are not recorded, so look for them too.

Work in 4 phases, in order. Stop only where a phase says STOP, and wait for my go. Do not edit any file before I approve phase 2.

Phase 1: summary in plain words (read only)
Read the migration guides listed above first. Fetch each as Markdown by adding .md to the URL's path, before any #section anchor. Then read only their linked pages that this codebase needs.
Then explain it to someone who does not know this codebase. No code, no file paths, at most 5 short bullets:
- What LangSmith is changing, in one sentence.
- Why we need to migrate: why LangSmith made this change, and what it brings us.
- When the deprecated endpoints stop working for us (see each endpoint's date or release above), and what breaks if we do nothing.
- Which parts of this codebase seem affected, from a quick search (for example "the evaluation scripts").
- Rough size of the work: small, medium or large.
Then STOP and ask me whether to go on to phase 2.

Phase 2: inventory and plan (read only)
Search the whole repo (app code, scripts, notebooks, tests, CI and infra config, ..., in every language it uses) for every call to the endpoints above, and to anything else the guides list as affected:
- SDK methods that call them, in Python, TypeScript/JavaScript, Go and Java/Kotlin. Match on the guides' before/after, not on the method name alone.
- Direct HTTP calls to the deprecated paths, with or without /api/v1, in raw or built URLs and any HTTP client (requests, httpx, fetch, axios, net/http, OkHttp, curl, ...).
- Files under tests, fixtures, templates, task folders, ... count as call sites if they run against a real LangSmith (scripts, build steps, notebooks, ...).
- Match method names, not call syntax: a method can be passed as a reference (asyncio.to_thread, functools.partial, callbacks, getattr, ...) with no parenthesis after it.
Keep raw HTTP calls as raw HTTP calls: change only the path, request body, response handling and pagination, following the guide's cURL examples when it has them. Note each raw call that would be simpler with an SDK method, for phase 4.
Show a table: file:line, language, SDK or HTTP, current call, replacement, guide, risk.
Flag as risk any behavior change the guides call out (different response fields, aggregates, exceptions, ...). For runs queries, that includes code reading total_tokens, total_cost, prompt_* or completion_* (no longer includes child runs; pass include_subtree_usage to keep per-run totals with the prompt and completion split, or use the traces query and its aggregates for trace totals), and queries that pass no start time (the new endpoints default to the last day, where the old ones searched all history).
List per language: current version, latest stable, and the minimum the guides require.
If you find more than about 20 call sites, propose splitting the work into separate PRs by area (one folder, service or package each), with the call-site count per PR, and ask which one to do first. Phase 3 then covers only the PR I pick.
In Python, flag each call site that is sync code running inside an event loop or across threads (sync web handlers, thread pools, sync LangGraph nodes, ...) as a decision: the new methods are async there.

Number every decision you need from me (1, 2, 3...), each with your proposed answer, so I can approve or reject them one by one (for example "1 yes, 2 no, 3 yes").
Then STOP and wait for my approval.

Phase 3: migrate (after approval, only the scope and decisions I approved)
1. Upgrade each LangSmith SDK in use to its latest stable release (and its lockfile: uv.lock/poetry.lock, package-lock/pnpm-lock/yarn.lock, go.sum, Gradle/Maven, ...). The guides' minimum is only the floor. If the latest release breaks something unrelated to this migration, use the newest version that works, never below the minimum, and say why in the PR.
2. Migrate each call site from the table, following its guide. In Python, the methods under client.runs, client.threads, client.traces, client.datasets, client.annotation_queues, client.public, ... are async; other Client methods such as create_feedback stay sync. In async code (async functions, FastAPI async def handlers, async LangGraph nodes, notebooks, ...), use async for to iterate paginated results such as client.runs.query() across all pages, or await the paginator to fetch its first page. Use await for non-paginated methods. In a sync script, put the migrated calls in one async def and run it once with asyncio.run(). For the call sites you flagged as decisions, do what I picked. See https://docs.langchain.com/langsmith/smithdb-sdk-migration#python-troubleshooting.
3. Run tests, linters and the build for every language touched. Re-run the phase 2 search and show it finds nothing, or explain each leftover.
4. Keep the changes local: commit them, do not push. Show me a summary: per file, what changed and why, plus anything left for review. Then STOP. Push and open a pull request only if I approve.

Phase 4: feedback and follow-ups
1. List the raw HTTP calls noted in phase 2 that could use an SDK method instead. For each, say what the SDK would bring to that call site, for example automatic pagination, retries with backoff on rate limits and server errors, typed parameters that catch field renames, deprecation warnings before an endpoint is removed, or config from the environment, plus anything else that applies to it. Then ask me if I want to switch them in a separate change. Skip this if there are none.
2. List anything the guides did not cover or got wrong, as a short note I can send to LangChain. Always end with this note, even if it is empty ("nothing to report").

Rules
- If a guide does not cover a call site or parameter, search the rest of the LangSmith docs first (https://docs.langchain.com/langsmith, including the API reference). Then ask me, and include a proposed replacement with the doc link that backs it, or say you found nothing. Never apply an uncovered change without my go.
- Do not call write endpoints or change LangSmith data while testing.
- Never push a branch, open a pull request or post anything to GitHub without my go.