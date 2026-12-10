# Lawyer product: measured results log

Moved here verbatim from `CLAUDE.md` on 2026-12-09 so the agent instructions stay short. This is the
running record of what each product change measured (newest rows at the bottom). Every value traces
to a file in `product/experiments/`. When a new product experiment lands, add a row here, not to
`AGENTS.md`/`CLAUDE.md`.

Evaluated on 93 held-out cases retold as **client narratives** (no court history, statute numbers or
case names; leakage-gated) -- never on judgment text, which no real user has:

| step | metric | value |
|---|---|---|
| statutes (kNN vote) | R@10 of court's provisions | 0.380 (prior 0.197) |
| precedents (full-text BM25 + dense, LLM rerank over case cards) | R@10 / MRR | **0.215** / 0.368 (judgment-text ref 0.290; popularity ~0.03) |
| good law (`treatment.py` + direction check) | OVERRULED precision (hand) | ~85-92%; 7,751 citations located |
| brief, grounded | authorities certified | 613/613; 15.5% were cited by the court |
| brief, closed-book | cited cases matching no SC judgment | 45.6% (upper bound on fabrication) |
| verifier v2 (2026-10-21) | recall on 60-pair blind AI gold set / false certs | 0.957 / 0 (v1 0.761 / 0) |
| brief v2 re-checked with verifier v2 | citations verified | 95.6% (v1 said 82.9%) |
| brief, verify first then write (live since 10-21) | certified authorities per brief | 6.08 (v2: 4.33); 6.6% propositions left as gaps |
| ... same, audit of 20 certifications | unsupported / overclaimed | 2 / 3 -- verifier precision on planner holdings is open (B9) |
| B9 resolved as certification (10-21) | blind gold, 58 planner holdings | v2 certified 48, judgment supports all 48; the audit's failures were quotes that do not show the holding |
| B9 display | quotes shown fully cover the holding | 8/48 first quote, 26/48 after re-pick (up to 3); rest get a "read the judgment for" note; never downgrade (it hit 22/48 correct ones) |
| cross-encoder trained on SC citations (Sol, 3 seeds) | R@10 on narratives | 0.122 vs LLM 0.215; +0.04 over BM25 in distribution -- does not transfer |
| one point per holding (prop_plan.v2 / + holding_core rewrite), 30 cases | first-quote coverage vs v1 | prompt alone: no change (28.7 vs 29.2 words); enforced: +4.2 pp [-0.4, +9.2], displayed -1.8, +7 unsupported props -- **not shipped** |
| verify-step workers 6 -> 16 (5 cases back to back, Voyager proxy cache bypassed) | median seconds per brief | 259 -> 332, faster in 1/5 -- **no gain**. Earlier "-14%" and "halved" were Voyager's own proxy cache answering the second arm |
| quote display after writing, cited authorities only (live since 10-22) | median time until the brief is ready | **248 -> 145 s** (5/5 faster); total with quotes unchanged (248 vs 246); 51 -> 38 holdings displayed; coverage 29/39 vs 28/35 |
| quote display started with the writer (live since 10-22) | median wait for quotes after the brief | 130 -> 64 s (5/5 lower); brief-ready and total within endpoint noise; 47 vs 40 holdings displayed |
| fast writers on brief.v3 (12 pairs vs qwen3-235b, glm-5-3 judge both orders + blind AI read) | wins / faithfulness errors | qwen3-30b (14 s): lost 12/12, 30 vs 5 errors despite passing every mechanical check. **gemma4-31b (20 s): 3-3-6, 2.5 vs 12.5 errors -- live writer since 10-22**; covers fewer issues |
| live pipeline end to end, gemma writer (3 stories, caches bypassed) | time from story to brief on screen | 122 / 145 / 166 s; quotes +77-220 s; all citations, facts, provisions pass |
| first-stage depth (recall ceiling) | court-cited recall at 50 / 200 / 500 / 1000 | 0.36 / 0.56 / 0.70 / 0.78; citation-graph expansion adds less per slot than depth |
| card reranker over 200 or 500 instead of 50 | R@10 | 0.208 -> 0.187 (significant) -- coarse 0-3 ties; needs a second stage |
| deep read (card + 4 judgment passages, 0-100) of score-3 cards in the top 200 (live since 10-22) | usefulness of top 10, glm-5-3 judge, 93 cases | useful 0.746 -> 0.776, on point 0.300 -> 0.338 (sig.; same direction judged from cards only); court R@10 flat 0.206 |
| what the court cited, same judge | useful / on point | 0.52 / 0.25 -- the product's top 10 is MORE useful; court-cited recall understates the product |
| writer chosen on quality (24 cases vs qwen3-235b + brief.v3, glm-5-3 both orders) | W/L/T, faithfulness errors | **deepseek-v4-1-flash + brief.v5: 24/0/0, 0 vs 50 errors** (needs 32k tokens; ~7 min); gemma4 + v5 16/0/8; head to head deepseek beats gemma4 24/0. **Live writer since 10-22**, brief.v6, gemma4 fallback |
| live end to end, everything on (2 stories, caches bypassed) | brief complete / checks | 911 s and 704 s; 4/4 memo issues; every citation, fact, provision passes; quotes done during the write |
| planner chosen on quality (24 cases, writer fixed, briefs vs qwen3-235b + prop_plan.v1) | W/L/T, errors | **deepseek + prop_plan.v1: 15/2/7, 5 vs 8.5 errors -- live planner since 10-23** (qwen3-235b fallback); on-point/useful authorities per brief within noise; prop_plan.v3 (judgment passages) no better |
| live end to end during the deepseek outage (1 story, 10-23) | who wrote it / time | deepseek planned; deepseek writer timed out twice (25 min each) -> gemma4 fallback wrote it; 58 min; all checks pass |
| vs free general models answering from memory (24 cases; brief_compare.v1, glm-5-3) | citations exist / hold; pairwise | product 1.00 / 1.00; gpt-oss, qwen3-235b, gemma4, qwen35-397b: 54-85% exist, 1-33% hold, product wins 16-24 of 24 even unaided. deepseek-from-memory: 87% / 45%; vs product's deepseek-writer briefs level unaided (3-5-12), **product 19-0 time-fair and checked** |
| leakage in that comparison | closed-book citations unavailable at the time | deepseek cites the client's own case in 4/20 briefs; 14% of its citations are the case itself or later -- the stories retell decided cases |

**Voyager's deepseek endpoint fails long generations under load** (2026-10-23: 500 pages, dropped connections
at 12-30 concurrent 10-minute calls; short calls fine). Run deepseek experiments at low concurrency; the live
writer and planner make 2 attempts, then fall back.

**Voyager caches responses server-side** (LiteLLM proxy; a repeat answers in ~0.07 s, logged by us as
uncached). Any timing run must set `VOYAGER_NO_CACHE=1`, which now also sends `cache: {no-cache: true}`.

**Court-cited recall is a proxy, not the goal**: four rerankers stall near 0.21 while judged usefulness moves.
Report usefulness (blind judge, both card-only and passage inputs) beside it.

Rules learned building it: **cards rerank, they must not retrieve** (card retrievers + card reranker =
correlated errors, 0.215 -> 0.192); memo-named provisions are right only 21% -- never show them
unverified; LLM treatment labels invert "X was overruled in Y" ~half the time without a second
yes/no direction check; read every name-matcher's matches (two matcher bugs found that way).
