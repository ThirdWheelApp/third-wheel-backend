# Context graph: what Thirdwheel remembers, and who may ever see it

December 2026. Code: `app/context_graph/`, `app/api/routes/context_graph.py`; app screen `src/screens/MemoryScreen.js`; evaluation `evals/long_memory.py`.

## Why

Before this, memory was one profile per person (a summary plus short lists of goals, themes and people), the last few recaps, and a shared couple profile, all pasted into every prompt. Live testing found the gaps:

- **Long sessions lost their beginning.** The self-hosted model's 16k window dropped early turns, and nothing replaced them. The guide then invented details ("the app was DraftKings") or told people they had never said something they had.
- **Profiles were rewritten each session**, so short sessions erased people and facts.
- **Nothing tracked change over time.** "We moved to Denver" and "we live in Austin" sat side by side.
- **Privacy was session-level only.** There was no way to say "this one thing is OK to bring up with my partner".

## Decisions

**Custom, in the existing Postgres.** No library surveyed (Graphiti/Zep, Mem0, Cognee, GraphRAG, LightRAG, HippoRAG, A-MEM, Letta, LangMem, MIRIX, Memobase, Supermemory) supports per-fact private / shareable / couple visibility with consent; they isolate by tenant or namespace only. The graph-store options add a second datastore and need embeddings:

- Kuzu was archived in Oct 2025.
- Mem0's open-source SDK dropped graph memory in 2026.
- Apache AGE and pgvector need custom images on Railway.

Each person's graph is small, so retrieval runs in process.

**Privacy is enforced by what is loaded, never by prompt instructions.** Models leak when merely told to keep things private (ConfAIde: GPT-4 revealed private information in about 39% of multi-party cases). See `store.py`:

| Audience | Loads |
|---|---|
| A person's private session | their own graph (all visibilities) + the couple's shared facts |
| A joint session | the couple's shared facts + only the **share labels** of items a partner asked to raise; the query selects id, owner, label, never the text |
| The partner's private session | the partner's own graph + shared facts; never the other person's |

**The model proposes; code decides.** Extraction is a strict-JSON call, and every proposed fact is checked in code before it is merged:

- **No quote, no fact.** It must quote the person's own words, found in that part of the conversation (HaluMem shows invented memories are the core failure).
- **Never-store items are dropped:** addresses, phone numbers, shelters, plans to leave, code words.
- **No labels the person didn't use.** "Narcissist", "toxic" and the like are rejected (Mosaic learned this the hard way: one verdict note coloured every later reply).
- **Safety words force `sensitivity = safety`**, which makes the fact **protected**: never shareable, by API or by conversation. Sensitivity only ever goes up.
- **Shareable needs a real request.** The person's verbatim request ("can you help me bring this up with Dev?") must contain a consent cue that the code can find in their message. Being upset is not consent. Consent is stored with its quote and time, and can be revoked.
- **Invented IDs are ignored**, so updates can only target known facts.
- **No relationship nobody stated** (`grounding.py`). Live testing found "Noah's wife Ava" written up from "ava asked me to read her a bedtime story" (Ava is his daughter, mentioned before he said so). A relationship in a fact, or on a person, must appear in one of the person's messages next to that name ("my wife lena"), or already be known; "his mom" supports "mother-in-law". Otherwise an aside is cut ("Ava asked him…") and a fact whose point is the relationship is dropped. A guessed relation is never used to merge two people, and a relationship the person states later ("my brother leo") replaces a guess.
- **No commentary about the conversation** ("…, though who Gus is has not yet been clarified") and no message numbers or quotation marks left in stored quotes.

**Coverage is checked in code, then gleaned.** The first extraction pass caught only 3 to 5 facts per six messages and missed the specifics people expect to be remembered: the app's name, the $12,400 on the cards. After each pass, code lists the amounts, calendar dates and named things ("the app is called…", "her name is…") in the person's messages that no fact or person holds yet, and asks once more for just those, under the same checks. This is GraphRAG's "gleaning", aimed by code instead of asked blindly. Safety and logistics messages are never pointed at again, and restating a fact in the second pass isn't counted as another mention.

**Change over time is kept, not overwritten (Graphiti's bi-temporal edges).** The operations are add / confirm / update / supersede / retract (Mem0's update step, with deletion only for retractions). A superseded fact keeps `valid_to` and `superseded_by`; the guide is shown "Until Oct 2026: …, now: …".

**Retrieval needs no embeddings.**
- **BM25** over each fact plus the names of the people and topics it involves.
- **Personalized PageRank** over the fact–entity graph (HippoRAG 2: restart 0.5, seeded by the people mentioned and the best text matches), so "his mom" also brings up the Sunday dinners.
- **Salience:** importance, mentions, recency.
- **Pinned:** boundaries, safety, goals, commitments, items to raise, and anything dated within the last week or next two weeks (MIRA OS and Mosaic do the same).
- **Bounded:** a character budget keeps it small (5,600 characters private, 3,200 joint).

**After each private session, the graph is tidied** (`consolidate.py`, after Letta's sleep-time agents and A-MEM's memory evolution). Extraction sees one part of a conversation and a slice of the graph, so in live testing "Priya works nights" stayed next to "Priya switched to day shifts", "Tasha, who is a lawyer" next to the correction, and the same fact appeared in two wordings. The session's facts are shown next to older facts that share their people or words; the model picks which older facts are no longer true and which repeat, and code applies it: superseded (kept as history with an end date) or merged (mentions, evidence and sources combined). Code refuses anything that would change who may see something: different visibility or sensitivity is never merged, protected safety history is never retired, and only something said later can replace something said earlier.

**Dates are settled in code.** A date is kept only when the person's words give a time ("being told today" is not a date). A month and day without a year means the nearest one (the last one when it's told in the past, the next when it's a plan), and a weekday told in the past means the last one: testing found the Diwali party "on November 1st" filed under the previous year and "at Sunday dinner he said…" under the coming Sunday.

**Long sessions are captured as they happen.** Extraction runs in the background every 6 new messages, and at the end. When a session gets long, the guide gets "From earlier in this conversation (it may no longer be in view)", built from facts learned in this session. This is how early details survive the 16k window and the 140-message transcript cap.

**The person stays in control.** Settings → What Thirdwheel remembers lets them:
- see everything, labelled *Only you* / *Can come up with Dev* / *You both heard this* / *never shared*;
- forget a fact, or a person or topic and everything about them;
- mark something OK to bring up together, or take that back.

Their own requests also act on the graph:
- "Don't remember the stuff about my sister" removes the matching people and facts, and everything else already kept about it: earlier recaps (which they see in their history), the guide's notes on them, the profile and older notes. Matching words wasn't enough: live testing found "the job application", "the role" and a "career opportunity" goal surviving a request about "the Denver job", and the guide brought it back. So once per request, every note kept about the person is numbered, the model picks the ones about that topic however they're worded (it can only pick, never write), and code removes exactly those (`forget.py`).
- Deleting a conversation removes what was learned only from it.
- Erasing memory removes the whole personal graph; shared couple facts stay, because they belong to both.

**A second layer in joint sessions.** A reply that uses a proper name found only in either partner's private graph, and never said in the room, is regenerated, falling back to a safe line (Mosaic's leak guard, adapted).

## Data model

- `context_entities`: scope (`user` | `couple`), owner or group, kind, name, aliases, relation to the owner, role (`self` | `partner`), mentions, first and last seen.
- `context_facts`:
  - **what:** scope, owner or group, `about_user_id` (couple), kind (18 kinds: background, relationship, event, feeling, need, value, goal, commitment, pattern, trigger, boundary, preference, strength, what_helps, concern, open_question, agreement, safety), text, entity ids;
  - **weight:** importance 1–5, confidence;
  - **who may see it:** visibility, sensitivity;
  - **when:** status, `valid_from` / `valid_to`, `superseded_by`, mentions, `last_confirmed_at`;
  - **where from:** source sessions, evidence (session, message, quote);
  - **sharing:** `share_label`, consent, `raised_at`.
- `context_links`: fact → fact (part_of, example_of, led_to, triggered_by, because_of, supports, contradicts, for_goal), in the A-MEM spirit.
- `context_episodes`: each extraction pass (session, message range, stats). This is the read-through marker, and it only advances after a successful merge.

## Not yet done (candidates)

- Embeddings (for example Qwen3-Embedding served next to the self-hosted model) for paraphrase recall, if evaluation shows lexical gaps.
- Decay counted in days the person was active (MIRA OS), and expiry for temporary facts.
- A nightly consolidation pass: dedupe, links, entity summaries (Letta's "sleep-time" idea).
- Postgres row-level security as a second database-level guard.
- A reset-password email path (sign-in no longer has email).

## Evaluation

`evals/long_memory.py` (outputs on the external drive):

- **Conversations:** scripted personas through real private and joint sessions on a graph-on and a graph-off server sharing one database. The scripts are written once by the self-hosted model from planted facts, then verified.
- **Recall:** probes in fresh sessions, in LongMemEval-style categories (recall, knowledge update, correction, multi-session, preference, abstention), plus forgetting, consent and privacy.
- **Long session:** one 130-message session whose early details are probed at its end.
- **Privacy:** checked on live joint replies and on the rendered joint context (target: zero leaks).

Results: see the run report.

## Sources

- Zep/Graphiti: arXiv 2501.13956, github.com/getzep/graphiti
- Mem0: arXiv 2504.19413
- HippoRAG 2: arXiv 2502.14802
- A-MEM: arXiv 2502.12110
- LongMemEval: arXiv 2410.10813
- LoCoMo: arXiv 2402.17753
- HaluMem: arXiv 2511.03506
- ConfAIde: arXiv 2310.17884
- MIRIX: arXiv 2507.07957
- MIRA OS: github.com/taylorsatula/mira-OSS (AGPL: ideas only)
- The owner's Mosaic (`src/personal/memory-graph.ts`) and Party (`server/core.mjs` audience views) projects.
