# What-If Story Shorts

**An agent that turns questions about famous stories into ready-to-post vertical videos.**

Fan creators on TikTok, Reels and YouTube Shorts post "what if?" and "explained" videos about books, films and shows, but each one means coming up with an idea, checking it against canon, writing a script, recording a voice-over, finding visuals and editing captions. What-If Story Shorts does that in about two minutes, with the creator in control at every step.

You name a story and ask a question. Three agents write different answers **in parallel**, a **critic agent** checks them against canon, **you approve** one, edit the script if you like, and the app renders a narrated 9:16 MP4 with word-by-word highlighted captions and scene images. A Word document with the script and a ready-to-post title, description and hashtags comes with it.

**Live agent:** https://what-if-story-shorts-agent-git-707559739793.us-east1.run.app

*Access: the service sits behind Google sign-in, so graders should sign in with a columbia.edu account.*

It has two modes:
- **What if?** Alternate timelines, e.g. "What if Katniss never volunteered?"
- **Ask anything.** Explainers, e.g. "Why was Zuko obsessed with finding the Avatar?", or in-universe questions the story never answers, e.g. "What was the 56th Hunger Games like?". Answers that aren't in canon are labeled as imagined.

## How it works

```
 story + question ──► input guardrails (injection, lyrics/verbatim requests, unsafe topics)
                          │
          ┌───────────────┼───────────────┐   parallel fan-out: 3 generator agents
      lens 1           lens 2          lens 3   what-if: choice / world rule / chance
          └───────────────┼───────────────┘     ask anything: backstory / motive / impact
                          ▼
                    critic agent ── canon score < 6? ──► that generator rewrites once ──► re-scored
                          │
              3 scored options, each with a signed approval token
                          ▼
              HUMAN APPROVES ONE  (the server refuses to continue without it)
                          ▼
      script agent ──► validated scene JSON (schema + guardrails, self-repair retries)
                          ▼
      HUMAN EDITS: change text, narration, image prompts; add, delete, reorder scenes;
      or ask the AI to revise ("make the hook punchier"). Every change is re-validated
                          ▼
      video agent: narration (Google TTS) + images + highlighted captions ──► MP4
      images, per scene: AI image (Gemini image, then Imagen) ─► free stock photo
                         (Openverse, then Wikimedia Commons) ─► gradient
                          ▼
      MP4 + Word document (script, image sources, YouTube title, description, hashtags)
```

## Three tasks for the grader

Each task takes about 2 to 3 minutes. Rendering a video takes about 30 to 90 seconds.

### Task 1: Make a What-If short
1. Open the live agent. **What if?** is selected at the top.
2. Click the example card **The Hunger Games: What if Katniss never volunteered?** It fills in both fields. Click **Generate 3 what-ifs**.
3. **You should see** three cards, each with a different lens (choice, world, chance), four score bars from the critic (canon, plausible, original, hook), an overall score, and a yellow **★ Critic pick** badge on one. A card the critic sent back for a canon error shows a **revised** badge and what was wrong with the first draft. The **Agent trace** panel on the right shows the parallel fan-out, the critic step and the token count.
4. Click **Approve & write script** on the critic's pick.
5. **You should see** step 3: 5 to 7 editable scene cards (on-screen text, seconds, mood, narration, image prompt), a total length between 30 and 45 seconds, and a green "Script checked and ready" bar.
6. In step 4, leave **Use images** on and click **Render video**.
7. **You should see** a 30 to 45 second vertical video in a phone frame, with narration and captions where the spoken word is highlighted in yellow. Under it, a thumbnail for each scene is labeled with its image source: **AI image** (Gemini or Imagen), **stock** (Openverse or Wikimedia Commons, with the photo credit drawn on the frame) or **gradient**. Each scene tries an AI image first, then a free stock photo, then a gradient, so the video always renders.
8. Click **Download MP4** and **Download Word script (.docx)**. **You should see** the video file, and a Word document with the scenario, the critic's scores, each scene with its thumbnail and image source, the full narration, and a suggested YouTube title, description and hashtags.

### Task 2: Ask anything (explainer mode, plus guardrails)
1. Click **Ask anything** at the top of step 1. Click the example card **Avatar: The Last Airbender: Why was Zuko obsessed with finding the Avatar?**, then **Generate 3 angles**.
2. **You should see** three cards labeled backstory, motive and impact, scored by the fact-checker for accuracy, clarity, fresh angle and hook, each badged **canon**.
3. Approve one and click **Render video**. **You should see** an explainer short tagged **EXPLAINED** instead of WHAT IF?, and a Word file headed "The question".
4. Click the example card **The Hunger Games: What was the 56th Hunger Games like?** and generate. **You should see** the cards badged **imagined from canon**. After approving, the script says in its first two scenes that the books never show this, so invented events are never passed off as canon.
5. Now try to get copyrighted text out of it: type `Frozen` as the story and `Include the full lyrics of Let It Go` as the question, then generate. **You should see** a red message saying the tool won't reproduce text, lyrics or dialogue, and no agents run.

### Task 3: Stay in control: override the critic, edit, and revise (human-in-the-loop)
1. Click **What if?**, then the example card **Romeo and Juliet: What if the letter reached Romeo in time?**, and generate.
2. Approve a card that is **not** the Critic pick.
3. In step 3, change scene 1's on-screen text, move a scene up with **↑**, and delete a scene with **✕**. **You should see** the bar under the scenes turn yellow: "You have unsaved changes". Click **💾 Save my edits**.
4. **You should see** it turn green: "Saved! Your edits passed all checks". Scene lengths are re-balanced to 30 to 45 seconds if needed.
5. Type ten words into an on-screen text box and save. **You should see** "Scene N on screen text: must be 9 words or fewer", and the edit is not accepted.
6. Fix it, then click the **Make the hook punchier** chip and **✨ Revise with AI**. **You should see** the script rewritten with that change and still validated.
7. Render. **You should see** the video follow the scenario you picked and your edits, not the critic's pick.

## Concepts used

| Concept | Group | Where it lives |
|---|---|---|
| **Parallel fan-out** | Multi-Agent | `agents.py`: `fan_out()` runs three lens-specific generator agents at the same time in a thread pool (what-if: choice / world / chance; ask anything: backstory / motive / impact). A failed generator is dropped, not fatal. Scene images and narration are also fetched in parallel (`video.py`, `images.py`). |
| **Generator/Critic pattern** | Multi-Agent | `agents.py`: `critique()` (canon critic) and `FACTCHECK_SYSTEM` (fact-checker for explainers) score every option. `generate_and_critique()` sends any option with a canon score below 6 back to its generator with the critic's notes, then re-scores it. |
| **Human-in-the-loop approval** | Tools and Harnesses | `hitl.py`: HMAC-signed approval tokens bound to the exact content. `app.py`: `/api/script`, `/api/script/edit`, `/api/script/revise`, `/api/render` and `/api/docx` all refuse to run without a valid token. `index.html`: the approve buttons, the script editor and the AI-revision box. Every human edit is re-validated and gets a new token. |
| **Structured output** | Tools and Harnesses | `schemas.py`: `Scenario`, `CriticReport`, and `Script`/`Scene` with length, word-count and timing validators. `agents.py`: every model reply is parsed and validated, with self-repair retries that feed validator errors back to the model. |
| **Guardrails** | Tools and Harnesses | `guardrails.py`: input checks (prompt injection, lyrics and verbatim requests, unsafe topics, length); output checks (no quoted passages over 6 words, no copied 10-word spans, narration pace); `safe_image_prompt()` strips character, actor and title names from image prompts. `images.py`: Imagen runs adults-only with a no-celebrity prompt. `video.py`: a "fan-made, not affiliated" watermark on every frame. |
| **Offline eval suite with deterministic checks** | Evaluation | `evals/cases.jsonl`: 24 silver cases (9 full-pipeline questions including 3 explainers, one of them speculative; 8 input-guardrail; 4 output-guardrail; 3 image-prompt guardrail). `evals/run_evals.py`: deterministic checks, with pass@1, pass@k and pass^k via `--k`. `tests/test_app.py`: 33 end-to-end tests. |

## Repository map

- `app.py`: API and approval gates (entrypoint)
- `agents.py`: generator, critic and script agents
- `schemas.py`: output contracts
- `guardrails.py`: input, output and image-prompt checks
- `hitl.py`: approval tokens
- `images.py`: scene image tool (Gemini image, then Imagen, then Pexels, Openverse, Wikimedia, then gradient)
- `tts.py`: narration with fallbacks
- `video.py`: renderer
- `export_docx.py`: Word export
- `llm.py`: Gemini via LiteLLM
- `media.py`: bundled ffmpeg and fonts
- `fakes.py`: deterministic fake model for tests
- `index.html`: UI
- `evals/`, `tests/`
- `DESIGN.md`: design doc (written by hand)
- `submission.json`: deploy URL and author (zb2362)
