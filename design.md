1. User story

Who: a fan or short-form creator in a fandom niche (TikTok, Reels, Shorts).
Pain: a what-if video needs an idea, a canon check, a script, voiceover, captions and editing.
Goal and benefit: go from an idea to a postable 9:16 video in about 2 minutes. Use the "As a... I want... so that..." format.

2. Design

Four steps: scenarios, you pick one, script, render.
Three generator agents run in parallel, each with a different lens (choice, world rule, chance).
One critic scores all three on canon, plausibility, originality and hook. If canon scores under 6, that generator rewrites once.
Human approval is enforced by a signed token over the exact scenario, and a second token over the script. The server returns 403 without them.
The script agent outputs validated JSON (5 to 8 scenes, 30 to 45 seconds), with up to 3 retries.
Rendering: Pillow slides, word-highlighted captions, Cloud TTS with gTTS and silence as fallbacks, then ffmpeg.
Reads: your input and the model's own knowledge. Writes: only the MP4. The server is stateless.
A diagram is welcome.

3. Evaluation

18 offline cases: 6 pipeline, 8 input guardrail, 4 output guardrail.
Deterministic checks: 3 distinct scenarios, valid schema, 30 to 45 seconds, hook of 9 words or fewer.
pass@1, pass@k and pass^k.
How you would source more tests: fan-theory threads, top fandoms, adversarial prompts asking for lyrics or quotes.
State honestly what's not done: real-Gemini numbers, and an LLM judge for story quality.

4. Token cost

Calls per task: 3 generators, 1 critic, 1 script (5 minimum), plus up to 2 more if canon fails.
Use the real token counts shown in the UI from one run.
Multiply by the current Gemini flash-lite price, and add Cloud TTS per character (about 500 to 700 characters).

5. Metrics

Approval rate per lens, how often you override the critic's pick, revise rate, script first-try valid rate, guardrail block rate, render time p50 and p95, TTS fallback rate, cost per finished video.

6. Risks

Can the critic catch canon errors from model memory alone?
Caption sync accuracy.
Render speed on Cloud Run against the 5-minute limit.
Copyright: the guardrail can miss paraphrased lines.
The bug found in testing: JavaScript turned 5.0 into 5, which broke the approval signature, and it was fixed.
For each, say how it actually turned out after you run the deployed app.