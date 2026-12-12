
USER STORY

The motivation behind this project came from the movie franchise The Hunger Games. The Hunger Games Sunrise on the Reaping came out last month, and it sparked my love for the franchise again. I have seen a lot of short-form clips regarding The Hunger Games after watching the movie, and it made me realize there are plenty of these form of contents on the internet. This made me wonder how creators are able to produce quickly, then made me wonder if I can create an AI agent which can help me create these clips, which is where What-If Story Shorts Agent comes in. You give it a book, film or show and a "what if", and it turns it into a short video with images and a voiceover. 

Right now, making one video requires brainstorming ideas, writing the script, recording the voiceover, picking the right visuals, and editing the video. That requires a lot of work for a video that's under a minute long.

So the target user is someone who knows their fandom well but doesn't want to spend most of their time editing. All you have to do is type in a story and a "what if," pick the version they like best, check the script, and get back a 9:16 video with narration, highlighted captions, a title, a description and hashtags. The user stays in control at each step, so the video still sounds like theirs, but the slow parts are done for them.



DESIGN

Four API calls are used to drive the application. Between each of these calls the user maintains control. Three parallel generators generate alternative ‘what if’ scenarios (from different perspectives – choice, world and random) and a critic agent assesses all three options simultaneously on four criteria (canon, realistic, novel and interesting – weighted at 0.35, 0.25, 0.2 and 0.2 respectively). Should a generated ‘what if’ receive a canon score below 6 then the critic’s comments are returned to that generator which re-generates one new scenario. This revised scenario is then re-assessed. Neither server-side storage nor files are saved – instead MP4 and script versions of the video are sent to the browser.

The server ensures that users approve scenarios. For each scenario, an HMAC is generated based on the precise text of that scenario. Only requests with both approved=true and matching HMAC will be allowed (returning 403 otherwise). Similarly, a further HMAC is generated for scripts – ensuring that only scripts which have successfully passed validation are rendered.

The script agent utilises JSON format and operates according to a Pydantic definition. It generates scripts with between 5-8 scenes (totaling 30-45 seconds) and up to 9 words of on-screen text. Again, there are guard-rails in place. Up to 3 attempts are made to generate a suitable script – and each attempt receives feedback (from the validator) to guide re-generation.



EVALUATION

I have created 18 evaluation test cases (evals/cases.jsonl). Six of these fully exercise the application pipeline. Eight evaluate input guard-rails and a further four assess output guard-rails.

For the pipeline test cases, no self-assessment by models is required – evaluations are deterministic. Three different ‘what if’s’ (from different perspectives) must be generated. Further, the percentage word similarity between any pair of ‘what if’s’ must be less than 0.75. All scenarios must be assessed and a suggested optimal scenario id provided. Further, all ‘what if’s’ must begin with “What if”. The script must then pass both the guard-rails and schema checks. Finally, it must be 30-45 seconds in duration and contain 9 words or less for its hook. I also monitor the first-attempt script validation pass rate (i.e. how often the script agent successfully generates a valid script on the first attempt – without needing to re-generate). When evaluating against the actual model an extra check is made to ensure that outputs remain relevant to the topic (via keyword analysis).

The runner tool allows specification of a --k N parameter to analyse results. It provides statistics for both ‘it can work’ (pass@k) and "it works every time" (pass^k) – important for analysing applications based around LLMs. Specifying --render causes the application to generate and analyse videos.

Using a test model, all 18 test cases pass. This demonstrates that the application pipeline and evaluation checks operate correctly. However, it tells us nothing about how the real model performs.

To further develop my test cases I would look at popular fan theories (and a top 50 list of fandoms) and also utilise ‘trick’ queries requesting song and quoted text. To date I have not developed an LLM-based method to assess whether generated videos are good – only that they conform to set criteria (structure and safety). Developing such functionality is something I would look to do in future.



TOKEN COST

At a minimum, each short requires 5 LLM calls (three generators, plus critic and script). Additional calls occur if a scenario fails canon checks (leading to a re-generation) and/or if script generation requires re-attempts. For my test short (Hunger Games), the UI indicated that 5 LLM calls were made and 4,730 tokens consumed. So I am consuming around 5,000 tokens per short. Using Gemini 3.5 Flash-Lite (at $0.30 per million input and $2.50 per million output tokens), this equates to between $0.002 and $0.012 per short.

Audio is similarly inexpensive. Around 500-700 characters of text are converted to audio. Neural2 audio costs $16 per million characters. So audio costs around $0.01 per short. And as this is within the first million characters free allowance per month, it is effectively free.

Image generation is the main cost driver. For each of 5-8 scenes in a short, one image is generated. Gemini 2.5 Flash Image costs ~$0.039 per image. For 6 scenes this equates to ~$0.23. Should an image generation fail, then Imagen 4 Fast is used – at $0.02/image. Both stock images and gradients are free to use as image alternatives. So for a typical 6-scene short, image costs equate to around 25 cents. Of this, around 90% relates to image generation. Text and audio cost around two cents.



METRICS

How often do users select scenarios generated using each of the three different perspectives (choice, world, random)? If one perspective is rarely selected then the corresponding generator is not effectively utilising its model. How often do users choose to disregard the critic’s suggested ‘best’ scenario? If users continue to select alternative scenarios to the top-scoring one then the critic’s assessment does not align with user preference. Lastly, how often do users select ‘Revise with AI’ and/or manually amend scripts? A high figure indicates that initial script generation did not meet user requirements. As noted above, I would also monitor the first-attempt script validation pass rate – indicating how often the script agent successfully generates a valid script on the first attempt. Finally, I would analyse how many times videos are rendered and subsequently downloaded. If videos are rendered but not downloaded then it is likely that users did not like them.

The proportion of requests blocked by input and/or output guard rails indicates whether these are too strict (too many blocks suggest this) or too lenient (where legitimate requests may be blocked). The proportion of times Cloud TTS fails and the application switches to either gTTS or silent audio (as these options do not retain precise word highlighting) indicates how often such switches occur. Render times (p50 and p95) are important as Cloud Run imposes a time-out restriction. Slowest requests are most likely to exceed this time-out.

Token costs (and hence overall cost per completed video) are analysed using actual billing information. Only videos which are both rendered and downloaded are analysed – not just those which are rendered. This enables calculation of the cost of providing a video which users can use – which will be greater than the cost of all videos generated (some of which may not be used).



RISKS

Below are some of the risks:

Critic agent fails to recognise non-canon content. The critic agent only has access to the model’s own information to analyse scenarios – no external retrieval is performed by the application. So if a user creates a scenario containing incorrect information then the critic agent may also fail to recognise this and still award a good score. While the design does detect (and re-generate) scenarios with poor canon scores (below 6), this does not guarantee that facts are correctly presented – especially as the critic agent shares the same source of information as the user. Most critically (given that the aim of the application is to generate relevant stories based on original material) creators who post incorrectly presented facts appear to present poorly.

Copyright guard rail may not recognise reworded text. While character names are recognised by the guard rail, quotes are not. Again, the guard rail uses both regular expressions and n-gram analysis to detect directly copied text – but may not recognise text which has been rephrased closely. Whilst accepting this limitation (since quotes are restricted to just 6 words), I recognise that a better solution would require access to original text – which the application does not have. As noted above, however, this represents a real legal risk – not just a poor video result.

Incorrect stock image may be presented. Scenes first attempt to generate images using AI. If this fails then a free stock image is sourced (and finally a gradient image if both fail). While this ensures that rendering does not fail, the stock image search performs a relatively general text search. For example in my test short (Prim walks to the arena alone) an irrelevant artwork of fruit was presented. Again, the application recognises this as a successful render – even though the image was inappropriate. Risks increase when image generation fails and more scenes resort to using stock images. I would analyse the proportion of scenes for which stock images are used (and possibly replace these with gradients where the text match appears poor). Information about where each image was sourced is already displayed on the UI – so this data is available.