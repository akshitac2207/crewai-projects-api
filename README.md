# CrewAI Projects API

A FastAPI backend that runs 5 CrewAI projects (Crews and Flows) on free tools: Groq (LLM) and Serper (web search).
The route number matches the project number.

| Route | Project | Type | What to send as `input` |
|-------|---------|------|-------------------------|
| `POST /agent1` | Blog Post Crew | Crew, sequential (Researcher → Analyst → Writer → Editor) | A blog topic, e.g. `AI in farming` |
| `POST /agent3` | Meeting Notes Crew | Crew, parallel tasks (`async_execution=True`) | A meeting transcript |
| `POST /agent5` | Customer Support Flow | Flow with `@router` and `or_` | A customer support ticket |
| `POST /agent6` | Resume Screening Flow | Flow with `@router` and a Summary Crew | `JOB DESCRIPTION: ... RESUME: ...` |
| `POST /agent8` | Content Repurposing Flow | Flow + 3 Crews joined with `and_` | Article text or an article URL |

## Request and response

Every route is a `POST` request with a JSON body:

```json
{"input": "AI in farming"}
```

and returns:

```json
{"output": "..."}
```

Example with curl:

```bash
curl -X POST https://<your-backend-url>/agent5 \
  -H "Content-Type: application/json" \
  -d '{"input": "I was charged twice for my subscription this month. Please refund the extra payment."}'
```

Interactive docs (try every route in the browser): `https://<your-backend-url>/docs`

## Run locally

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```
GROQ_API_KEY=your_groq_key
SERPER_API_KEY=your_serper_key
GROQ_MODEL=groq/openai/gpt-oss-120b
```

Then start the server:

```bash
uvicorn app:app --reload
```

Open http://127.0.0.1:8000/docs.

## Deploy on Render (free)

1. New → Web Service → connect this GitHub repo.
2. Build command: `pip install -r requirements.txt`
3. Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
4. Environment variables: `GROQ_API_KEY`, `SERPER_API_KEY`, `GROQ_MODEL=groq/openai/gpt-oss-120b`

Notes:
- On Render's free plan the server sleeps after 15 minutes without traffic, so the first request can take about a minute to wake it.
- A crew run takes 20 seconds to 3 minutes. If Groq's free tier returns a rate-limit error, wait a minute and retry.
