# ============================================================
# CrewAI Projects - FastAPI backend
# Routes  : POST /agent1, /agent3, /agent5, /agent6, /agent8
#           (route number = project number)
# Request : {"input": "..."}      Response : {"output": "..."}
# Run     : uvicorn app:app --host 0.0.0.0 --port 8000
# ============================================================

import os
import re
import json
import time
import threading
from dotenv import load_dotenv
from pydantic import BaseModel
from fastapi import FastAPI, HTTPException

from crewai import Agent, Task, Crew, Process, LLM
from crewai.flow.flow import Flow, start, listen, router, or_, and_
from crewai_tools import SerperDevTool, ScrapeWebsiteTool

# ✅ Fix for Groq + CrewAI cache_breakpoint issue
import crewai.llms.cache as crewai_cache
crewai_cache.mark_cache_breakpoint = lambda msg: msg

load_dotenv()

# No interactive tracing prompts / telemetry on a server
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

llm = LLM(
    model=os.getenv("GROQ_MODEL", "groq/openai/gpt-oss-120b"),
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.3
)


# ✅ Groq free tier allows ~8000 tokens per minute. When the limit is hit,
# wait as long as Groq asks ("try again in Xs") and continue the same step.
_original_llm_call = LLM.call


def _call_with_rate_limit_wait(self, *args, **kwargs):
    for attempt in range(6):
        try:
            return _original_llm_call(self, *args, **kwargs)
        except Exception as e:
            message = str(e)
            if "rate limit" not in message.lower() and "ratelimit" not in message.lower():
                raise
            match = re.search(r"try again in ([\d.]+)s", message)
            wait_seconds = float(match.group(1)) + 2 if match else 30
            print(f"⏳ Groq rate limit reached, waiting {wait_seconds:.0f}s (attempt {attempt + 1})")
            time.sleep(min(wait_seconds, 65))
    return _original_llm_call(self, *args, **kwargs)


LLM.call = _call_with_rate_limit_wait

search_tool = SerperDevTool()


# ============================================================
# Project 01 - Blog Post Crew  (Crew, Sequential)
# topic -> Researcher -> Analyst -> Writer -> Editor -> blog post
# ============================================================

researcher = Agent(
    role="Senior Research Agent",
    goal="Research the topic and collect accurate, useful information.",
    backstory=(
        "You are an expert researcher. You collect key facts, trends, "
        "examples, and references from reliable sources."
    ),
    llm=llm,
    verbose=True
)

analyst = Agent(
    role="Content Analyst Agent",
    goal="Analyze the research and extract the most important insights.",
    backstory=(
        "You are an expert content strategist. You convert raw research "
        "into structured insights, key points, and a clear content outline."
    ),
    llm=llm,
    verbose=True
)

writer = Agent(
    role="Blog Writer Agent",
    goal="Write a beginner-friendly blog post from the analyzed insights.",
    backstory=(
        "You are a clear and practical blog writer. You explain complex "
        "topics in simple language with examples."
    ),
    llm=llm,
    verbose=True
)

editor = Agent(
    role="Editor Agent",
    goal="Improve clarity, grammar, flow, and final presentation.",
    backstory=(
        "You are an experienced editor. You polish content and make it "
        "easy to read, structured, and professional."
    ),
    llm=llm,
    verbose=True
)


def web_search(topic: str) -> str:
    """Runs the Serper web search directly (more reliable than letting the model call the tool)."""
    try:
        return str(search_tool.run(search_query=topic))[:2500]
    except Exception as e:
        return f"(Web search unavailable: {e}. Use your own knowledge.)"


def build_blog_crew(topic: str):
    search_results = web_search(topic)

    research_task = Task(
        description=(
            f"Research the topic: {topic}. "
            "Collect important facts, use cases, beginner-friendly examples, "
            "and useful references.\n\n"
            f"WEB SEARCH RESULTS (from Serper):\n{search_results}"
        ),
        expected_output=(
            "A structured research summary with key facts, examples, "
            "use cases, and references."
        ),
        agent=researcher
    )

    analysis_task = Task(
        description=(
            f"Analyze the research for the topic: {topic}. "
            "Create a clear blog outline with key sections and main points."
        ),
        expected_output=(
            "A blog outline with introduction, main sections, examples, "
            "and conclusion."
        ),
        agent=analyst,
        context=[research_task]
    )

    writing_task = Task(
        description=(
            f"Write a complete beginner-friendly blog post (about 600 words) on: {topic}. "
            "Use the outline and research. Keep it simple, structured, "
            "and practical."
        ),
        expected_output=(
            "A complete blog post in markdown with title, introduction, headings, "
            "examples, and conclusion."
        ),
        agent=writer,
        context=[research_task, analysis_task]
    )

    editing_task = Task(
        description=(
            "Review and improve the blog post. Fix grammar, improve flow, "
            "make it more readable, and add a strong final summary. "
            "Return ONLY the final blog post in markdown."
        ),
        expected_output="Final polished blog post in markdown, ready to publish.",
        agent=editor,
        context=[writing_task]
    )

    crew = Crew(
        agents=[researcher, analyst, writer, editor],
        tasks=[research_task, analysis_task, writing_task, editing_task],
        process=Process.sequential,
        verbose=True
    )

    return crew


def run_blog_crew(topic: str) -> str:
    result = build_blog_crew(topic).kickoff()
    return str(result.raw)


# ============================================================
# Project 03 - Meeting Notes Crew  (Crew, Parallel tasks)
# transcript -> [Summarizer | Action Finder | Decision Logger]
#            (async_execution=True) -> Formatter -> notes
# ============================================================

summarizer = Agent(
    role="Meeting Summarizer Agent",
    goal="Summarize the meeting in exactly 5 short lines.",
    backstory=(
        "You are an executive assistant who writes crisp meeting summaries "
        "that busy people can read in 20 seconds."
    ),
    llm=llm,
    verbose=True
)

action_finder = Agent(
    role="Action Item Finder Agent",
    goal="Find every action item with its owner and due date.",
    backstory=(
        "You are a project manager. You never miss a task that someone "
        "agreed to do, and you always note who owns it and when it is due."
    ),
    llm=llm,
    verbose=True
)

decision_logger = Agent(
    role="Decision Logger Agent",
    goal="List every decision that was made in the meeting.",
    backstory=(
        "You are a careful note-taker who records final decisions, "
        "not discussions or ideas that were only suggested."
    ),
    llm=llm,
    verbose=True
)

formatter = Agent(
    role="Notes Formatter Agent",
    goal="Combine the summary, action items and decisions into clean meeting notes.",
    backstory=(
        "You are a documentation expert. You turn rough notes into a neat, "
        "well-structured markdown document."
    ),
    llm=llm,
    verbose=True
)


def build_meeting_crew(transcript: str):
    summary_task = Task(
        description=(
            "Read this meeting transcript and write a 5-line summary.\n\n"
            f"TRANSCRIPT:\n{transcript}"
        ),
        expected_output="Exactly 5 bullet lines summarizing the meeting.",
        agent=summarizer,
        async_execution=True
    )

    action_task = Task(
        description=(
            "Read this meeting transcript and list every action item. "
            "For each one give: task, owner, due date (write 'Not set' if missing).\n\n"
            f"TRANSCRIPT:\n{transcript}"
        ),
        expected_output="A markdown table with columns: Task | Owner | Due date.",
        agent=action_finder,
        async_execution=True
    )

    decision_task = Task(
        description=(
            "Read this meeting transcript and list every decision that was made.\n\n"
            f"TRANSCRIPT:\n{transcript}"
        ),
        expected_output="A bullet list of decisions made in the meeting.",
        agent=decision_logger,
        async_execution=True
    )

    format_task = Task(
        description=(
            "Combine the summary, action items and decisions into final meeting notes. "
            "Use these headings: ## Summary, ## Action Items, ## Decisions. "
            "Do not invent anything that is not in the inputs."
        ),
        expected_output="Final meeting notes in markdown with the three headings.",
        agent=formatter,
        context=[summary_task, action_task, decision_task]   # waits for all three
    )

    crew = Crew(
        agents=[summarizer, action_finder, decision_logger, formatter],
        tasks=[summary_task, action_task, decision_task, format_task],
        process=Process.sequential,
        verbose=True
    )

    return crew


def run_meeting_crew(transcript: str) -> str:
    result = build_meeting_crew(transcript[:12000]).kickoff()
    return str(result.raw)


# ============================================================
# Project 05 - Customer Support Flow  (Flow, Router)
# receive_ticket -> categorize_ticket -> route_by_category
# -> handle_billing / handle_access / handle_other -> resolve_ticket (or_)
# ============================================================

CATEGORIES = ["billing", "account_access", "technical", "feature_request"]


class TicketState(BaseModel):
    ticket_text: str = ""
    category: str = ""
    priority: str = ""
    team: str = ""
    resolution: str = ""


support_agent = Agent(
    role="Customer Support Agent",
    goal="Write a helpful, polite reply that resolves the customer's ticket.",
    backstory=(
        "You are a friendly senior support agent. You give clear next steps "
        "and never promise things you cannot do."
    ),
    llm=llm,
    verbose=True
)


class CustomerSupportFlow(Flow[TicketState]):

    @start()
    def receive_ticket(self):
        print("📩 Ticket received")

    @listen(receive_ticket)
    def categorize_ticket(self):
        # Direct LLM call (no agent needed for a simple label)
        prompt = (
            "Classify this customer support ticket into exactly ONE category: "
            f"{', '.join(CATEGORIES)}.\n"
            "Reply with only the category word, nothing else.\n\n"
            f"Ticket: {self.state.ticket_text}"
        )
        response = str(llm.call(prompt)).strip().lower()

        category = "technical"
        for c in CATEGORIES:
            if c in response.replace(" ", "_"):
                category = c
                break
        self.state.category = category

    @router(categorize_ticket)
    def route_by_category(self):
        if self.state.category == "billing":
            return "billing"
        elif self.state.category == "account_access":
            return "account_access"
        else:
            return "other"          # technical, feature_request

    @listen("billing")
    def handle_billing(self):
        self.state.priority = "high"
        self.state.team = "Billing Team"

    @listen("account_access")
    def handle_access(self):
        self.state.priority = "high"
        self.state.team = "Account Security Team"

    @listen("other")
    def handle_other(self):
        if self.state.category == "technical":
            self.state.priority = "medium"
            self.state.team = "Technical Support Team"
        else:
            self.state.priority = "low"
            self.state.team = "Product Team"

    @listen(or_(handle_billing, handle_access, handle_other))
    def resolve_ticket(self):
        reply_task = Task(
            description=(
                f"Ticket category: {self.state.category}\n"
                f"Assigned team: {self.state.team}\n"
                f"Ticket: {self.state.ticket_text}\n\n"
                "Write a short reply email to the customer that acknowledges the issue, "
                "gives clear next steps, and mentions which team is handling it."
            ),
            expected_output="A short, polite reply email (under 150 words).",
            agent=support_agent
        )

        crew = Crew(agents=[support_agent], tasks=[reply_task], process=Process.sequential, verbose=True)
        self.state.resolution = str(crew.kickoff().raw)
        return self.state.resolution


def run_support_flow(ticket_text: str) -> str:
    flow = CustomerSupportFlow()
    flow.kickoff(inputs={"ticket_text": ticket_text})
    s = flow.state
    return (
        f"Category: {s.category}\n"
        f"Priority: {s.priority}\n"
        f"Routed to: {s.team}\n\n"
        f"Reply to customer:\n{s.resolution}"
    )


# ============================================================
# Project 06 - Resume Screening Flow  (Flow, Router)
# load_resume -> score_resume (0-10) -> check_score
# -> "shortlist": Summary Crew   |   "reject": draft_rejection
# -> save_results (or_)
# ============================================================

SHORTLIST_SCORE = 7


class ResumeState(BaseModel):
    job_description: str = ""
    resume_text: str = ""
    score: int = 0
    score_reason: str = ""
    decision: str = ""
    summary: str = ""
    rejection_email: str = ""
    result: str = ""


hiring_analyst = Agent(
    role="Hiring Analyst Agent",
    goal="Explain a candidate's strengths and gaps against the job description.",
    backstory=(
        "You are an experienced technical recruiter. You give fair, "
        "evidence-based summaries a hiring manager can act on quickly."
    ),
    llm=llm,
    verbose=True
)


class ResumeScreeningFlow(Flow[ResumeState]):

    @start()
    def load_resume(self):
        # Keep prompts small for the free Groq tier
        self.state.resume_text = self.state.resume_text[:6000]
        self.state.job_description = self.state.job_description[:3000]

    @listen(load_resume)
    def score_resume(self):
        # Direct LLM call, score 0 to 10
        prompt = (
            "You are screening a resume for a job.\n\n"
            f"JOB DESCRIPTION:\n{self.state.job_description}\n\n"
            f"RESUME:\n{self.state.resume_text}\n\n"
            "Score how well the resume matches the job from 0 to 10. "
            'Reply ONLY with JSON like: {"score": 7, "reason": "one sentence"}'
        )
        response = str(llm.call(prompt))

        try:
            data = json.loads(re.search(r"\{.*\}", response, re.S).group())
            score = int(data.get("score", 0))
            reason = str(data.get("reason", ""))
        except Exception:
            numbers = re.findall(r"\b(10|[0-9])\b", response)
            score = int(numbers[0]) if numbers else 0
            reason = response[:200]

        self.state.score = max(0, min(10, score))
        self.state.score_reason = reason

    @router(score_resume)
    def check_score(self):
        if self.state.score >= SHORTLIST_SCORE:
            return "shortlist"
        return "reject"

    @listen("shortlist")
    def summary_crew(self):
        self.state.decision = "Shortlisted"

        summary_task = Task(
            description=(
                f"JOB DESCRIPTION:\n{self.state.job_description}\n\n"
                f"RESUME:\n{self.state.resume_text}\n\n"
                "Write a short candidate summary for the hiring manager."
            ),
            expected_output=(
                "Markdown with three headings: Strengths (3 bullets), "
                "Gaps (2 bullets), Interview questions (2 bullets)."
            ),
            agent=hiring_analyst
        )

        crew = Crew(agents=[hiring_analyst], tasks=[summary_task], process=Process.sequential, verbose=True)
        self.state.summary = str(crew.kickoff().raw)

    @listen("reject")
    def draft_rejection(self):
        self.state.decision = "Rejected"

        # Direct LLM call for a polite email
        prompt = (
            "Write a short, polite rejection email (under 100 words) to the candidate "
            "below. Thank them, do not list weaknesses, and encourage them to apply again.\n\n"
            f"Candidate resume (for their name):\n{self.state.resume_text[:1500]}"
        )
        self.state.rejection_email = str(llm.call(prompt)).strip()

    @listen(or_(summary_crew, draft_rejection))
    def save_results(self):
        details = self.state.summary or self.state.rejection_email
        self.state.result = (
            f"Score: {self.state.score}/10\n"
            f"Decision: {self.state.decision}\n"
            f"Reason: {self.state.score_reason}\n\n"
            f"{details}"
        )
        return self.state.result


def run_resume_flow(text: str) -> str:
    # Input format: "JOB DESCRIPTION: ... RESUME: ..."
    parts = re.split(r"resume\s*:", text, maxsplit=1, flags=re.I)
    if len(parts) == 2:
        job_description = re.sub(r"^\s*job\s*description\s*:", "", parts[0], flags=re.I).strip()
        resume_text = parts[1].strip()
    else:
        job_description = "General software / AI role. Judge overall skills and experience."
        resume_text = text

    flow = ResumeScreeningFlow()
    flow.kickoff(inputs={"job_description": job_description, "resume_text": resume_text})
    return flow.state.result


# ============================================================
# Project 08 - Content Repurposing Flow  (Flow + Crews, and_)
# load_article -> extract_points
# -> LinkedIn Crew | Twitter Crew | Newsletter Crew -> publish_pack (and_)
# ============================================================

class ContentState(BaseModel):
    source: str = ""
    article_text: str = ""
    key_points: str = ""
    linkedin_post: str = ""
    twitter_thread: str = ""
    newsletter: str = ""
    result: str = ""


linkedin_writer = Agent(
    role="LinkedIn Content Writer",
    goal="Turn key points into an engaging LinkedIn post.",
    backstory="You write professional LinkedIn posts with a strong opening hook and a clear takeaway.",
    llm=llm,
    verbose=True
)

twitter_writer = Agent(
    role="Twitter Thread Writer",
    goal="Turn key points into a punchy 6-tweet thread.",
    backstory="You write viral, easy-to-read tweet threads. Every tweet is under 280 characters.",
    llm=llm,
    verbose=True
)

newsletter_writer = Agent(
    role="Newsletter Writer",
    goal="Turn key points into a short email newsletter section.",
    backstory="You write friendly newsletters that readers actually open: a short intro and scannable bullets.",
    llm=llm,
    verbose=True
)


def run_single_agent_crew(agent, description, expected_output) -> str:
    """Small helper: a crew with one agent and one task."""
    task = Task(description=description, expected_output=expected_output, agent=agent)
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=True)
    return str(crew.kickoff().raw)


class ContentRepurposingFlow(Flow[ContentState]):

    @start()
    def load_article(self):
        # URL or pasted article text
        source = self.state.source.strip()
        if source.startswith("http") and " " not in source:
            self.state.article_text = str(ScrapeWebsiteTool(website_url=source).run())
        else:
            self.state.article_text = source
        self.state.article_text = self.state.article_text[:8000]

    @listen(load_article)
    def extract_points(self):
        # Direct LLM call
        prompt = (
            "Extract the 5 most important key points from this article as short bullets. "
            "Keep facts and numbers exactly as written.\n\n"
            f"ARTICLE:\n{self.state.article_text}"
        )
        self.state.key_points = str(llm.call(prompt)).strip()

    # ----- These three run side by side after extract_points -----
    @listen(extract_points)
    def linkedin_crew(self):
        self.state.linkedin_post = run_single_agent_crew(
            linkedin_writer,
            f"Write a LinkedIn post from these key points:\n{self.state.key_points}",
            "A LinkedIn post of about 150 words that starts with a hook and ends with a question.",
        )

    @listen(extract_points)
    def twitter_crew(self):
        self.state.twitter_thread = run_single_agent_crew(
            twitter_writer,
            f"Write a tweet thread from these key points:\n{self.state.key_points}",
            "Exactly 6 numbered tweets (1/6 ... 6/6), each under 280 characters.",
        )

    @listen(extract_points)
    def newsletter_crew(self):
        self.state.newsletter = run_single_agent_crew(
            newsletter_writer,
            f"Write a newsletter section from these key points:\n{self.state.key_points}",
            "A subject line, a 2-3 sentence intro, and 3 bullet points.",
        )

    # ----- Runs only when ALL three crews are done -----
    @listen(and_(linkedin_crew, twitter_crew, newsletter_crew))
    def publish_pack(self):
        self.state.result = (
            f"=== LINKEDIN POST ===\n{self.state.linkedin_post}\n\n"
            f"=== TWITTER THREAD ===\n{self.state.twitter_thread}\n\n"
            f"=== NEWSLETTER ===\n{self.state.newsletter}"
        )
        return self.state.result


def run_content_flow(source: str) -> str:
    flow = ContentRepurposingFlow()
    flow.kickoff(inputs={"source": source})
    return flow.state.result


# ============================================================
# FastAPI app
# ============================================================

app = FastAPI(
    title="CrewAI Projects API",
    description="5 CrewAI projects (Crews and Flows). POST {\"input\": \"...\"} -> {\"output\": \"...\"}",
)


class AgentInput(BaseModel):
    input: str


class AgentOutput(BaseModel):
    output: str


# Agents are shared, so requests take turns (also keeps us under Groq's free-tier limit)
agent_lock = threading.Lock()


def run_agent(func, text: str) -> AgentOutput:
    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="'input' must not be empty")
    try:
        with agent_lock:
            return AgentOutput(output=func(text.strip()))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent failed: {str(e)[:500]}")


@app.get("/")
def home():
    return {
        "message": "CrewAI Projects API - send POST requests with JSON {\"input\": \"...\"}",
        "routes": {
            "/agent1": "Blog Post Crew - input: a blog topic",
            "/agent3": "Meeting Notes Crew - input: a meeting transcript",
            "/agent5": "Customer Support Flow - input: a support ticket",
            "/agent6": "Resume Screening Flow - input: 'JOB DESCRIPTION: ... RESUME: ...'",
            "/agent8": "Content Repurposing Flow - input: article text or URL",
        },
        "docs": "/docs",
    }


# Plain `def` (not async): FastAPI runs these in a thread, which CrewAI needs.
@app.post("/agent1", response_model=AgentOutput)
def agent1(body: AgentInput):
    return run_agent(run_blog_crew, body.input)


@app.post("/agent3", response_model=AgentOutput)
def agent3(body: AgentInput):
    return run_agent(run_meeting_crew, body.input)


@app.post("/agent5", response_model=AgentOutput)
def agent5(body: AgentInput):
    return run_agent(run_support_flow, body.input)


@app.post("/agent6", response_model=AgentOutput)
def agent6(body: AgentInput):
    return run_agent(run_resume_flow, body.input)


@app.post("/agent8", response_model=AgentOutput)
def agent8(body: AgentInput):
    return run_agent(run_content_flow, body.input)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
