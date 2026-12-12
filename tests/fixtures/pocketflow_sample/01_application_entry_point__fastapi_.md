# Chapter 1: Application Entry Point (FastAPI)

Welcome to the world of building web services! In this first chapter, we are going to set up the door to our entire Code Review Bot. This door is what allows the outside world (like a web browser or another application) to talk to our powerful backend logic.

This chapter introduces the **Application Entry Point**, which we will build using a framework called **FastAPI**.

## 💡 Motivation: Why Do We Need an Entry Point?

Imagine your Code Review Bot is a super-smart factory inside a building. The factory (our AI logic and workflow) is doing all the heavy lifting of reviewing code. The Application Entry Point is the **reception desk** and the **delivery system** for the factory.

**The Problem Solved:** We need a standardized, easy-to-use way for users to ask the bot to do things. Instead of directly interacting with the complex AI logic, users interact with simple web requests (like clicking a button or typing a URL).

**Concrete Example:**
A user wants to start a code review for a specific GitHub Pull Request.
Instead of needing to know how to run the complex LangGraph workflow directly, the user simply sends a request to our server: `POST /review` with the PR link. Our Entry Point handles taking that link, setting up the necessary tracking, and kicking off the background review process.

This entry point is the bridge between the outside world and our internal, complex machinery.

## 🧱 Key Concepts

### 1. FastAPI: The Engine
FastAPI is a modern, fast, and easy-to-use framework for building APIs (Application Programming Interfaces) in Python. Think of it as the engine that handles all the incoming web requests and formats the outgoing responses.

### 2. API Endpoints: The Doors
Endpoints are the specific URLs (like `/review` or `/health`) that people use to communicate with our application. Each endpoint handles a specific task.

### 3. Handling Requests and Responses
When a user hits an endpoint (e.g., `POST /review`), the Entry Point (FastAPI) receives the data (the request body) and sends back a structured response (the response body).

## 🛠️ How the Entry Point Works in Our Bot

In our project, the FastAPI application defined in `main.py` acts as the central hub. It defines all the public-facing features.

### Step-by-Step Flow: Triggering a Review

Let's see how a user request flows through our Entry Point when they want to start a review:

1. **User Action:** A user sends a request to the server, for example, `POST /review` with a GitHub PR URL.
2. **FastAPI Receives:** FastAPI receives this request and looks at the function mapped to the `/review` route (`trigger_review` in `main.py`).
3. **Input Validation:** The function first checks if the input data (the PR URL) is valid.
4. **Session Setup:** If valid, the server generates a unique `session_id` and sets up initial tracking data (what we will see in the `active_reviews` dictionary).
5. **Background Task Queueing:** Crucially, instead of waiting for the long review to finish, the server queues up the heavy lifting (`run_code_review` function) to run in the background using `BackgroundTasks`.
6. **Response Sent:** The server immediately sends a quick response back to the user, confirming that the review has started and providing them with the unique `session_id` to track progress later.

This separation is vital: the API handles the quick communication, and the background tasks handle the slow, heavy computation.

### 🗺️ Internal Flow Visualization

This diagram shows the high-level interaction between the user, FastAPI, and the background process.

```mermaid
sequenceDiagram
    participant User
    participant FastAPI as FastAPI Server
    participant DB as Active Reviews Dict
    participant Background as Background Task (run_code_review)

    User->>FastAPI: POST /review (PR URL)
    activate FastAPI
    FastAPI->>FastAPI: Validate Input & Create Session ID
    FastAPI->>DB: Create new session entry (Status: pending)
    FastAPI->>Background: Add task to run_code_review
    FastAPI-->>User: 200 OK, Session ID (pending)
    deactivate FastAPI
    Background->>Background: Start heavy processing (LangGraph)
    Background->>DB: Update session status (in_progress)
    Background->>Background: Complete processing
    Background->>DB: Update session status (completed)
```

## 💻 Implementation Details

We look at `main.py` to see exactly how this is implemented.

### 1. Defining the Request Structure

First, we need to tell FastAPI what data to expect from the user. We use Pydantic models for this.

```python
class ReviewRequest(BaseModel):
    """Request model for triggering a code review."""
    pr_url: str = Field(
        ...,
        description="Full GitHub PR URL (e.g., https://github.com/owner/repo/pull/123)",
    )
    # ... (validation logic omitted for brevity)
```
This `ReviewRequest` model ensures that any request hitting `/review` must contain a `pr_url` that looks correct, making our API much more robust.

### 2. The Core Trigger Endpoint

This is the function that actually handles the incoming request and orchestrates the workflow.

```python
@app.post("/review", response_model=ReviewResponse)
async def trigger_review(request: ReviewRequest, background_tasks: BackgroundTasks):
    # ... (Validation and Setup) ...
    
    # Queue background task
    background_tasks.add_task(
        run_code_review, request.pr_url, pr_number, session_id
    )

    return ReviewResponse(
        success=True,
        message=f"Code review started. Track progress with GET /review/{session_id}",
        session_id=session_id,
        # ... other details
    )
```
Notice how we use `background_tasks.add_task()` to hand off the heavy work to the background. This keeps our API fast and responsive!

### 3. Retrieving Status

We need endpoints to check on the status of the jobs that are running.

```python
@app.get("/review/{session_id}", response_model=ReviewStatusResponse)
async def get_review_status(session_id: str):
    """Get the status of a code review."""
    if session_id not in active_reviews:
        raise HTTPException(
            status_code=404, detail=f"Review session '{session_id}' not found"
        )

    review = active_reviews[session_id]

    return ReviewStatusResponse(
        session_id=session_id,
        status=review.get("status", "unknown"),
        # ... return other tracking details
    )
```
This endpoint simply looks up the `session_id` in our tracking dictionary (`active_reviews`) and sends back the current status.

## ✅ Conclusion

We have successfully built the **Application Entry Point** using FastAPI. This layer is responsible for:
1. Receiving external requests (HTTP requests).
2. Validating the input.
3. Orchestrating the start of long-running background processes.
4. Providing status updates to the user.

This structure ensures our complex AI logic runs reliably without blocking the user experience.

Next, we will dive into the complex brain of our bot: how the actual code review workflow is executed using LangGraph!

[Workflow Execution (LangGraph Core)](02_workflow_execution__langgraph_core_.md)

---

Generated by [AI Codebase Knowledge Builder](https://github.com/The-Pocket/Tutorial-Codebase-Knowledge)