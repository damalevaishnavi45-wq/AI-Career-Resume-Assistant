# AI Career & Resume Assistant

## Project Overview

AI Career & Resume Assistant is a student-level web application that helps users (students and early-career job seekers) upload resumes, get a simple AI-driven analysis, find skill-based job matches, practice interview questions, and receive beginner-friendly career guidance.

This implementation uses Django as the backend and Groq (via Groq's official `groq` Python SDK and API) for AI-powered resume analysis, interview preparation and career guidance.

## Problem Statement

Many students struggle to convert academic projects and course work into effective resumes, identify skill gaps, and prepare for interviews. This project provides structured, beginner-friendly feedback and guidance to help students present themselves better and practise interview questions tailored to common entry-level roles.

## Objectives

- Provide a simple, secure interface for users to upload a resume (PDF)
- Extract readable text from uploaded resumes and analyze it with an LLM
- Show a resume score, detected skills and suggested improvements
- Match resumes to simple job-role templates based on skills
- Generate interview questions and career guidance tailored to the user's profile

## Key Features

- **User Registration / Login / Logout** — basic Django authentication.
- **Resume PDF Upload** — upload a PDF resume saved to `media/resumes/`.
- **Resume Analysis using Groq** — structured JSON analysis (summary, skills, strengths, gaps, score).
- **Resume Score and feedback** — a simple numeric score and textual guidance.
- **Skills, skill gaps, strengths and improvements** — parsed and presented in the UI.
- **Job Matching** — a skill-based matching algorithm implemented in `career/job_matching.py`.
- **Interview Preparation using Groq** — generates beginner-friendly interview questions in JSON and displays them.
- **Career Guidance using Groq** — structured suggestions and next steps for a student's career goals.

## Technologies Used

- Python
- Django
- HTML, CSS, JavaScript
- Bootstrap (used in templates)
- Groq API (`groq` official Python SDK) — used server-side through the `career/ai_service.py` wrapper
- `python-dotenv` for loading `.env`
- `pypdf` for PDF text extraction
- SQLite (project includes `db.sqlite3`)

Note: The project templates are server-rendered Django templates. React and Vite were listed as possible frontend technologies but this repository does not include a React/Vite app (no `package.json` or `src/` present). The README therefore reflects what is implemented.

## System Workflow

Simple flow:

User → Login → Dashboard → Select Feature (Resume Analysis / Job Matching / Interview Prep / Career Guidance) → Resume / Input → Processing (local parsing + Groq calls) → Result (displayed on page)

## Project Structure (important files & folders)

- `manage.py` — Django management entrypoint
- `requirements.txt` — Python dependencies used for the project
- `db.sqlite3` — project SQLite database (development)
- `.env` — environment variables (contains `GROQ_API_KEY`; do not commit or expose this file)
- `backend/` — Django project settings and WSGI/ASGI
  - `backend/settings.py`
  - `backend/urls.py`
- `career/` — main Django app
  - `career/views.py` — view functions for upload, analysis, interview prep, career guidance
  - `career/ai_service.py` — wrapper for Groq API calls and retry logic
  - `career/resume_parser.py` — PDF extraction (uses `pypdf` lazily)
  - `career/job_matching.py` — skill-based matching helper
  - `career/models.py` — `Resume` model
  - `career/forms.py` — upload form
  - `career/urls.py`
  - `career/tests.py` — some unit tests for forms and job matching
- `templates/` — Django templates
  - `home.html`, `upload_resume.html`, `resume_result.html`, `interview_prep.html`, `career_guidance.html`, `login.html`, `register.html`, `base.html`
- `static/css/styles.css` — shared stylesheet
- `media/resumes/` — uploaded resumes directory (runtime)

Do not modify the project structure when running the application.

## Groq API Integration

The app uses Groq's official Python SDK and chat-completions API for:

- Resume Analysis (`analyze_resume_text` in `career/ai_service.py`)
- Interview Preparation (`generate_interview_questions` in `career/ai_service.py`)
- Career Guidance (`generate_career_guidance` in `career/ai_service.py`)

The implementation loads `GROQ_API_KEY` and `GROQ_MODEL` from the process environment or project-root `.env`. The default model is `openai/gpt-oss-20b`, listed in Groq's [model documentation](https://console.groq.com/docs/models) and chat-completions rate-limit table. Requests use Groq's [chat completions API](https://console.groq.com/docs/text-chat) with JSON-object output, a 30-second timeout and no hidden SDK retries; application logic retries at most once only for temporary server/network errors. HTTP 429 responses are handled separately and are not automatically retried, to avoid wasting quota. Authentication, unavailable-model and malformed/empty responses safely use existing fallbacks. Fallback results are explicitly labeled as not AI-generated.

Interview diagnostic logs contain the configured model, an allow-listed finish reason, extraction and JSON-parse status, whether content was empty, a summary of known top-level JSON field types plus an unknown-field count, question counts by category, and allow-listed validation/outcome codes with the affected field/category/item index. They do not log completion contents, prompts, resume text, API keys, or arbitrary response fields. Other Groq request logs use error categories, status, model and exception type rather than provider error bodies.

Groq's [public rate-limit documentation](https://console.groq.com/docs/rate-limits) lists `openai/gpt-oss-20b`, but the published model table gives Developer-plan limits and does not guarantee a particular account's Free Plan entitlement or remaining limits. Check the Groq Console's model permissions and limits page for the current account. The application does not enable billing; Free Plan availability and quota remain controlled by Groq.

## Job Matching

Job matching is a simple, deterministic, skill-based matcher implemented in `career/job_matching.py`. It uses the skills detected in the resume analysis to score and suggest likely entry-level job roles. This is not a machine-learning model — it is a rule-based matching approach suitable for demonstration.

## Authentication

The project uses Django's built-in authentication for user registration, login and logout. Views providing the main features are protected with `@login_required`.

## Installation and Setup (Windows)

1. Clone the repository and open a terminal in the project root.
2. Create and activate a virtual environment (the project was developed with a `venv`):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

3. Install Python dependencies:

```powershell
python -m pip install -r requirements.txt
```

4. Ensure `.env` exists at the project root and contains your Groq key and (optionally) model. Do not commit this file; `.env` is ignored by Git.

```
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-20b
```

## Environment Variables

- `GROQ_API_KEY`: Your Groq API key. Keep it private; do not put it in source control, logs, or public places.
- `GROQ_MODEL`: Optional Groq chat-completion model ID. Defaults to `openai/gpt-oss-20b`; confirm model access and Free Plan limits in the Groq Console.

Resume uploads are limited to 5 MB, 100 PDF pages and 200,000 extracted text characters. The PDF reader also uses a bounded root-object recovery limit; extracted text is counted through pypdf's text visitor. These are practical safeguards, not a guarantee against every PDF parser CPU or memory exhaustion attack. For higher-risk deployments, PDF parsing should additionally run in a resource-limited worker/process.

## Deploying on Render

For a Render Web Service, set the **Build Command** to `bash build.sh` and the **Start Command** to `gunicorn backend.wsgi:application`. The build script installs `requirements.txt` and runs `python manage.py collectstatic --noinput`; `collectstatic` must complete successfully before Gunicorn starts so WhiteNoise can serve files from `STATIC_ROOT`. Keep the existing `ALLOWED_HOSTS`, `SECRET_KEY`, and other production environment variables configured in Render's environment settings; do not put their values in the repository.

## How to Run the Project

1. Activate the virtual environment (see steps above).
2. Apply migrations (if needed):

```powershell
python manage.py migrate
```

3. Run the development server:

```powershell
python manage.py runserver
```

4. Open `http://127.0.0.1:8000/` in your browser, register or login, and use the dashboard to access features.

## Testing

Functional tests performed during development:

- Login / Register / Logout: tested successfully
- Resume Analysis: tested successfully
- Job Matching: tested successfully
- Interview Preparation: provider behavior covered by mocked Groq SDK tests
- Career Guidance: provider behavior covered by mocked Groq SDK tests
- Groq live generation requires a locally configured key and available account quota; it is not exercised by the automated test suite.

## Limitations

- This is a student project and not production-hardened. Notable limitations:
  - Resume parsing depends on text-based PDFs; scanned images without OCR may not parse correctly.
  - The job-matching logic is rule-based and simple — it is not a production recommender system.
  - The app stores uploaded resumes locally under `media/` and uses SQLite by default; this is suitable for demos only.
  - Groq calls depend on external API availability and account-level model permissions and rate limits. Free Plan access/limits can change and are not guaranteed by this application.

## Future Scope

- Add OCR support for scanned resumes.
- Associate uploaded resumes with `auth.User` records and add resume management UI.
- Improve job matching with a data-driven model or configurable role templates.
- Add more unit and integration tests, and CI workflow.

## Conclusion

AI Career & Resume Assistant is a compact, student-oriented project demonstrating how to combine server-side resume parsing with LLM-powered analysis and guidance. It is intended as a learning/demo project for final-year students to explore practical integrations between web apps and generative AI.

---

To run Groq-backed features, set `GROQ_API_KEY` in the project-root `.env`, optionally configure `GROQ_MODEL`, and install dependencies from `requirements.txt` in the same Python environment used to run Django.
