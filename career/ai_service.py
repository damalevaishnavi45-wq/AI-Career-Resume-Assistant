
import json
import logging
import os
import time
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

try:
    from google import genai
except Exception:
    genai = None
    logger.warning(
        "google.genai library is unavailable; "
        "Gemini calls will be disabled."
    )

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")

logger.info("GEMINI_API_KEY loaded: %s", bool(GEMINI_API_KEY))


def _summarize_exception(exception):
    """Return a short error message safe for application logs."""
    if exception is None:
        return "unknown error"

    message = str(exception)
    if len(message) > 220:
        return message[:220] + "..."

    return message


def _is_resource_exhausted_error(exception):
    """Detect Gemini quota exhaustion or HTTP 429 errors."""
    if exception is None:
        return False

    status_code = getattr(exception, "status_code", None)

    response = getattr(exception, "response", None)
    if response is not None:
        status_code = status_code or getattr(
            response, "status_code", None
        )

    if status_code == 429:
        return True

    message = str(exception).lower()

    return (
        "resource_exhausted" in message
        or "quota" in message and "exceed" in message
        or "429" in message
    )


def _get_retry_delay(exception):
    """Get a bounded retry delay, defaulting to two seconds."""
    try:
        for attribute in ("retry_after", "retry_after_seconds"):
            value = getattr(exception, attribute, None)
            if value is not None:
                try:
                    return max(1, min(int(float(value)), 10))
                except (TypeError, ValueError):
                    pass

        response = getattr(exception, "response", None)
        if response is not None:
            headers = getattr(response, "headers", {})
            if headers:
                value = (
                    headers.get("Retry-After")
                    or headers.get("retry-after")
                )
                if value is not None:
                    try:
                        return max(1, min(int(float(value)), 10))
                    except (TypeError, ValueError):
                        pass

        response_data = getattr(exception, "response_data", None)
        if isinstance(response_data, dict):
            error_data = response_data.get("error", {})
            if isinstance(error_data, dict):
                value = (
                    error_data.get("retry_after")
                    or error_data.get("retryAfter")
                )
                if value is not None:
                    try:
                        return max(1, min(int(float(value)), 10))
                    except (TypeError, ValueError):
                        pass

    except Exception:
        logger.debug("Could not extract Gemini retry delay.")

    return 2


def _is_retryable_error(exception):
    """Identify errors that may recover after a short wait."""
    if exception is None:
        return False

    if isinstance(
        exception,
        (TimeoutError, ConnectionError, OSError),
    ):
        return True

    status_code = getattr(exception, "status_code", None)

    response = getattr(exception, "response", None)
    if response is not None:
        status_code = status_code or getattr(
            response, "status_code", None
        )

    if status_code in {408, 429, 500, 502, 503, 504}:
        return True

    message = str(exception).lower()

    retry_tokens = (
        "temporarily unavailable",
        "service unavailable",
        "timeout",
        "rate limit",
        "resource_exhausted",
        "temporary outage",
        "transient",
        "temporarily down",
        "try again in a few moments",
        "429",
        "500",
        "502",
        "503",
        "504",
    )

    return any(token in message for token in retry_tokens)


def _is_non_retryable_error(exception):
    """Identify common configuration and invalid-request errors."""
    if exception is None:
        return False

    status_code = getattr(exception, "status_code", None)

    response = getattr(exception, "response", None)
    if response is not None:
        status_code = status_code or getattr(
            response, "status_code", None
        )

    if status_code in {400, 401, 403, 404}:
        return True

    message = str(exception).lower()

    if "invalid api key" in message:
        return True

    if "api key" in message and "invalid" in message:
        return True

    if "unsupported model" in message:
        return True

    if "model not found" in message:
        return True

    if "malformed" in message or "invalid request" in message:
        return True

    return False


def _call_gemini_with_retry(callable_obj, *, context="Gemini request"):
    """
    Call Gemini with limited retries.

    Quota errors stop immediately. Other temporary failures get
    at most one retry before the caller uses its fallback.
    """
    max_attempts = 2

    for attempt in range(1, max_attempts + 1):
        try:
            return callable_obj()

        except Exception as exc:
            message = _summarize_exception(exc)

            if _is_resource_exhausted_error(exc):
                logger.warning(
                    "Gemini API %s hit a quota or rate limit; "
                    "skipping further retries.",
                    context,
                )
                return None

            if not _is_retryable_error(exc):
                logger.warning(
                    "Gemini API %s failed with a non-retryable "
                    "error: %s",
                    context,
                    message,
                )
                raise

            if attempt < max_attempts:
                delay = _get_retry_delay(exc)

                logger.warning(
                    "Gemini API %s failed on attempt %d/%d; "
                    "retrying in %d seconds. Error: %s",
                    context,
                    attempt,
                    max_attempts,
                    delay,
                    message,
                )

                time.sleep(delay)
                continue

            logger.warning(
                "Gemini API %s remains unavailable after %d "
                "attempts. Fallback may be used.",
                context,
                max_attempts,
            )
            return None

    return None


def is_openai_configured():
    """Keep the existing helper name for compatibility."""
    return bool(GEMINI_API_KEY and genai)


def _build_fallback_resume_analysis(extracted_text):
    """Provide basic keyword-based feedback when Gemini is unavailable."""
    text = extracted_text.lower()

    skill_keywords = [
        "python",
        "django",
        "flask",
        "java",
        "javascript",
        "react",
        "html",
        "css",
        "sql",
        "mysql",
        "git",
        "github",
        "rest api",
        "machine learning",
        "generative ai",
        "data analysis",
        "bootstrap",
        "aws",
        "docker",
        "testing",
    ]

    skills = [
        skill for skill in skill_keywords
        if skill in text
    ]

    word_count = len(extracted_text.split())

    improvements = []

    if word_count < 100:
        improvements.append(
            "Check that the complete resume was extracted from the PDF."
        )

    if not any(term in text for term in ("project", "projects")):
        improvements.append(
            "Add a Projects section describing your work and contributions."
        )

    if not any(term in text for term in ("education", "degree", "college")):
        improvements.append(
            "Make your Education section clear and easy to find."
        )

    if not any(term in text for term in ("experience", "internship")):
        improvements.append(
            "Include relevant internship, work, or practical project experience."
        )

    if not improvements:
        improvements.append(
            "Review your resume for measurable achievements and clear bullet points."
        )

    score = min(90, 40 + len(skills) * 4)

    if word_count < 100:
        score = min(score, 35)

    return {
        "summary": (
            "Basic resume feedback generated without Gemini. "
            "AI-powered analysis is temporarily unavailable."
        ),
        "skills": skills,
        "skill_gaps": [
            "Git and GitHub, if not already demonstrated",
            "REST APIs, if not already demonstrated",
            "Testing and deployment, where relevant to your target role",
        ],
        "strengths": [
            f"Resume text was extracted ({word_count} words).",
            f"Recognized {len(skills)} technical skill keywords.",
        ],
        "improvements": improvements,
        "career_suggestions": [
            "Choose roles that match your demonstrated skills."
        ],
        "resume_score": score,
    }


def analyze_resume_text(extracted_text):
    """Analyze a resume with Gemini or use basic fallback feedback."""
    if not extracted_text or not extracted_text.strip():
        raise ValueError("No readable text was found in the uploaded PDF.")

    if not is_openai_configured():
        logger.warning(
            "Gemini is not configured; using resume-analysis fallback."
        )
        return _build_fallback_resume_analysis(extracted_text)

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)

        json_schema = """{
          "summary": "short summary of the resume",
          "skills": ["skill 1", "skill 2"],
          "skill_gaps": ["missing skill 1", "missing skill 2"],
          "strengths": ["strength 1", "strength 2"],
          "improvements": ["improvement 1", "improvement 2"],
          "career_suggestions": ["role 1", "role 2"],
          "resume_score": 85
        }"""

        prompt = (
            "Analyze this resume for a student job seeker.\n"
            "Return valid JSON only with these keys:\n"
            f"{json_schema}\n\n"
            "Keep the language simple, helpful, and beginner-friendly.\n"
            "Focus on realistic student career advice and improvement suggestions.\n"
            "Resume text:\n"
            f"{extracted_text[:15000]}"
        )

        response = _call_gemini_with_retry(
            lambda: client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config={"response_mime_type": "application/json"},
            ),
            context="resume analysis",
        )

        if response is None:
            logger.warning(
                "Gemini unavailable; using resume-analysis fallback."
            )
            return _build_fallback_resume_analysis(extracted_text)

        content = getattr(response, "text", None)

        if not content:
            logger.warning(
                "Gemini returned an empty response; using fallback."
            )
            return _build_fallback_resume_analysis(extracted_text)

        analysis = _parse_json_response(content)

        if not isinstance(analysis, dict):
            logger.warning(
                "Gemini response was not a JSON object; using fallback."
            )
            return _build_fallback_resume_analysis(extracted_text)

        try:
            score = int(analysis.get("resume_score", 0) or 0)
        except (TypeError, ValueError):
            score = 0

        return {
            "summary": analysis.get("summary") or "No summary available.",
            "skills": analysis.get("skills") or [],
            "skill_gaps": analysis.get("skill_gaps") or [],
            "strengths": analysis.get("strengths") or [],
            "improvements": analysis.get("improvements") or [],
            "career_suggestions": analysis.get("career_suggestions") or [],
            "resume_score": max(0, min(100, score)),
        }

    except Exception:
        logger.exception(
            "Resume analysis failed; using basic fallback feedback."
        )
        return _build_fallback_resume_analysis(extracted_text)


def _parse_json_response(content):
    """Parse JSON returned by Gemini, including fenced JSON responses."""
    if not content:
        return None

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        cleaned = content.strip()

        if cleaned.startswith("```"):
            cleaned = cleaned[3:]

            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]

            cleaned = cleaned.strip()

            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].lstrip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            logger.warning("Could not parse Gemini response as JSON.")
            return None


def _build_fallback_interview_questions(role, skills_text=""):
    """Return starter interview questions when Gemini is unavailable."""
    skill_tailor = ""

    if skills_text:
        skill_tailor = f" Focus on these skills: {skills_text}."

    categories = {
        "Technical": [
            {
                "question": (
                    f"How would you approach a {role} task using a simple project example?"
                ),
                "guidance": (
                    "Explain your approach, the tools you would use, "
                    "and how you would validate your solution."
                    + skill_tailor
                ),
                "key_points": [
                    "Problem approach",
                    "Tools and stack",
                    "Validation",
                    "Trade-offs",
                ],
            },
            {
                "question": (
                    "What technical skills are most important for this role, and why?"
                ),
                "guidance": (
                    "Discuss practical skills and explain how they are used."
                    + skill_tailor
                ),
                "key_points": [
                    "Core skills",
                    "Why they matter",
                    "Practical use",
                    "Continuous learning",
                ],
            },
            {
                "question": (
                    "How would you troubleshoot code that produces an unexpected result?"
                ),
                "guidance": (
                    "Describe how you reproduce the problem, inspect logs, "
                    "identify the cause, and verify the fix."
                ),
                "key_points": [
                    "Reproduce",
                    "Inspect logs",
                    "Find root cause",
                    "Verify fix",
                ],
            },
        ],
        "Project": [
            {
                "question": (
                    "Tell me about a project you have worked on or are proud of."
                ),
                "guidance": (
                    "Describe the goal, your contribution, the challenges, "
                    "and the outcome."
                ),
                "key_points": [
                    "Project goal",
                    "Your contribution",
                    "Challenges",
                    "Result",
                ],
            },
            {
                "question": (
                    "What would you improve in a project you previously built?"
                ),
                "guidance": (
                    "Explain the improvements you would prioritize and why."
                ),
                "key_points": [
                    "Improvement",
                    "Reason",
                    "Action plan",
                    "Trade-offs",
                ],
            },
        ],
        "HR": [
            {
                "question": (
                    "Why are you interested in this role, and what would you like to learn?"
                ),
                "guidance": (
                    "Explain your motivation and your realistic learning goals."
                ),
                "key_points": [
                    "Motivation",
                    "Learning goals",
                    "Role alignment",
                    "Growth",
                ],
            },
            {
                "question": (
                    "How do you work with teammates or handle feedback?"
                ),
                "guidance": (
                    "Give an example of communication, collaboration, "
                    "and learning from feedback."
                ),
                "key_points": [
                    "Collaboration",
                    "Listening",
                    "Adaptation",
                    "Team impact",
                ],
            },
        ],
    }

    return {
        "role": role,
        "categories": categories,
        "source": "fallback",
    }


def generate_interview_questions(role, resume_skills=None):
    """Generate interview questions or return starter questions as a fallback."""
    if not role:
        raise ValueError("Role is required to generate interview questions.")

    if isinstance(resume_skills, list):
        skills_text = ", ".join(str(skill) for skill in resume_skills)
    else:
        skills_text = str(resume_skills or "")

    if not is_openai_configured():
        logger.warning(
            "Gemini is not configured; using interview-question fallback."
        )
        return _build_fallback_interview_questions(role, skills_text)

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)

        json_schema = """{
          "role": "role name",
          "categories": {
            "Technical": [{"question":"","guidance":"","key_points":[]}],
            "Project": [{"question":"","guidance":"","key_points":[]}],
            "HR": [{"question":"","guidance":"","key_points":[]}]
          }
        }"""

        prompt = f"""
Generate beginner-friendly interview questions for the role '{role}'.
Return valid JSON only with this schema:
{json_schema}

Create 4-6 Technical questions, 2-4 Project questions, and 3 HR questions.
Each question needs brief answer guidance and 3-5 key points.
Keep the language simple and suitable for an entry-level student.
Tailor questions to the resume skills when appropriate.

Resume skills:
{skills_text}
"""

        response = _call_gemini_with_retry(
            lambda: client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config={"response_mime_type": "application/json"},
            ),
            context="interview question generation",
        )

        if response is None:
            return _build_fallback_interview_questions(role, skills_text)

        data = _parse_json_response(getattr(response, "text", None))

        if not isinstance(data, dict):
            logger.warning(
                "Invalid interview response; using starter questions."
            )
            return _build_fallback_interview_questions(role, skills_text)

        categories = data.get("categories")

        if not isinstance(categories, dict) or not categories:
            return _build_fallback_interview_questions(role, skills_text)

        return {
            "role": data.get("role") or role,
            "categories": categories,
        }

    except Exception:
        logger.exception(
            "Interview-question generation failed; using fallback."
        )
        return _build_fallback_interview_questions(role, skills_text)


def _build_fallback_career_guidance(goal, resume_skills=None):
    """Provide general career guidance without relying on Gemini."""
    if isinstance(resume_skills, list):
        skills = [
            str(skill) for skill in resume_skills if skill
        ]
    elif resume_skills:
        skills = [str(resume_skills)]
    else:
        skills = []

    goal_text = str(goal).strip()

    return {
        "current_skill_summary": (
            "Basic career guidance generated without Gemini. "
            "These recommendations are general rather than AI-personalized."
        ),
        "recommended_career_direction": goal_text,
        "skills_already_strong": skills[:8],
        "skills_to_improve": [
            "Git and GitHub",
            "REST APIs",
            "Testing and deployment",
        ],
        "suggested_technologies": [
            "Python",
            "Django",
            "SQL",
            "Git and GitHub",
        ],
        "suggested_projects": [
            "Build a CRUD application with Django and a database.",
            "Create a REST API and test its endpoints.",
            "Deploy a project and document its setup on GitHub.",
        ],
        "suggested_learning_roadmap": [
            "Strengthen programming fundamentals and your chosen framework.",
            "Practise APIs, databases, and automated testing.",
            "Deploy a project and document it on GitHub.",
        ],
        "entry_level_roles": [
            f"{goal_text} Intern",
            "Python Developer Intern",
            "Junior Web Developer",
        ],
        "next_steps": [
            "Complete and document a practical project.",
            "Practise technical interview questions.",
            "Apply to verified entry-level roles matching your skills.",
        ],
    }


def generate_career_guidance(goal, resume_skills=None):
    """Generate career guidance with a fallback for Gemini outages."""
    if not goal:
        raise ValueError("Career goal is required to generate guidance.")

    if not is_openai_configured():
        logger.warning(
            "Gemini is not configured; using career-guidance fallback."
        )
        return _build_fallback_career_guidance(goal, resume_skills)

    if isinstance(resume_skills, list):
        skills_text = ", ".join(str(skill) for skill in resume_skills)
    else:
        skills_text = str(resume_skills or "")

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)

        json_schema = """{
          "current_skill_summary": "short summary of current skills",
          "recommended_career_direction": "recommended direction",
          "strong_skills": ["skill 1", "skill 2"],
          "skills_to_improve": ["skill 1", "skill 2"],
          "suggested_technologies": ["tech 1", "tech 2"],
          "project_ideas": ["project 1", "project 2"],
          "learning_roadmap": ["step 1", "step 2"],
          "entry_level_roles": ["role 1", "role 2"],
          "next_steps": ["step 1", "step 2"]
        }"""

        prompt = (
            f"Provide practical, student-friendly career guidance for '{goal}'.\n"
            "Return valid JSON only using this schema:\n"
            f"{json_schema}\n\n"
            "Keep advice simple and realistic for a final-year engineering student. "
            "Do not promise jobs or salaries.\n"
            "Use the supplied skills when relevant.\n"
            f"Resume skills:\n{skills_text[:5000]}"
        )

        response = _call_gemini_with_retry(
            lambda: client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config={"response_mime_type": "application/json"},
            ),
            context="career guidance generation",
        )

        if response is None:
            logger.warning(
                "Gemini unavailable; using career-guidance fallback."
            )
            return _build_fallback_career_guidance(goal, resume_skills)

        data = _parse_json_response(getattr(response, "text", None))

        if not isinstance(data, dict):
            logger.warning(
                "Invalid career-guidance response; using fallback."
            )
            return _build_fallback_career_guidance(goal, resume_skills)

        return {
            "current_skill_summary": (
                data.get("current_skill_summary")
                or data.get("summary")
                or "No summary provided."
            ),
            "recommended_career_direction": (
                data.get("recommended_career_direction") or goal
            ),
            "skills_already_strong": (
                data.get("strong_skills")
                or data.get("skills_already_strong")
                or []
            ),
            "skills_to_improve": data.get("skills_to_improve") or [],
            "suggested_technologies": (
                data.get("suggested_technologies")
                or data.get("technologies")
                or []
            ),
            "suggested_projects": (
                data.get("project_ideas")
                or data.get("suggested_projects")
                or []
            ),
            "suggested_learning_roadmap": (
                data.get("learning_roadmap")
                or data.get("suggested_learning_roadmap")
                or []
            ),
            "entry_level_roles": data.get("entry_level_roles") or [],
            "next_steps": data.get("next_steps") or [],
        }

    except Exception:
        logger.exception(
            "Career-guidance generation failed; using fallback."
        )
        return _build_fallback_career_guidance(goal, resume_skills)
