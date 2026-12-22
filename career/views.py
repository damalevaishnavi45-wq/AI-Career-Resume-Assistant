import logging
import os
import shutil
import tempfile

from django.core.exceptions import ValidationError
from django.contrib.auth import authenticate, login, logout, get_user_model
from django.contrib.auth.decorators import login_required
from django.contrib.auth.password_validation import validate_password
from django.shortcuts import get_object_or_404, redirect, render

from .ai_service import (
    analyze_resume_text,
    generate_interview_questions,
)
from .forms import ResumeForm
from .job_matching import calculate_job_matches
from .models import Resume
from .resume_parser import PDFResourceLimitError, extract_text_from_pdf


logger = logging.getLogger(__name__)


def _ai_fallback_notice(result):
    """Explain that fallback content is not a generated AI response."""
    category = (result or {}).get('provider_error')
    if category == 'quota_exhausted':
        return 'Groq daily request quota has been reached. Basic fallback content is shown; it is not AI-generated.'
    if category == 'rate_limited':
        return 'Groq is rate-limiting requests right now. Please wait before trying again; fallback content is shown and is not AI-generated.'
    if category == 'rate_limit_or_quota':
        return 'Groq rejected the request due to a usage limit. Please check the Groq console limits; fallback content is shown and is not AI-generated.'
    if category == 'authentication':
        return 'Groq authentication failed. Please check the server API-key configuration; fallback content is shown and is not AI-generated.'
    if category == 'model_unavailable':
        return 'The configured Groq model is unavailable. Please check GROQ_MODEL; fallback content is shown and is not AI-generated.'
    if category == 'not_configured':
        return 'Groq is not configured. Basic fallback content is shown; it is not AI-generated.'
    return 'Groq could not provide an AI response. Basic fallback content is shown; it is not AI-generated.'


@login_required(login_url='login')
def home(request):
    return render(request, 'home.html')


@login_required(login_url='login')
def upload_resume(request):
    if request.method == 'POST':
        form = ResumeForm(request.POST, request.FILES)
        if form.is_valid():
            resume = form.save(commit=False)
            resume.user = request.user
            resume.save()
            # Ensure the saved file is closed so external readers can open it reliably on Windows.
            try:
                resume.resume_file.close()
            except Exception:
                pass
            # Extract text from the saved PDF using the production extractor.
            # Create an independent copy of the saved file and pass that
            # stable path to the extractor so PdfReader reads a fully
            # independent file handle (avoids reading the original upload handle).
            saved_path = getattr(resume.resume_file, 'path', None)
            extracted_text = ''
            pdf_limit_code = None
            if saved_path and os.path.exists(saved_path) and os.path.getsize(saved_path) > 0:
                tmp = None
                try:
                    tmp_f = tempfile.NamedTemporaryFile(delete=False, suffix='.pdf')
                    tmp = tmp_f.name
                    tmp_f.close()
                    shutil.copyfile(saved_path, tmp)
                    try:
                        extracted_text = extract_text_from_pdf(tmp)
                    except PDFResourceLimitError as exc:
                        pdf_limit_code = exc.code
                finally:
                    try:
                        if tmp and os.path.exists(tmp):
                            os.unlink(tmp)
                    except Exception:
                        pass

            resume.extracted_text = extracted_text or ''
            resume.save(update_fields=['extracted_text'])

            if not extracted_text or not extracted_text.strip():
                try:
                    resume.resume_file.delete(save=False)
                except Exception as exc:
                    logger.error(
                        'Failed to remove rejected uploaded PDF; exception_type=%s',
                        type(exc).__name__,
                    )
                resume.delete()

                safe_pdf_errors = {
                    'page_limit': (
                        'This PDF has more than 100 pages. Please upload a '
                        'shorter document.'
                    ),
                    'text_limit': (
                        'This PDF contains too much text to process. Please '
                        'upload a shorter or more concise resume.'
                    ),
                    'complexity_limit': (
                        'This PDF is too complex to process safely. Please '
                        'upload a simpler PDF.'
                    ),
                }
                form.add_error(
                    'resume_file',
                    safe_pdf_errors.get(
                        pdf_limit_code,
                        'We could not read any text from that PDF. Please upload '
                        'a readable PDF with text content.',
                    ),
                )
                return render(request, 'upload_resume.html', {'form': form})

            try:
                analysis = analyze_resume_text(extracted_text)
                request.session[f'resume_analysis_{resume.id}'] = analysis
                request.session['latest_resume_id'] = resume.id
                if analysis.get('source') == 'fallback':
                    request.session[f'resume_error_{resume.id}'] = _ai_fallback_notice(analysis)
            except Exception as exc:
                logger.error(
                    'Resume analysis failed; exception_type=%s',
                    type(exc).__name__,
                )
                request.session[f'resume_error_{resume.id}'] = (
                    'We could not analyze your resume right now. Please try again later.'
                )

            return redirect('resume_result', resume_id=resume.id)
    else:
        form = ResumeForm()

    return render(request, 'upload_resume.html', {'form': form})


@login_required(login_url='login')
def resume_result(request, resume_id):
    resume = get_object_or_404(Resume, id=resume_id, user=request.user)
    analysis = request.session.get(f'resume_analysis_{resume_id}')
    error_message = request.session.pop(f'resume_error_{resume_id}', None)

    if not analysis and not error_message:
        error_message = 'Resume analysis is not available for this file. Please upload a new PDF and try again.'

    return render(
        request,
        'resume_result.html',
        {'resume': resume, 'analysis': analysis, 'error_message': error_message},
    )


@login_required(login_url='login')
def job_matching(request):
    latest_resume_id = request.session.get('latest_resume_id')
    if not latest_resume_id:
        return render(
            request,
            'job_matching.html',
            {'message': 'Please upload and analyze your resume first to see job matches.'},
        )

    resume = get_object_or_404(Resume, id=latest_resume_id, user=request.user)

    analysis = request.session.get(f'resume_analysis_{latest_resume_id}')
    if not analysis:
        return render(
            request,
            'job_matching.html',
            {'message': 'Please upload and analyze your resume first to see job matches.'},
        )

    matches = calculate_job_matches(analysis)
    return render(
        request,
        'job_matching.html',
        {'analysis': analysis, 'matches': matches, 'resume_id': latest_resume_id},
    )


@login_required(login_url='login')
def interview_prep(request):
    roles = [
        'Python Developer',
        'Full Stack Developer',
        'Web Developer',
        'Software Developer',
        'Data Analyst',
        'AI/ML Developer',
    ]

    latest_resume_id = request.session.get('latest_resume_id')
    resume = None
    resume_text = ''
    if latest_resume_id:
        resume = get_object_or_404(Resume, id=latest_resume_id, user=request.user)
        resume_text = resume.extracted_text or ''

    generated = None
    error_message = None
    use_resume = False

    if request.method == 'POST':
        role = request.POST.get('role')
        use_resume = bool(request.POST.get('use_resume'))
        skills = None
        if use_resume and resume_text:
            # try to fetch skills from stored analysis
            analysis = request.session.get(f'resume_analysis_{latest_resume_id}')
            skills = analysis.get('skills') if analysis else None

        try:
            generated = generate_interview_questions(role=role, resume_skills=skills)
            request.session['last_interview_prep'] = generated
            if generated and generated.get('source') == 'fallback':
                if generated.get('provider_error') == 'truncated_response':
                    error_message = (
                        'Groq reached the completion-token limit before producing '
                        'a valid complete set. Starter questions are shown; they '
                        'are not AI-generated, and no extra generation request '
                        'was made.'
                    )
                else:
                    error_message = _ai_fallback_notice(generated)
        except Exception as exc:
            logger.error(
                'Interview prep generation failed; exception_type=%s',
                type(exc).__name__,
            )
            error_message = 'Could not generate interview questions right now. Please try again later.'

    return render(request, 'interview_prep.html', {
        'roles': roles,
        'resume': resume,
        'generated': generated,
        'error_message': error_message,
        'use_resume': use_resume,
    })


@login_required(login_url='login')
def career_guidance(request):
    roles = [
        'Python Developer',
        'Full Stack Developer',
        'Web Developer',
        'Software Developer',
        'Data Analyst',
        'AI/ML Developer',
        'Generative AI Developer',
    ]

    latest_resume_id = request.session.get('latest_resume_id')
    resume = None
    resume_text = ''
    if latest_resume_id:
        resume = get_object_or_404(Resume, id=latest_resume_id, user=request.user)
        resume_text = resume.extracted_text or ''

    guidance = None
    error_message = None
    use_resume = False

    if request.method == 'POST':
        goal = request.POST.get('goal')
        use_resume = bool(request.POST.get('use_resume'))
        skills = None
        if use_resume and resume_text:
            analysis = request.session.get(f'resume_analysis_{latest_resume_id}')
            skills = analysis.get('skills') if analysis else None

        try:
            from .ai_service import generate_career_guidance

            resume_guidance_skills = (skills or resume_text) if use_resume else None
            guidance = generate_career_guidance(goal=goal, resume_skills=resume_guidance_skills)
            request.session['last_career_guidance'] = guidance
            if guidance and guidance.get('source') == 'fallback':
                error_message = _ai_fallback_notice(guidance)
        except Exception as exc:
            logger.error(
                'Career guidance generation failed; exception_type=%s',
                type(exc).__name__,
            )
            error_message = 'Could not generate career guidance right now. Please try again later.'

    return render(request, 'career_guidance.html', {
        'roles': roles,
        'resume': resume,
        'guidance': guidance,
        'error_message': error_message,
        'use_resume': use_resume,
    })


def login_view(request):
    error = None
    if request.method == 'POST':
        username = request.POST.get('username')
        password = request.POST.get('password')
        user = authenticate(request, username=username, password=password)
        if user is not None:
            login(request, user)
            return redirect('home')
        else:
            error = 'Invalid username or password.'

    return render(request, 'login.html', {'error_message': error})


def register_view(request):
    error = None
    User = get_user_model()
    if request.method == 'POST':
        username = (request.POST.get('username') or '').strip()
        email = (request.POST.get('email') or '').strip()
        password = request.POST.get('password') or ''
        password2 = request.POST.get('password2') or ''

        if not username or not password:
            error = 'Username and password are required.'
        elif password != password2:
            error = 'Passwords do not match.'
        elif User.objects.filter(username=username).exists():
            error = 'Username is already taken.'
        elif email and User.objects.filter(email__iexact=email).exists():
            error = 'An account with this email already exists.'
        else:
            try:
                new_user = User(username=username, email=email)
                validate_password(password, user=new_user)
            except ValidationError as validation_error:
                error = ' '.join(validation_error.messages)
            else:
                user = User.objects.create_user(username=username, email=email, password=password)
                user.save()
                login(request, user)
                return redirect('home')

    return render(request, 'register.html', {'error_message': error})


@login_required(login_url='login')
def logout_view(request):
    if request.method == 'POST':
        logout(request)
    return redirect('login')
