from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse

from . import ai_service
from .forms import ResumeForm
from .job_matching import calculate_job_matches
from .models import Resume
from .resume_parser import extract_text_from_pdf


import os
import shutil
import tempfile


class GeminiInterviewGenerationTests(TestCase):
    def _fake_genai(self, generate_content_side_effect=None):
        class FakeClientError(Exception):
            def __init__(self, message='bad request', status_code=None):
                super().__init__(message)
                self.status_code = status_code

        class FakeServerError(Exception):
            pass

        client = MagicMock()
        client.models.generate_content.side_effect = generate_content_side_effect

        fake_genai = SimpleNamespace(
            Client=MagicMock(return_value=client),
            errors=SimpleNamespace(
                ClientError=FakeClientError,
                ServerError=FakeServerError,
            ),
        )
        return fake_genai, client

    @patch.object(ai_service, 'GEMINI_API_KEY', 'test-key')
    @patch.object(ai_service, 'GEMINI_MODEL', 'gemini-3.5-flash')
    @patch.object(ai_service, 'genai')
    def test_uses_supported_gemini_model_name(self, fake_genai):
        response = SimpleNamespace(text='{"summary":"Strong Python candidate","skills":["Python","Django"],"skill_gaps":[],"strengths":[],"improvements":[],"career_suggestions":[],"resume_score":88}')
        fake_genai.Client.return_value.models.generate_content.return_value = response
        fake_genai.errors = SimpleNamespace(
            ClientError=type('ClientError', (Exception,), {}),
            ServerError=type('ServerError', (Exception,), {}),
        )

        ai_service.analyze_resume_text('Python developer with Django and SQL experience.')

        self.assertEqual(fake_genai.Client.return_value.models.generate_content.call_args.kwargs['model'], 'gemini-3.5-flash')

    @patch.object(ai_service, 'GEMINI_API_KEY', 'test-key')
    @patch.object(ai_service, 'GEMINI_MODEL', 'gemini-3.5-flash')
    @patch.object(ai_service, 'genai')
    def test_generates_interview_questions_successfully(self, fake_genai):
        response = SimpleNamespace(text='{"role":"Python Developer","categories":{"Technical":[{"question":"What is Python?","guidance":"Explain clearly.","key_points":["syntax","logic"]}],"Project":[{"question":"Tell me about a project.","guidance":"Show impact.","key_points":["role","result"]}],"HR":[{"question":"Why do you want this role?","guidance":"Be honest.","key_points":["motivation","learning"]}]}}')
        fake_genai.Client.return_value.models.generate_content.return_value = response
        fake_genai.errors = SimpleNamespace(
            ClientError=type('ClientError', (Exception,), {'__init__': lambda self, message='x', status_code=None: setattr(self, 'status_code', status_code) or Exception.__init__(self, message)}),
            ServerError=type('ServerError', (Exception,), {}),
        )

        result = ai_service.generate_interview_questions('Python Developer', ['Python', 'Django'])

        self.assertEqual(result['role'], 'Python Developer')
        self.assertIn('Technical', result['categories'])
        self.assertEqual(result['categories']['Technical'][0]['question'], 'What is Python?')

    @patch.object(ai_service, 'GEMINI_API_KEY', 'test-key')
    @patch.object(ai_service, 'GEMINI_MODEL', 'gemini-3.5-flash')
    @patch.object(ai_service, 'genai')
    def test_retries_transient_failure_then_succeeds(self, fake_genai):
        response = SimpleNamespace(text='{"role":"Python Developer","categories":{"Technical":[{"question":"Explain lists.","guidance":"Keep it concise.","key_points":["list operations"]}],"Project":[],"HR":[]}}')
        fake_genai.Client.return_value.models.generate_content.side_effect = [
            RuntimeError('temporary outage'),
            response,
        ]
        fake_genai.errors = SimpleNamespace(
            ClientError=type('ClientError', (Exception,), {}),
            ServerError=type('ServerError', (Exception,), {}),
        )

        result = ai_service.generate_interview_questions('Python Developer')

        self.assertEqual(result['role'], 'Python Developer')
        self.assertEqual(fake_genai.Client.return_value.models.generate_content.call_count, 2)

    @patch.object(ai_service, 'GEMINI_API_KEY', 'test-key')
    @patch.object(ai_service, 'GEMINI_MODEL', 'gemini-3.5-flash')
    @patch.object(ai_service, 'genai')
    def test_returns_fallback_for_authentication_or_quota_errors(self, fake_genai):
        class FakeClientError(Exception):
            status_code = 401

        fake_genai.Client.return_value.models.generate_content.side_effect = FakeClientError('invalid key')
        fake_genai.errors = SimpleNamespace(
            ClientError=FakeClientError,
            ServerError=type('ServerError', (Exception,), {}),
        )

        result = ai_service.generate_interview_questions('AI/ML Developer')

        self.assertEqual(result['role'], 'AI/ML Developer')
        self.assertIn('Technical', result['categories'])
        self.assertEqual(result.get('source'), 'fallback')

    @patch.object(ai_service, 'GEMINI_API_KEY', 'test-key')
    @patch.object(ai_service, 'GEMINI_MODEL', 'gemini-3.5-flash')
    @patch.object(ai_service, 'genai')
    def test_empty_response_falls_back_to_default(self, fake_genai):
        response = SimpleNamespace(text='{"role":"Software Developer","categories":{}}')
        fake_genai.Client.return_value.models.generate_content.return_value = response
        fake_genai.errors = SimpleNamespace(
            ClientError=type('ClientError', (Exception,), {}),
            ServerError=type('ServerError', (Exception,), {}),
        )

        result = ai_service.generate_interview_questions('Software Developer')

        self.assertEqual(result['role'], 'Software Developer')
        self.assertIn('Technical', result['categories'])
        self.assertEqual(result.get('source'), 'fallback')

    @patch.object(ai_service, 'GEMINI_API_KEY', 'test-key')
    @patch.object(ai_service, 'GEMINI_MODEL', 'gemini-3.5-flash')
    @patch.object(ai_service, 'genai')
    def test_returns_fallback_when_retries_are_exhausted(self, fake_genai):
        class FakeServerError(Exception):
            pass

        fake_genai.Client.return_value.models.generate_content.side_effect = [
            FakeServerError('server down'),
            FakeServerError('server down'),
        ]
        fake_genai.errors = SimpleNamespace(
            ClientError=type('ClientError', (Exception,), {}),
            ServerError=FakeServerError,
        )

        result = ai_service.generate_interview_questions('Data Analyst')

        self.assertEqual(result['role'], 'Data Analyst')
        self.assertIn('Technical', result['categories'])
        self.assertTrue(result.get('source') == 'fallback' or 'fallback' in str(result.get('source', '')))


class ResumeFormTests(TestCase):
    def test_requires_a_resume_file(self):
        form = ResumeForm(data={}, files={})

        self.assertFalse(form.is_valid())
        self.assertIn('resume_file', form.errors)

    def test_rejects_non_pdf_files(self):
        form = ResumeForm(
            files={'resume_file': SimpleUploadedFile('resume.txt', b'hello world', content_type='text/plain')}
        )

        self.assertFalse(form.is_valid())
        self.assertIn('resume_file', form.errors)

    def test_rejects_large_pdf_files(self):
        large_pdf = b'%PDF-1.4\n' + (b'x' * (6 * 1024 * 1024))
        form = ResumeForm(
            files={'resume_file': SimpleUploadedFile('resume.pdf', large_pdf, content_type='application/pdf')}
        )

        self.assertFalse(form.is_valid())
        self.assertIn('resume_file', form.errors)


class JobMatchingTests(TestCase):
    def test_calculates_job_matches_from_resume_skills(self):
        analysis = {'skills': ['Python', 'SQL', 'Django', 'HTML', 'CSS', 'JavaScript']}

        matches = calculate_job_matches(analysis)

        self.assertTrue(matches)
        self.assertIn('Python Developer', [job['job_role'] for job in matches])
        self.assertIn('Full Stack Developer', [job['job_role'] for job in matches])
        self.assertGreater(matches[0]['match_percentage'], 0)

    def test_returns_empty_list_for_missing_skills(self):
        analysis = {'skills': []}

        matches = calculate_job_matches(analysis)

        self.assertEqual(matches, [])


class ResumeOwnershipTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user(
            username='owner',
            password='test-password-123',
        )
        self.other_user = get_user_model().objects.create_user(
            username='other',
            password='test-password-456',
        )
        self.resume = Resume.objects.create(
            user=self.user,
            resume_file=SimpleUploadedFile(
                'owner.pdf',
                b'%PDF-1.4\nowner resume',
                content_type='application/pdf',
            ),
            extracted_text='Python Django SQL',
        )

    def test_owner_can_access_resume_result(self):
        self.client.force_login(self.user)
        response = self.client.get(
            reverse('resume_result', kwargs={'resume_id': self.resume.id})
        )
        self.assertEqual(response.status_code, 200)

    def test_other_user_cannot_access_resume_result(self):
        self.client.force_login(self.other_user)
        response = self.client.get(
            reverse('resume_result', kwargs={'resume_id': self.resume.id})
        )
        self.assertEqual(response.status_code, 404)

    def test_new_upload_is_associated_with_logged_in_user(self):
        self.client.force_login(self.user)
        upload = SimpleUploadedFile(
            'new.pdf',
            b'%PDF-1.4\nnot enough text for extraction',
            content_type='application/pdf',
        )
        response = self.client.post(reverse('upload_resume'), {'resume_file': upload})
        self.assertIn(response.status_code, (200, 302))
        newest_resume = Resume.objects.filter(user=self.user).order_by('-id').first()
        self.assertIsNotNone(newest_resume)

    def test_nonexistent_resume_id_returns_404(self):
        self.client.force_login(self.user)
        response = self.client.get('/resume-result/999999999/')
        self.assertEqual(response.status_code, 404)

    def test_invalid_resume_id_returns_404(self):
        self.client.force_login(self.user)
        response = self.client.get('/resume-result/not-a-number/')
        self.assertEqual(response.status_code, 404)

    def test_missing_resume_id_returns_404(self):
        self.client.force_login(self.user)
        response = self.client.get('/resume-result/')
        self.assertEqual(response.status_code, 404)

    def test_anonymous_resume_access_redirects_to_login(self):
        response = self.client.get(
            reverse('resume_result', kwargs={'resume_id': self.resume.id})
        )
        self.assertEqual(response.status_code, 302)
        self.assertIn('/login/', response['Location'])


class RegistrationSecurityTests(TestCase):
    def setUp(self):
        self.User = get_user_model()
        self.existing_user = self.User.objects.create_user(
            username='existing-user',
            email='Existing@Example.com',
            password='ExistingPass#2026',
        )

    def register(self, username, email, password, password2=None):
        return self.client.post(reverse('register'), {
            'username': username,
            'email': email,
            'password': password,
            'password2': password if password2 is None else password2,
        })

    def test_register_new_account_with_strong_password(self):
        response = self.register(
            'new-user',
            'new.user@example.com',
            'NewSecurePass#2026',
        )
        self.assertEqual(response.status_code, 302)
        self.assertTrue(self.User.objects.filter(username='new-user').exists())

    def test_duplicate_email_is_rejected(self):
        response = self.register(
            'duplicate-email-user',
            'Existing@Example.com',
            'DuplicatePass#2026',
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'An account with this email already exists.')

    def test_duplicate_email_is_case_insensitive(self):
        response = self.register(
            'case-email-user',
            'existing@example.COM',
            'CaseSecurePass#2026',
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'An account with this email already exists.')

    def test_duplicate_username_is_rejected(self):
        response = self.register(
            'existing-user',
            'different@example.com',
            'DuplicateUserPass#2026',
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Username is already taken.')

    def test_weak_password_is_rejected(self):
        response = self.register(
            'weak-password-user',
            'weak@example.com',
            '123',
        )
        self.assertEqual(response.status_code, 200)
        self.assertFalse(self.User.objects.filter(username='weak-password-user').exists())

    def test_empty_password_is_rejected(self):
        response = self.register(
            'empty-password-user',
            'empty@example.com',
            '',
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Username and password are required.')

    def test_existing_account_can_log_in(self):
        response = self.client.post(reverse('login'), {
            'username': 'existing-user',
            'password': 'ExistingPass#2026',
        })
        self.assertEqual(response.status_code, 302)

    def test_new_password_is_stored_as_hash(self):
        self.register(
            'hashed-password-user',
            'hashed@example.com',
            'HashedSecurePass#2026',
        )
        user = self.User.objects.get(username='hashed-password-user')
        self.assertNotEqual(user.password, 'HashedSecurePass#2026')
        self.assertTrue(user.check_password('HashedSecurePass#2026'))


class PDFResumeUploadTests(TestCase):
    def setUp(self):
        self.User = get_user_model()
        self.user = self.User.objects.create_user(
            username='pdf-user',
            password='PdfPass#2026',
        )
        self.media_dir = tempfile.mkdtemp()
        self.settings_override = override_settings(MEDIA_ROOT=self.media_dir)
        self.settings_override.enable()

    def tearDown(self):
        self.settings_override.disable()
        shutil.rmtree(self.media_dir, ignore_errors=True)

    def make_pdf(self, text=None):
        objects = [
            b'1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n',
            b'2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n',
            b'3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n',
            b'4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n',
        ]

        if text:
            stream = ('BT /F1 12 Tf 72 720 Td (' + text + ') Tj ET').encode('latin-1')
        else:
            stream = b''

        objects.append(
            b'5 0 obj\n<< /Length ' + str(len(stream)).encode() +
            b' >>\nstream\n' + stream + b'\nendstream\nendobj\n'
        )

        pdf = bytearray(b'%PDF-1.4\n')
        offsets = [0]
        for obj in objects:
            offsets.append(len(pdf))
            pdf.extend(obj)

        xref_offset = len(pdf)
        pdf.extend(b'xref\n0 6\n0000000000 65535 f \n')
        for offset in offsets[1:]:
            pdf.extend(f'{offset:010d} 00000 n \n'.encode())
        pdf.extend(
            b'trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n'
            + str(xref_offset).encode()
            + b'\n%%EOF\n'
        )
        return bytes(pdf)

    def test_extracts_text_from_valid_pdf(self):
        fd, path = tempfile.mkstemp(suffix='.pdf')
        os.close(fd)
        try:
            with open(path, 'wb') as pdf_file:
                pdf_file.write(self.make_pdf('Python Django SQL Resume'))

            text = extract_text_from_pdf(path)
            self.assertIn('Python', text)
            self.assertIn('Django', text)
        finally:
            os.unlink(path)

    def test_empty_pdf_returns_no_text(self):
        fd, path = tempfile.mkstemp(suffix='.pdf')
        os.close(fd)
        try:
            with open(path, 'wb') as pdf_file:
                pdf_file.write(self.make_pdf(None))

            self.assertEqual(extract_text_from_pdf(path).strip(), '')
        finally:
            os.unlink(path)

    def test_corrupted_pdf_returns_no_text(self):
        fd, path = tempfile.mkstemp(suffix='.pdf')
        os.close(fd)
        try:
            with open(path, 'wb') as pdf_file:
                pdf_file.write(b'%PDF-1.4\nnot a real pdf structure')

            self.assertEqual(extract_text_from_pdf(path).strip(), '')
        finally:
            os.unlink(path)

    def test_invalid_renamed_pdf_is_rejected_by_form(self):
        form = ResumeForm(
            files={'resume_file': SimpleUploadedFile(
                'resume.pdf',
                b'NOT A PDF\nhello',
                content_type='application/pdf',
            )}
        )
        self.assertFalse(form.is_valid())
        self.assertIn('resume_file', form.errors)

    def test_valid_pdf_upload_runs_existing_analysis_workflow(self):
        self.client.force_login(self.user)
        upload = SimpleUploadedFile(
            'resume.pdf',
            self.make_pdf('Python Django SQL Resume'),
            content_type='application/pdf',
        )

        with patch('career.views.analyze_resume_text') as analyze:
            analyze.return_value = {
                'summary': 'Python candidate',
                'skills': ['Python', 'Django', 'SQL'],
                'skill_gaps': [],
                'strengths': ['Python'],
                'improvements': [],
                'career_suggestions': ['Python Developer'],
                'resume_score': 80,
            }
            response = self.client.post(reverse('upload_resume'), {'resume_file': upload})

        self.assertEqual(response.status_code, 302)
        resume = Resume.objects.get(user=self.user)
        self.assertIn('Python', resume.extracted_text)
        self.assertEqual(self.client.session['latest_resume_id'], resume.id)
        analyze.assert_called_once()

    def test_empty_pdf_upload_is_rejected_without_orphan_record(self):
        self.client.force_login(self.user)
        upload = SimpleUploadedFile(
            'empty.pdf',
            self.make_pdf(None),
            content_type='application/pdf',
        )

        response = self.client.post(reverse('upload_resume'), {'resume_file': upload})

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'We could not read any text')
        self.assertFalse(Resume.objects.filter(user=self.user).exists())

    def test_corrupted_pdf_upload_is_rejected_without_orphan_record(self):
        self.client.force_login(self.user)
        upload = SimpleUploadedFile(
            'corrupted.pdf',
            b'%PDF-1.4\nnot a real pdf structure',
            content_type='application/pdf',
        )

        response = self.client.post(reverse('upload_resume'), {'resume_file': upload})

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'We could not read any text')
        self.assertFalse(Resume.objects.filter(user=self.user).exists())

    def test_invalid_renamed_pdf_upload_is_rejected(self):
        self.client.force_login(self.user)
        upload = SimpleUploadedFile(
            'resume.pdf',
            b'NOT A PDF\nhello',
            content_type='application/pdf',
        )

        response = self.client.post(reverse('upload_resume'), {'resume_file': upload})

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'does not look like a valid PDF')
        self.assertFalse(Resume.objects.filter(user=self.user).exists())


class CareerGuidanceTests(TestCase):
    def setUp(self):
        self.User = get_user_model()
        self.user = self.User.objects.create_user(
            username='guidance-owner',
            password='GuidancePass#2026',
        )
        self.other_user = self.User.objects.create_user(
            username='guidance-other',
            password='GuidanceOther#2026',
        )
        self.resume = Resume.objects.create(
            user=self.user,
            resume_file=SimpleUploadedFile(
                'guidance.pdf',
                b'%PDF-1.4\nPython Django SQL Resume',
                content_type='application/pdf',
            ),
            extracted_text='Python Django SQL',
        )

    def career_guidance_url(self):
        return reverse('career_guidance')

    def test_anonymous_user_is_redirected_to_login(self):
        response = self.client.get(self.career_guidance_url())

        self.assertEqual(response.status_code, 302)
        self.assertIn('/login/', response['Location'])

    def test_authenticated_user_without_resume_sees_guidance_form(self):
        self.client.force_login(self.user)

        response = self.client.get(self.career_guidance_url())

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Get personalized career guidance')
        self.assertContains(response, 'Career Goal')

    def test_user_cannot_use_another_users_resume(self):
        session = self.client.session
        session['latest_resume_id'] = self.resume.id
        session.save()
        self.client.force_login(self.other_user)

        response = self.client.get(self.career_guidance_url())

        self.assertEqual(response.status_code, 404)

    @patch('career.ai_service.generate_career_guidance')
    def test_successful_guidance_response_renders(self, generate_guidance):
        generate_guidance.return_value = {
            'current_skill_summary': 'Python and Django foundations.',
            'recommended_career_direction': 'Python Developer',
            'skills_already_strong': ['Python', 'Django'],
            'skills_to_improve': ['Testing', 'REST APIs'],
            'suggested_technologies': ['Git', 'SQL'],
            'suggested_projects': ['Build a Django CRUD app.'],
            'suggested_learning_roadmap': ['Learn testing.', 'Deploy a project.'],
            'entry_level_roles': ['Python Developer Intern'],
            'next_steps': ['Create a portfolio project.'],
        }
        self.client.force_login(self.user)

        response = self.client.post(self.career_guidance_url(), {
            'goal': 'Python Developer',
        })

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Python and Django foundations.')
        self.assertContains(response, 'Python Developer')
        self.assertContains(response, 'Build a Django CRUD app.')
        generate_guidance.assert_called_once()

    @patch.object(ai_service, 'GEMINI_API_KEY', None)
    def test_gemini_unavailable_returns_existing_fallback(self):
        guidance = ai_service.generate_career_guidance(
            'Python Developer',
            ['Python', 'Django'],
        )

        self.assertEqual(
            guidance['recommended_career_direction'],
            'Python Developer',
        )
        self.assertIn('Git and GitHub', guidance['skills_to_improve'])
        self.assertIn('Django', guidance['suggested_projects'][0])

    def test_missing_resume_id_uses_guidance_form(self):
        self.client.force_login(self.user)

        response = self.client.get(self.career_guidance_url())

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'Career Goal')

    def test_stale_or_invalid_resume_id_returns_404(self):
        self.client.force_login(self.user)
        session = self.client.session
        session['latest_resume_id'] = 999999999
        session.save()

        response = self.client.get(self.career_guidance_url())

        self.assertEqual(response.status_code, 404)


class AuthAndRegenerateTests(TestCase):
    def setUp(self):
        self.User = get_user_model()
        self.user = self.User.objects.create_user(
            username='security-user',
            password='SecurityPass#2026',
        )
        self.resume = Resume.objects.create(
            user=self.user,
            resume_file=SimpleUploadedFile(
                'security.pdf',
                b'%PDF-1.4\nPython Django SQL Resume',
                content_type='application/pdf',
            ),
            extracted_text='Python Django SQL',
        )

    def test_logout_requires_post_and_redirects_to_login(self):
        self.client.force_login(self.user)

        get_response = self.client.get(reverse('logout'))

        self.assertEqual(get_response.status_code, 302)
        self.assertIn('/login/', get_response['Location'])

        post_response = self.client.post(reverse('logout'))

        self.assertEqual(post_response.status_code, 302)
        self.assertIn('/login/', post_response['Location'])
        self.assertNotIn('_auth_user_id', self.client.session)

    @patch('career.views.authenticate')
    def test_registration_logs_in_created_user_without_authenticate(self, authenticate):
        response = self.client.post(reverse('register'), {
            'username': 'direct-login-user',
            'email': 'direct-login@example.com',
            'password': 'DirectLogin#2026',
            'password2': 'DirectLogin#2026',
        })

        self.assertEqual(response.status_code, 302)
        authenticate.assert_not_called()
        self.assertTrue(self.User.objects.filter(username='direct-login-user').exists())

    @patch('career.ai_service.generate_career_guidance')
    def test_career_guidance_does_not_use_resume_when_unchecked(self, generate_guidance):
        generate_guidance.return_value = {
            'current_skill_summary': 'General guidance.',
            'recommended_career_direction': 'Python Developer',
            'skills_already_strong': [],
            'skills_to_improve': [],
            'suggested_technologies': [],
            'suggested_projects': [],
            'suggested_learning_roadmap': [],
            'entry_level_roles': [],
            'next_steps': [],
        }
        self.client.force_login(self.user)
        session = self.client.session
        session['latest_resume_id'] = self.resume.id
        session['resume_analysis_' + str(self.resume.id)] = {'skills': ['Python', 'Django']}
        session.save()

        self.client.post(reverse('career_guidance'), {
            'goal': 'Python Developer',
        })

        generate_guidance.assert_called_once_with(
            goal='Python Developer',
            resume_skills=None,
        )

    @patch('career.views.generate_interview_questions')
    def test_interview_regenerate_preserves_use_resume(self, generate_questions):
        generate_questions.return_value = {
            'role': 'Python Developer',
            'categories': {'Technical': []},
        }
        self.client.force_login(self.user)
        session = self.client.session
        session['latest_resume_id'] = self.resume.id
        session.save()

        response = self.client.post(reverse('interview_prep'), {
            'role': 'Python Developer',
            'use_resume': '1',
        })

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'name="use_resume" value="1"')

    @patch('career.ai_service.generate_career_guidance')
    def test_career_guidance_regenerate_preserves_use_resume(self, generate_guidance):
        generate_guidance.return_value = {
            'current_skill_summary': 'Python guidance.',
            'recommended_career_direction': 'Python Developer',
            'skills_already_strong': ['Python'],
            'skills_to_improve': [],
            'suggested_technologies': [],
            'suggested_projects': [],
            'suggested_learning_roadmap': [],
            'entry_level_roles': [],
            'next_steps': [],
        }
        self.client.force_login(self.user)
        session = self.client.session
        session['latest_resume_id'] = self.resume.id
        session['resume_analysis_' + str(self.resume.id)] = {'skills': ['Python']}
        session.save()

        response = self.client.post(reverse('career_guidance'), {
            'goal': 'Python Developer',
            'use_resume': '1',
        })

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'name="use_resume" value="1"')
