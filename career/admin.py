from django.contrib import admin

from .models import Resume


@admin.register(Resume)
class ResumeAdmin(admin.ModelAdmin):
    list_display = ('id', 'user', 'resume_file', 'uploaded_at')
    list_filter = ('uploaded_at',)
    search_fields = ('user__username', 'resume_file')
