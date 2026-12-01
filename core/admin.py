from django.contrib import admin
from django.contrib.auth.admin import UserAdmin

from .models import StakeholderUser


@admin.register(StakeholderUser)
class StakeholderUserAdmin(UserAdmin):
    fieldsets = UserAdmin.fieldsets + (
        ("FairTrade profile", {
            "fields": ("role", "governorate", "wallet_address", "preferred_dialect"),
        }),
    )
    list_display = ("username", "email", "role", "governorate", "is_staff")
    list_filter = ("role", "governorate")