import pytest
from django.conf import settings
from django.test import override_settings

from apps.core import tasks


@pytest.mark.django_db
@override_settings(POSTHOG_API_KEY="phc_test")
def test_track_activation_event_uses_profile_id_distinct_id(profile, monkeypatch):
    captures = []

    def capture(event, *, distinct_id, properties):
        captures.append(
            {
                "distinct_id": distinct_id,
                "event": event,
                "properties": properties,
            }
        )

    monkeypatch.setattr(tasks.posthog, "capture", capture)

    result = tasks.track_activation_event(
        profile.id,
        "rowset_dataset_row_mutated",
        {"operation": "create"},
        source_function="test",
    )

    assert result == (
        f"Tracked activation event rowset_dataset_row_mutated for profile {profile.id}"
    )
    assert captures == [
        {
            "distinct_id": str(profile.id),
            "event": "rowset_dataset_row_mutated",
            "properties": {
                "event_version": 1,
                "environment": settings.ENVIRONMENT,
                "profile_id": profile.id,
                "current_state": str(profile.state),
                "$set": {
                    "email": profile.user.email,
                    "username": profile.user.username,
                },
                "operation": "create",
            },
        }
    ]


@pytest.mark.django_db
@override_settings(POSTHOG_API_KEY="phc_test")
def test_critical_conversion_event_flushes_before_worker_task_completes(profile, monkeypatch):
    flushed = []
    monkeypatch.setattr(tasks.posthog, "capture", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        tasks.posthog,
        "flush",
        lambda *, timeout_seconds: flushed.append(timeout_seconds),
    )

    tasks.track_activation_event(profile.id, "rowset_signup_completed")

    assert flushed == [5]


@override_settings(POSTHOG_API_KEY="phc_test")
def test_track_account_deleted_event_uses_snapshot_without_profile_lookup(monkeypatch):
    captures = []
    flushed = []
    monkeypatch.setattr(
        tasks.posthog,
        "capture",
        lambda event, **kwargs: captures.append((event, kwargs)),
    )
    monkeypatch.setattr(
        tasks.posthog,
        "flush",
        lambda *, timeout_seconds: flushed.append(timeout_seconds),
    )

    result = tasks.track_account_deleted_event(
        profile_id=42,
        current_state="signed_up",
        session_id="session-123",
    )

    assert result == "Tracked account deletion event for profile 42"
    assert captures == [
        (
            "rowset_account_deleted",
            {
                "distinct_id": "42",
                "properties": {
                    "event_version": 1,
                    "environment": settings.ENVIRONMENT,
                    "profile_id": 42,
                    "current_state": "signed_up",
                    "$session_id": "session-123",
                },
            },
        )
    ]
    assert flushed == [5]


@override_settings(POSTHOG_API_KEY="phc_test")
def test_track_user_logged_in_event_omits_private_account_properties(monkeypatch):
    captures = []
    monkeypatch.setattr(
        tasks.posthog,
        "capture",
        lambda event, **kwargs: captures.append((event, kwargs)),
    )

    result = tasks.track_user_logged_in_event(
        profile_id=42,
        current_state="signed_up",
        login_method="AuthenticationBackend",
        session_id="session-123",
    )

    assert result == "Tracked login event for profile 42"
    assert captures == [
        (
            "rowset_user_logged_in",
            {
                "distinct_id": "42",
                "properties": {
                    "event_version": 1,
                    "environment": settings.ENVIRONMENT,
                    "profile_id": 42,
                    "current_state": "signed_up",
                    "login_method": "AuthenticationBackend",
                    "$session_id": "session-123",
                },
            },
        )
    ]


class _FakeButtondownResponse:
    def __init__(self, status_code, body=None):
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._body = body

    def json(self):
        if self._body is None:
            raise ValueError("no json body")
        return self._body


@override_settings(BUTTONDOWN_API_KEY="bd_test")
def test_add_email_to_buttondown_sets_timeout_and_reports_success(monkeypatch):
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs)
        return _FakeButtondownResponse(201, {"id": "sub_1", "email_address": "a@example.com"})

    monkeypatch.setattr(tasks.requests, "post", post)

    result = tasks.add_email_to_buttondown("a@example.com", tag="user")

    assert result == "Added email to Buttondown."
    assert calls[0]["timeout"] == tasks.BUTTONDOWN_REQUEST_TIMEOUT_SECONDS
    assert "a@example.com" not in result


@override_settings(BUTTONDOWN_API_KEY="bd_test")
def test_add_email_to_buttondown_treats_already_subscribed_as_success(monkeypatch):
    monkeypatch.setattr(
        tasks.requests,
        "post",
        lambda url, **kwargs: _FakeButtondownResponse(
            400, {"code": "email_already_exists", "detail": "That email already exists."}
        ),
    )

    result = tasks.add_email_to_buttondown("a@example.com", tag="user")

    assert result == "Email is already subscribed on Buttondown."


@override_settings(BUTTONDOWN_API_KEY="bd_test")
def test_add_email_to_buttondown_logs_status_without_email(monkeypatch):
    warnings = []
    monkeypatch.setattr(
        tasks.requests,
        "post",
        lambda url, **kwargs: _FakeButtondownResponse(500, {"detail": "boom"}),
    )
    monkeypatch.setattr(
        tasks.logger, "warning", lambda message, **kwargs: warnings.append((message, kwargs))
    )

    result = tasks.add_email_to_buttondown("a@example.com", tag="user")

    assert "500" in result
    assert warnings == [
        ("Buttondown subscriber request was rejected", {"tag": "user", "status_code": 500})
    ]
    assert "a@example.com" not in repr(warnings)


@override_settings(BUTTONDOWN_API_KEY="bd_test")
def test_add_email_to_buttondown_handles_timeout(monkeypatch):
    def post(url, **kwargs):
        raise tasks.requests.Timeout("read timed out")

    monkeypatch.setattr(tasks.requests, "post", post)

    result = tasks.add_email_to_buttondown("a@example.com", tag="user")

    assert result == "Buttondown subscriber request failed."
