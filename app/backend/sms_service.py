"""Physician SMS escalation for Suraksha (zero new dependencies, zero PHI).

The ward command centre pages the on-call physician when a synthetic bed sits in
the critical or severe monitoring tier. Transport is auto-selected from the
environment, in priority order:

1. **Twilio REST API** - ``TWILIO_ACCOUNT_SID`` + ``TWILIO_AUTH_TOKEN`` +
   ``TWILIO_FROM_NUMBER`` (HTTP Basic Auth, Messages.json).
2. **Textbelt** - ``TEXTBELT_API_KEY`` (https://textbelt.com/text).
3. **ntfy.sh mobile push** - ``NTFY_TOPIC`` (free instant push to the
   physician's iPhone/Android via the ntfy app).
4. **Simulated carrier** - no credentials: the alert is formatted, recorded and
   honestly stamped ``simulated`` so the demo never pretends to page anyone.

Everything uses the Python standard library (``urllib.request``) with an 8 s
timeout, so the backend gains no pip dependency. Only synthetic teaching labels
(``Mrs. Gupta``, ``Mr. Patel``, ...) ever enter an alert body: no MRN, date of
birth or Health Data Nexus row is representable here.
"""

from __future__ import annotations

import base64
import json
import os
import secrets
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from datetime import datetime, timezone
from threading import Lock
from typing import Any

from app.backend.stage1_engine import compute_risk_score_100

__all__ = [
    "RING_SIZE",
    "HTTP_TIMEOUT_SECONDS",
    "SmsDeliveryError",
    "format_alert",
    "normalize_phone_e164",
    "select_provider",
    "send_alert",
    "recent_alerts",
    "last_sent_at",
    "reset_history",
]

RING_SIZE = 50
HTTP_TIMEOUT_SECONDS = 8.0
SIMULATED_DETAIL = (
    "Simulated SMS delivery — add TWILIO_* or NTFY_TOPIC to .env for live carrier push"
)
DEFAULT_NOTE = "Review basal insulin & hold sick-day agents in Suraksha."
# Synthetic demo handset used only when neither the request nor ALERT_DEFAULT_PHONE
# supplies one; it is never a real number.
FALLBACK_PHONE = "+15550100"

_ALERTS: deque[dict[str, Any]] = deque(maxlen=RING_SIZE)
_LOCK = Lock()


class SmsDeliveryError(RuntimeError):
    """Raised when a configured carrier rejects or cannot accept the page."""


def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def normalize_phone_e164(phone: str) -> str:
    """Normalize North American / international phone strings to strict E.164.

    Turns '+1-647-285-0749', '(647) 285-0749', or '647 285 0749' into
    '+16472850749' so Twilio never rejects formatted UI input.
    """
    raw = (phone or "").strip()
    if not raw:
        return raw
    digits = "".join(ch for ch in raw if ch.isdigit())
    if not digits:
        return raw
    if raw.startswith("+"):
        return f"+{digits}"
    if len(digits) == 10:
        return f"+1{digits}"
    if len(digits) == 11 and digits.startswith("1"):
        return f"+{digits}"
    return f"+{digits}"


def format_alert(
    *,
    tier: str,
    ward: str,
    room: str,
    patient_label: str,
    probability_72h: float,
    poc_interval: str,
    custom_note: str | None = None,
) -> str:
    """Compose the concise clinical page (synthetic labels only, SI units).

    Shows BOTH acuity readouts: the 0-100 Suraksha Risk Index first (the
    unmistakable Epic-Deterioration-Index-style number) and the exact
    calibrated 72h probability it was derived from, so the page stays
    transparent about the model's number of record.
    """

    p = float(probability_72h)
    score = compute_risk_score_100(p)
    note = (custom_note or "").strip() or DEFAULT_NOTE
    return (
        f"[SURAKSHA {tier.upper()}] Ward {ward} Rm {room} ({patient_label}): "
        f"Risk Score {score}/100 ({p * 100:.1f}% 72h prob) | "
        f"Cadence: {poc_interval}. {note}"
    )


def select_provider() -> str:
    """Pick the first configured transport, or 'simulated' when none is set."""

    if _env("TWILIO_ACCOUNT_SID") and _env("TWILIO_AUTH_TOKEN") and _env("TWILIO_FROM_NUMBER"):
        return "twilio"
    if _env("TEXTBELT_API_KEY"):
        return "textbelt"
    if _env("NTFY_TOPIC"):
        return "ntfy"
    return "simulated"


def _post_json(url: str, data: bytes, headers: dict[str, str]) -> tuple[int, dict[str, Any]]:
    """POST via urllib with an 8 s timeout; return (status_code, parsed body)."""

    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_SECONDS) as response:
            raw = response.read()
            status_code = int(getattr(response, "status", 200) or 200)
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:  # pragma: no cover - body already consumed / unreadable
            pass
        raise SmsDeliveryError(f"HTTP {exc.code} from {url.split('?')[0]}: {detail or exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise SmsDeliveryError(f"network error calling {url.split('?')[0]}: {exc}") from exc

    text = (raw or b"").decode("utf-8", errors="replace")
    try:
        payload = json.loads(text) if text else {}
    except json.JSONDecodeError:
        payload = {"raw": text[:300]}
    return status_code, payload if isinstance(payload, dict) else {"raw": payload}


def _send_twilio(body: str, to_phone: str) -> dict[str, Any]:
    sid = _env("TWILIO_ACCOUNT_SID")
    token = _env("TWILIO_AUTH_TOKEN")
    from_number = _env("TWILIO_FROM_NUMBER")
    url = f"https://api.twilio.com/2010-04-01/Accounts/{urllib.parse.quote(sid, safe='')}/Messages.json"
    auth = base64.b64encode(f"{sid}:{token}".encode()).decode()
    headers = {
        "Authorization": f"Basic {auth}",
        "Content-Type": "application/x-www-form-urlencoded",
        "Accept": "application/json",
    }

    def _post_twilio(msg_body: str) -> dict[str, Any]:
        form = urllib.parse.urlencode(
            {
                "To": normalize_phone_e164(to_phone),
                "From": normalize_phone_e164(from_number),
                "Body": msg_body,
            }
        ).encode()
        _, payload = _post_json(url, form, headers)
        return payload

    trial_template_used: str | None = None
    try:
        payload = _post_twilio(body)
    except SmsDeliveryError as exc:
        if "572006" not in str(exc):
            raise
        # Twilio Trial accounts restrict Body to predefined template names.
        # Retry with the configured (or verified) trial template so a real SMS
        # still lands on the verified clinician handset during the live demo.
        candidates = [
            t for t in (_env("TWILIO_TRIAL_TEMPLATE"), "sms_alerts", "sms_appointment_reminders") if t
        ]
        last_err: Exception = exc
        payload = {}
        for tmpl in candidates:
            try:
                payload = _post_twilio(tmpl)
                trial_template_used = tmpl
                break
            except SmsDeliveryError as retry_exc:
                last_err = retry_exc
        if not trial_template_used:
            raise last_err from exc

    message_id = str(payload.get("sid") or "").strip()
    if not message_id:
        raise SmsDeliveryError(f"Twilio response missing sid: {payload}")
    detail = (
        f"Twilio Trial accepted real SMS {message_id} via template '{trial_template_used}' "
        f"(status={payload.get('status', 'queued')}; upgrade Twilio to unlock custom clinical body)"
        if trial_template_used
        else f"Twilio accepted message {message_id} (status={payload.get('status', 'queued')})"
    )
    return {
        "provider": "twilio",
        "message_id": message_id,
        "detail": detail,
    }


def _send_textbelt(body: str, to_phone: str) -> dict[str, Any]:
    form = urllib.parse.urlencode(
        {"phone": to_phone, "message": body, "key": _env("TEXTBELT_API_KEY")}
    ).encode()
    _, payload = _post_json(
        "https://textbelt.com/text",
        form,
        {"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
    )
    if not payload.get("success"):
        raise SmsDeliveryError(f"Textbelt rejected the message: {payload.get('error') or payload}")
    message_id = str(payload.get("textId") or "").strip() or f"TB_{secrets.token_hex(4)}"
    return {
        "provider": "textbelt",
        "message_id": message_id,
        "detail": f"Textbelt accepted message {message_id} (quota remaining: {payload.get('quotaRemaining', 'n/a')})",
    }


def _send_ntfy(body: str, tier: str, ward: str, room: str) -> dict[str, Any]:
    topic = _env("NTFY_TOPIC")
    url = f"https://ntfy.sh/{urllib.parse.quote(topic, safe='')}"
    urgent = tier in {"critical", "severe"}
    _, payload = _post_json(
        url,
        body.encode("utf-8"),
        {
            "Title": f"SURAKSHA {tier.upper()} · Ward {ward} Rm {room}",
            "Priority": "5" if urgent else "3",
            "Tags": "rotating_light" if urgent else "hospital",
            "Content-Type": "text/plain; charset=utf-8",
        },
    )
    message_id = str(payload.get("id") or "").strip() or f"NTFY_{secrets.token_hex(4)}"
    return {
        "provider": "ntfy",
        "message_id": message_id,
        "detail": f"ntfy.sh pushed to topic '{topic}' (id={message_id})",
    }


def _record(entry: dict[str, Any]) -> dict[str, Any]:
    with _LOCK:
        _ALERTS.appendleft(entry)
    return entry


def send_alert(
    *,
    ward: str,
    room: str,
    patient_label: str,
    probability_72h: float,
    poc_interval: str,
    tier: str,
    custom_note: str | None = None,
    to_phone: str | None = None,
) -> dict[str, Any]:
    """Format and deliver one physician page, recording it in the ring buffer.

    Returns the :class:`schemas.SmsAlertResponse` shape. A configured carrier
    failure is recorded with ``status='failed'`` (the API layer turns that into
    HTTP 502) rather than raising, so the history always tells the whole story.
    """

    body = format_alert(
        tier=tier,
        ward=ward,
        room=room,
        patient_label=patient_label,
        probability_72h=probability_72h,
        poc_interval=poc_interval,
        custom_note=custom_note,
    )
    # Normalize once, right here: the recorded history, the API response and
    # every carrier (Twilio demands strict E.164) see the same clean recipient,
    # e.g. '+1-647-285-0749' -> '+16472850749'.
    recipient = normalize_phone_e164(
        (to_phone or "").strip() or _env("ALERT_DEFAULT_PHONE") or FALLBACK_PHONE
    )
    provider = select_provider()
    sent_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    base: dict[str, Any] = {
        "to_phone": recipient,
        "body": body,
        "sent_at": sent_at,
        "ward": ward,
        "room": room,
        "patient_label": patient_label,
        "tier": tier,
        "probability_72h": round(float(probability_72h), 4),
    }

    if provider == "simulated":
        return _record({
            **base,
            "status": "simulated",
            "provider": "simulated",
            "message_id": f"SM_SIM_{secrets.token_hex(4).upper()}",
            "detail": SIMULATED_DETAIL,
        })

    try:
        if provider == "twilio":
            result = _send_twilio(body, recipient)
        elif provider == "textbelt":
            result = _send_textbelt(body, recipient)
        else:
            result = _send_ntfy(body, tier, ward, room)
    except SmsDeliveryError as exc:
        return _record({
            **base,
            "status": "failed",
            "provider": provider,
            "message_id": "",
            "detail": str(exc),
        })

    return _record({**base, "status": "sent", **result})


def recent_alerts() -> list[dict[str, Any]]:
    """Most recent first, capped at :data:`RING_SIZE` (50)."""

    with _LOCK:
        return [dict(row) for row in _ALERTS]


def last_sent_at(ward: str, room: str) -> str | None:
    """ISO UTC timestamp of the newest successful/simulated page for a bed."""

    with _LOCK:
        for row in _ALERTS:
            if row.get("ward") == ward and row.get("room") == room and row.get("status") != "failed":
                return row.get("sent_at")
    return None


def reset_history() -> None:
    """Clear the in-memory ring buffer (tests / demo reset)."""

    with _LOCK:
        _ALERTS.clear()
