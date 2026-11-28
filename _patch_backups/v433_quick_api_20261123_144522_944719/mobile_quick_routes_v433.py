# WCCR_V433_QUICK_LOGIN_API_INTEGRATION
"""WCCR V4.33 Quick Login API integration staging.

This module deliberately does not register routes on import.
The integration must be explicitly connected to the existing
authentication blueprint after validating token issuance,
employee eligibility, and active-device authorization.

No database changes occur during import.
"""

from mobile_api import mobile_quick_login_v433
from mobile_api import mobile_quick_enrollment_v433

VERSION = "4.33"
STATUS = "STAGED"

ENDPOINTS = (
    "/api/mobile/v2/quick-login/enroll/challenge",
    "/api/mobile/v2/quick-login/enroll/activate",
    "/api/mobile/v2/quick-login/challenge",
    "/api/mobile/v2/quick-login/verify",
    "/api/mobile/v2/quick-login/disable",
)
