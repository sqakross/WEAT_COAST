"""Credential verification for WCCR Android enrollment V2.

No Flask session, no login_user, no time-tracking side effects.
This module does not issue authentication tokens.
"""

import hmac

class MobileAuthenticationError(ValueError):
    pass


def authenticate_employee(username, password, lookup, eligible):
    """Return an eligible User or fail with a generic error.

    lookup(username) must be supplied by a trusted server adapter.
    eligible(user) must enforce the existing My Time eligibility policy.
    """
    if (
        type(username) is not str
        or not 1 <= len(username) <= 150
        or not username.strip()
        or username != username.strip()
        or type(password) is not str
        or not 1 <= len(password) <= 1024
    ):
        raise MobileAuthenticationError("Invalid credentials")

    if not callable(lookup) or not callable(eligible):
        raise MobileAuthenticationError("Authentication unavailable")

    user = lookup(username)

    if user is None:
        raise MobileAuthenticationError("Invalid credentials")

    checker = getattr(user, "check_password", None)

    if not callable(checker):
        raise MobileAuthenticationError("Invalid credentials")

    if checker(password) is not True:
        raise MobileAuthenticationError("Invalid credentials")

    if eligible(user) is not True:
        raise MobileAuthenticationError("Invalid credentials")

    uid = getattr(user, "id", None)
    if type(uid) is not int or uid <= 0:
        raise MobileAuthenticationError("Invalid credentials")

    return user