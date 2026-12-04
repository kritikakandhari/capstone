"""Verify the stored Kaggle credentials with the official Kaggle API. Prints 'OK <kaggle user name>' (never the token).
Exit codes: 0 = authenticated, 42 = Kaggle did not accept the credentials (invalid/expired token or no internet), 3 = this script could not run (library missing/internal error)."""
import contextlib, io, sys

try:
    with contextlib.redirect_stdout(io.StringIO()):   # importing kaggle already tries to authenticate and prints help text on failure
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        try:
            api.authenticate()
            user = api.get_config_value("username")
        except BaseException:   # kaggle's authenticate() calls exit(1) on failure
            user = None
except Exception as e:
    print(f"INTERNAL {type(e).__name__}: {e}", file=sys.stderr)
    sys.exit(3)
if not user:
    print("REJECTED", file=sys.stderr)
    sys.exit(42)
print("OK " + user)
