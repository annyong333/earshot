"""One-time Apple setup for the Earshot iPhone app, run on Bill's PC (the keys live in %USERPROFILE%/.keys).

1. Registers the app ID com.billroth.earshot and turns on Push Notifications for it.
2. Makes the "Earshot App Store" provisioning profile with the team's existing Apple Distribution
   certificate (the one Thumbprint uses; one certificate covers every app on the team).
3. Stores what the TestFlight workflow needs as GitHub secrets of this repo.
4. If the App Store Connect app record exists (it can only be made on the website): makes an
   internal TestFlight group that gets every build and adds Bill to it.

Safe to run again. Nothing secret is printed. Run from the repo folder:
    uv run python ios/tools/apple_setup.py
"""
import base64, json, pathlib, subprocess, sys, time, urllib.error, urllib.parse, urllib.request

import jwt
from cryptography.hazmat.primitives.serialization import pkcs12

KEY_ID, ISSUER, TEAM = "3RBBVQKRVG", "c9053e4a-c97c-4493-bd43-52803492be88", "42YAX7PH29"
APP_ID, APP_NAME, PROFILE = "com.billroth.earshot", "Earshot", "Earshot App Store"
TESTER = "billroth85@gmail.com"
KEYS = pathlib.Path.home() / ".keys"
P12 = KEYS / "thumbprint-distribution.p12"          # the team's distribution certificate
P12_PW = KEYS / "thumbprint-distribution.password.txt"
API = "https://api.appstoreconnect.apple.com/v1"
api_key = (KEYS / f"AuthKey_{KEY_ID}.p8").read_text()


def call(method, path, body=None):
    token = jwt.encode({"iss": ISSUER, "iat": int(time.time()), "exp": int(time.time()) + 900, "aud": "appstoreconnect-v1"},
                       api_key, algorithm="ES256", headers={"kid": KEY_ID, "typ": "JWT"})
    req = urllib.request.Request(API + path, method=method, data=json.dumps(body).encode() if body else None,
                                 headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def errors(resp):
    return "; ".join(e.get("detail") or e.get("title", "") for e in resp.get("errors", []))


def need(status, resp, ok, what):
    if status not in ok:
        sys.exit(f"Couldn't {what} (HTTP {status}): {errors(resp)}")
    return resp


def gh_secret(name, value: bytes):
    subprocess.run(["gh", "secret", "set", name], input=value, check=True, capture_output=True)
    print(f"  stored secret {name}")


# 1. App ID with push notifications
resp = need(*call("GET", f"/bundleIds?filter[identifier]={APP_ID}&limit=20"), (200,), "look up the app ID")
found = [d for d in resp["data"] if d["attributes"]["identifier"] == APP_ID]
if found:
    bid = found[0]["id"]
    print(f"App ID {APP_ID} is registered.")
else:
    resp = need(*call("POST", "/bundleIds", {"data": {"type": "bundleIds", "attributes": {
        "identifier": APP_ID, "name": APP_NAME, "platform": "IOS"}}}), (201,), "register the app ID")
    bid = resp["data"]["id"]
    print(f"Registered app ID {APP_ID}.")
resp = need(*call("GET", f"/bundleIds/{bid}/bundleIdCapabilities"), (200,), "read the app ID's capabilities")
if any(c["attributes"]["capabilityType"] == "PUSH_NOTIFICATIONS" for c in resp["data"]):
    print("Push notifications are on.")
else:
    need(*call("POST", "/bundleIdCapabilities", {"data": {"type": "bundleIdCapabilities",
        "attributes": {"capabilityType": "PUSH_NOTIFICATIONS"},
        "relationships": {"bundleId": {"data": {"type": "bundleIds", "id": bid}}}}}), (201,), "turn on push notifications")
    print("Turned on push notifications.")

# 2. Profile tied to the existing distribution certificate
pw = P12_PW.read_text().strip()
_, cert, _ = pkcs12.load_key_and_certificates(P12.read_bytes(), pw.encode())
serial = format(cert.serial_number, "X").lstrip("0")
resp = need(*call("GET", "/certificates?filter[certificateType]=DISTRIBUTION&limit=50"), (200,), "list certificates")
cert_id = next((c["id"] for c in resp["data"] if c["attributes"]["serialNumber"].upper().lstrip("0") == serial), None)
if not cert_id:
    sys.exit("The distribution certificate in .keys isn't on the Apple account any more; renew it with "
             "keyboard-app/tools/make_signing.py --renew first.")
resp = need(*call("GET", f"/profiles?filter[name]={urllib.parse.quote(PROFILE)}&limit=20"), (200,), "list profiles")
for p in resp["data"]:   # remake it, so it carries the push entitlement and the current certificate
    need(*call("DELETE", f"/profiles/{p['id']}"), (204,), "remove the old profile")
resp = need(*call("POST", "/profiles", {"data": {"type": "profiles", "attributes": {"name": PROFILE, "profileType": "IOS_APP_STORE"},
    "relationships": {"bundleId": {"data": {"type": "bundleIds", "id": bid}},
                      "certificates": {"data": [{"type": "certificates", "id": cert_id}]}}}}), (201,), "make the profile")
profile = resp["data"]["attributes"]["profileContent"].encode()
print(f"Made profile '{PROFILE}'.")

# 3. Secrets for .github/workflows/ios-testflight.yml
print("Storing GitHub secrets:")
gh_secret("APPLE_TEAM_ID", TEAM.encode())
gh_secret("ASC_KEY_ID", KEY_ID.encode())
gh_secret("ASC_ISSUER_ID", ISSUER.encode())
gh_secret("ASC_KEY_P8_BASE64", base64.b64encode(api_key.encode()))
gh_secret("IOS_DIST_P12_B64", base64.b64encode(P12.read_bytes()))
gh_secret("IOS_DIST_P12_PASSWORD", pw.encode())
gh_secret("IOS_PROFILE_APP_B64", profile)

# 4. TestFlight group, once the app record exists
status, resp = call("GET", f"/apps?filter[bundleId]={APP_ID}")
apps = [a for a in resp.get("data", []) if a["attributes"]["bundleId"] == APP_ID]
if not apps:
    print(f"\nNo app record yet. On appstoreconnect.apple.com: Apps > + > New App; platform iOS, a name such as "
          f"'Earshot' (or 'Earshot Lessons' if taken), language English (U.S.), bundle ID {APP_ID}, SKU earshot, "
          f"User Access: Full Access. Then run this again.")
    sys.exit(0)
app = apps[0]["id"]
print(f"App record found: {apps[0]['attributes']['name']}.")
status, resp = call("GET", f"/apps/{app}/betaGroups?limit=50")
group = next((g for g in resp.get("data", []) if g["attributes"].get("isInternalGroup")), None)
if not group:
    status, resp = call("POST", "/betaGroups", {"data": {"type": "betaGroups",
        "attributes": {"name": "Me", "isInternalGroup": True, "hasAccessToAllBuilds": True},
        "relationships": {"app": {"data": {"type": "apps", "id": app}}}}})
    group = need(status, resp, (201,), "make the TestFlight group")["data"]
    print('Made internal TestFlight group "Me".')
else:
    print(f"TestFlight group: {group['attributes']['name']}.")
status, resp = call("POST", "/betaTesters", {"data": {"type": "betaTesters", "attributes": {"email": TESTER},
    "relationships": {"betaGroups": {"data": [{"type": "betaGroups", "id": group["id"]}]}}}})
print(f"{TESTER} is a tester." if status in (200, 201, 409) else f"Couldn't add the tester (HTTP {status}): {errors(resp)}")
