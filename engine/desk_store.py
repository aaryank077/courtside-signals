"""Where the desk's work is kept, and who may open it.

Everything the editor writes (engine/desk.py) is one JSON document. The host's disk
can be wiped at any time, so on a server it lives in a GitHub repository:

    COURTSIDE_DESK_REPO    owner/name, a private one, so drafts aren't public
    COURTSIDE_DESK_TOKEN   a fine-grained token with read and write access to that
                           repository's contents, and nothing else

Each save is a commit there, so nothing is ever lost and any version can be read
back. Without those two, it's a file next to the site's own database: right for
one computer, and lost on a host that has no disk (`permanent` says which).

COURTSIDE_DESK_PASSWORD opens the desk. Without it there is no desk: /desk is a 404.
"""

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = (os.environ.get("COURTSIDE_DESK_REPO") or "").strip()
TOKEN = (os.environ.get("COURTSIDE_DESK_TOKEN") or "").strip()
FILE = "desk.json"
FRESH = 60              # seconds before another server's changes are looked for
SESSION_DAYS = 30


class DeskError(ValueError):
    """Something the editor can fix; the message is shown as it is."""


class Conflict(Exception):
    pass


# ---------------------------------------------------------------- the two places

class LocalFile:
    permanent_everywhere = False

    def __init__(self, path):
        self.path = Path(path)

    def read(self, known=None):
        """(document, version), or None when it's still the version `known`."""
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            return {}, None
        version = hashlib.sha256(raw).hexdigest()
        return None if version == known else (json.loads(raw), version)

    def write(self, doc, version, why):
        raw = json.dumps(doc, ensure_ascii=False, indent=1).encode()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_bytes(raw)
        tmp.replace(self.path)
        return hashlib.sha256(raw).hexdigest()


class GitHubFile:
    permanent_everywhere = True

    def __init__(self, repo, token, opener=urllib.request.urlopen):
        self.url, self.token, self.open = f"https://api.github.com/repos/{repo}/contents/{FILE}", token, opener

    def _call(self, method="GET", body=None):
        req = urllib.request.Request(self.url, method=method, data=json.dumps(body).encode() if body else None,
                                     headers={"Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json", "User-Agent": "courtside-desk"})
        with self.open(req, timeout=15) as r:
            return json.loads(r.read())

    def read(self, known=None):
        try:
            got = self._call()
        except urllib.error.HTTPError as e:
            if e.code == 404:           # nothing saved yet (or no such repository, which the first save will say)
                return {}, None
            raise
        if got["sha"] == known:
            return None
        return json.loads(base64.b64decode(got["content"])), got["sha"]

    def write(self, doc, version, why):
        body = {"message": why, "content": base64.b64encode(json.dumps(doc, ensure_ascii=False, indent=1).encode()).decode()}
        if version:
            body["sha"] = version
        try:
            return self._call("PUT", body)["content"]["sha"]
        except urllib.error.HTTPError as e:
            if e.code in (409, 422):    # saved from somewhere else since it was read
                raise Conflict from e
            if e.code in (401, 403, 404):
                raise DeskError("GitHub didn't accept the save. Check COURTSIDE_DESK_REPO, and that COURTSIDE_DESK_TOKEN can write to it.") from e
            raise


# ---------------------------------------------------------------- the document

class Store:
    """The document in memory. Readers never wait: they get the copy here, and an old
    one is checked in the background. A save starts from the newest copy."""

    def __init__(self, place):
        self.place, self.doc, self.version = place, {}, None
        self.at, self.loaded = 0.0, False
        self.moved = lambda: None       # called when the rankings' changes aren't what they were (server.py)
        self.lock, self.checking = threading.RLock(), threading.Lock()

    def refresh(self):
        with self.lock:
            got = self.place.read(self.version if self.loaded else None)
            if got == ({}, None) and self.version and self.place.permanent_everywhere:
                # GitHub also says "not found" when the token has lost access: keep the last copy
                raise OSError("GitHub says there's nothing there any more")
            if got is not None:
                old = self.doc.get("rankings")
                self.doc, self.version = got
                if self.doc.get("rankings") != old:
                    self.moved()
            self.at, self.loaded = time.time(), True

    def get(self):
        if time.time() - self.at > FRESH and self.checking.acquire(blocking=False):
            def check():
                try:
                    self.refresh()
                except Exception as e:
                    self.at = time.time() - FRESH + 15      # try again soon, not on every request
                    print(f"  [desk] couldn't read what's saved: {e}", flush=True)
                finally:
                    self.checking.release()
            threading.Thread(target=check, daemon=True, name="desk").start()
        return self.doc

    def change(self, edit, why):
        """Run edit(document) on the newest copy and save it. Returns what edit returns."""
        with self.lock:
            for _ in range(4):
                try:
                    self.refresh()
                    doc = json.loads(json.dumps(self.doc))      # a failed save leaves the old one in place
                    out = edit(doc)
                    self.version = self.place.write(doc, self.version, why)
                    self.doc, self.at = doc, time.time()
                    return out
                except Conflict:
                    self.loaded = False
                except (OSError, json.JSONDecodeError) as e:
                    raise DeskError("Couldn't reach the place the desk saves to. Nothing was changed; try again in a minute.") from e
            raise DeskError("Someone else is saving at the same time. Try again.")


def _place():
    if REPO and TOKEN:
        return GitHubFile(REPO, TOKEN)
    from engine import handlers
    return LocalFile(os.environ.get("COURTSIDE_DESK_FILE") or Path(handlers.DB_PATH).with_name(FILE))


STORE = Store(_place())


def permanent():
    """Whether saves outlive the server: always in a repository; in a file, only
    where the database is looked after by hand and so has a disk."""
    return STORE.place.permanent_everywhere or not os.environ.get("COURTSIDE_DB_URL")


# ---------------------------------------------------------------- signing in

def password():
    return os.environ.get("COURTSIDE_DESK_PASSWORD") or ""


def _sign(text):
    # tied to the password, so changing it signs everyone out
    key = hashlib.scrypt(password().encode(), salt=b"courtside-desk", n=2 ** 12, r=8, p=1)
    return hmac.new(key, text.encode(), "sha256").hexdigest()


_signed = {}            # token -> good until; the slow key is worked out once a token


def sign_in(given, now=None):
    """A session token for the right password, else None."""
    if not password() or not hmac.compare_digest(given.encode(), password().encode()):
        return None
    text = f"{int((now or time.time()) + SESSION_DAYS * 86400)}.{secrets.token_hex(8)}"
    return f"{text}.{_sign(text)}"


def signed_in(token, now=None):
    now = now or time.time()
    if not password() or not token or token.count(".") != 2 or len(token) > 200:
        return False
    memo = (token, password())
    if memo in _signed:
        return now < _signed[memo]
    text, _, mark = token.rpartition(".")
    until = text.split(".")[0]
    if not until.isdigit() or not hmac.compare_digest(mark.encode(), _sign(text).encode()):
        return False
    if len(_signed) > 100:
        _signed.clear()
    _signed[memo] = int(until)
    return now < int(until)
