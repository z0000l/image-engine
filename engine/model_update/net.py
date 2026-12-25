"""Read-only JSON requests to Hugging Face, PyPI and GitHub."""

import http.client
import json
import urllib.error
import urllib.parse
import urllib.request

HF_API = "https://huggingface.co/api/models"
PYPI_MFLUX = "https://pypi.org/pypi/mflux/json"
# filipstrand/mflux, addressed by id so a rename does not break the check.
GITHUB_MFLUX = "https://api.github.com/repositories/840672252"
USER_AGENT = "image-engine-model-update/1"


class NetworkError(Exception):
    def __init__(self, message, *, url=None):
        super().__init__(message)
        location = (urllib.parse.urlsplit(url).hostname if url else message) or ""
        location = location.lower()
        if "pypi" in location or "pythonhosted.org" in location:
            self.source = "PyPI"
        elif "github" in location:
            self.source = "GitHub"
        else:
            self.source = "Hugging Face"


def get_json(url: str, timeout: float = 20):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise NetworkError(f"HTTP {exc.code} from {url}", url=url) from exc
    except http.client.HTTPException as exc:
        raise NetworkError(f"broken response from {url}: {type(exc).__name__}", url=url) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise NetworkError(f"could not reach {url}: {reason}", url=url) from exc
    except ValueError as exc:
        raise NetworkError(f"invalid JSON from {url}", url=url) from exc
