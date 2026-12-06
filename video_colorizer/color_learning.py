import hashlib
import html
import json
import math
import os
import re
import tempfile
import threading
import time
import uuid
import urllib.parse
import urllib.error
import urllib.request
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import cv2
import numpy as np
from PIL import Image


USER_AGENT = "AI-Video-Colorizer/1.1 (opt-in Wikimedia Commons color-prior learning)"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
IMAGE_HOST = "upload.wikimedia.org"
MAX_IMAGE_BYTES = 4 * 1024 * 1024
MAX_API_BYTES = 2 * 1024 * 1024
MAX_IMAGE_PIXELS = 4 * 1024 * 1024
MAX_IMAGE_DIMENSION = 4096
IMAGES_PER_UPDATE = 50
MAX_CANDIDATES_PER_BATCH = 200
MAX_SEARCH_PAGES_PER_BATCH = 4
MAX_SEARCH_OFFSET = 500
MAX_DOWNLOAD_WORKERS = 2
MAX_REQUEST_RETRIES = 2
MAX_PERCEPTUAL_HASH_DISTANCE = 5
MAX_BACKUPS = 5
# Rotated Commons searches cover people, places, living things, materials, and objects.
SEARCH_TERMS = (
    "people portrait",
    "people group",
    "people clothing",
    "people sport",
    "people work",
    "family",
    "street photography",
    "landscape",
    "mountain",
    "forest",
    "river lake",
    "ocean coast",
    "desert",
    "city street",
    "architecture building",
    "interior room",
    "garden",
    "flower",
    "tree",
    "agriculture crop",
    "wildlife mammal",
    "bird",
    "cat dog",
    "reptile amphibian",
    "insect",
    "food produce",
    "vehicle car",
    "bicycle",
    "ship boat",
    "aircraft",
    "tools",
    "furniture",
    "household objects",
    "clothing textile",
    "musical instrument",
    "books objects",
    "art sculpture",
    "sports equipment",
    "industrial machinery",
    "wood stone metal materials",
)


class CommonsRateLimitError(RuntimeError):
    pass


class NetworkAccessPaused(RuntimeError):
    pass


def _atomic_write(path, content):
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".learning-", dir=directory)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def _plain_text(value):
    if not isinstance(value, str):
        return ""
    return re.sub(
        r"\s+", " ", html.unescape(re.sub(r"<[^>]*>", " ", value or ""))
    ).strip()[:2048]


def _accepted_license(name):
    normalized = re.sub(r"\s+", " ", (name or "").strip().lower())
    return (
        normalized in ("cc0", "cc0 1.0")
        or normalized.startswith("public domain")
        or re.fullmatch(
            r"cc by(?:-sa)? (?:2\.0|2\.5|3\.0|4\.0)", normalized
        ) is not None
    )


class ColorPriorStore:
    """Crash-safe aggregate chroma prior and user-profile backup."""

    def __init__(self, learned_dir, backup_dir=None):
        self.learned_dir = learned_dir
        self.path = os.path.join(learned_dir, "color_prior.json")
        self.pending_path = os.path.join(learned_dir, "color_prior_pending.json")
        self.legacy_backup_dir = os.path.join(learned_dir, "protected_backups")
        self.backup_dir = backup_dir or self.legacy_backup_dir
        self.lock = threading.RLock()
        os.makedirs(learned_dir, exist_ok=True)
        os.makedirs(self.backup_dir, exist_ok=True)
        self.prior = self._load_prior()
        self.pending = self._load_pending()
        if self.pending["image_count"] >= IMAGES_PER_UPDATE:
            self._commit_pending()

    @staticmethod
    def _empty_prior():
        return {
            "version": 1,
            "image_count": 0,
            "bins": [{"count": 0, "a_sum": 0.0, "b_sum": 0.0} for _ in range(8)],
            "attribution": [],
            "last_batch_id": "",
        }

    @staticmethod
    def _empty_pending():
        return {
            "batch_id": uuid.uuid4().hex,
            "image_count": 0,
            "bins": [{"count": 0, "a_sum": 0.0, "b_sum": 0.0} for _ in range(8)],
            "attribution": [],
        }

    @staticmethod
    def _valid_prior(value):
        valid_shape = (
            isinstance(value, dict)
            and value.get("version") == 1
            and isinstance(value.get("image_count"), int)
            and value["image_count"] >= 0
            and ColorPriorStore._valid_bins(value.get("bins"))
            and isinstance(value.get("attribution"), list)
        )
        if not valid_shape:
            return False
        return ColorPriorStore._valid_attribution(value["attribution"])

    @staticmethod
    def _valid_pending(pending):
        return (
            isinstance(pending, dict)
            and isinstance(pending.get("image_count"), int)
            and 0 <= pending["image_count"] <= IMAGES_PER_UPDATE
            and ColorPriorStore._valid_bins(pending.get("bins"))
            and ColorPriorStore._valid_attribution(pending.get("attribution"))
            and isinstance(pending.get("batch_id"), str)
        )

    @staticmethod
    def _valid_attribution(records):
        if not isinstance(records, list):
            return False
        for item in records:
            if not isinstance(item, dict):
                return False
            if not isinstance(item.get("source_id"), (str, int)):
                return False
            category = item.get("category")
            if category is not None and not isinstance(category, str):
                return False
            phash = item.get("phash")
            if phash is not None and (
                not isinstance(phash, str)
                or re.fullmatch(r"[0-9a-f]{16}", phash) is None
            ):
                return False
            for key in ("mean_a", "mean_b"):
                value = item.get(key)
                if value is not None and (
                    not isinstance(value, (int, float)) or not np.isfinite(value)
                ):
                    return False
        return True

    @staticmethod
    def _valid_bins(bins):
        if not isinstance(bins, list) or len(bins) != 8:
            return False
        for item in bins:
            if (
                not isinstance(item, dict)
                or not isinstance(item.get("count"), int)
                or item["count"] < 0
                or not isinstance(item.get("a_sum"), (int, float))
                or not isinstance(item.get("b_sum"), (int, float))
                or not np.isfinite(item["a_sum"])
                or not np.isfinite(item["b_sum"])
            ):
                return False
        return True

    def _load_prior(self):
        if os.path.isfile(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as stream:
                    prior = json.load(stream)
                if self._valid_prior(prior):
                    return prior
            except (OSError, ValueError, TypeError):
                pass
        directories = [self.backup_dir]
        if self.legacy_backup_dir != self.backup_dir and os.path.isdir(self.legacy_backup_dir):
            directories.append(self.legacy_backup_dir)
        for directory in directories:
            for backup in sorted(
                (name for name in os.listdir(directory) if name.startswith("color_prior_")),
                reverse=True,
            ):
                path = os.path.join(directory, backup)
                try:
                    with open(path, "rb") as stream:
                        content = stream.read()
                    expected = backup[len("color_prior_"):].rsplit("_", 1)[-1][:-5]
                    if hashlib.sha256(content).hexdigest() != expected:
                        continue
                    prior = json.loads(content.decode("utf-8"))
                    if self._valid_prior(prior):
                        _atomic_write(self.path, content)
                        return prior
                except (OSError, ValueError, TypeError, UnicodeDecodeError):
                    continue
        return self._empty_prior()

    def _load_pending(self):
        try:
            with open(self.pending_path, "r", encoding="utf-8") as stream:
                pending = json.load(stream)
            if self._valid_pending(pending):
                return pending
        except (OSError, ValueError, TypeError):
            pass
        return self._empty_pending()

    def known_source_ids(self):
        with self.lock:
            entries = self.prior["attribution"] + self.pending["attribution"]
            return {str(entry.get("source_id", "")) for entry in entries}

    def category_counts(self):
        counts = {term: 0 for term in SEARCH_TERMS}
        with self.lock:
            for entry in self.prior["attribution"] + self.pending["attribution"]:
                category = entry.get("category")
                if category in counts:
                    counts[category] += 1
        return counts

    @staticmethod
    def _perceptual_hash(image_bgr):
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        low_frequency = cv2.dct(small)[:8, :8]
        threshold = float(np.median(low_frequency[1:, :]))
        value = 0
        for coefficient in low_frequency.flat:
            value = (value << 1) | int(coefficient > threshold)
        return "{:016x}".format(value)

    def add_image(self, image_bgr, attribution):
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            return False
        height, width = image_bgr.shape[:2]
        if height < 1 or width < 1 or height * width > MAX_IMAGE_PIXELS:
            return False
        small = cv2.resize(image_bgr, (min(width, 256), min(height, 256)), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
        l_values = lab[:, :, 0].astype(np.int16)
        a_values = lab[:, :, 1].astype(np.float32) - 128.0
        b_values = lab[:, :, 2].astype(np.float32) - 128.0
        chromatic = (np.abs(a_values) + np.abs(b_values)) >= 8
        bin_index = np.minimum(l_values // 32, 7)
        image_bins = []
        for index in range(8):
            mask = (bin_index == index) & chromatic
            image_bins.append({
                "count": int(np.count_nonzero(mask)),
                "a_sum": float(a_values[mask].sum()),
                "b_sum": float(b_values[mask].sum()),
            })
        if not any(item["count"] for item in image_bins):
            return False
        phash = self._perceptual_hash(small)
        chromatic_pixels = chromatic
        mean_a = float(a_values[chromatic_pixels].mean())
        mean_b = float(b_values[chromatic_pixels].mean())
        with self.lock:
            if self.pending["image_count"] >= IMAGES_PER_UPDATE:
                self._commit_pending()
            if str(attribution.get("source_id", "")) in self.known_source_ids():
                return False
            current_hash = int(phash, 16)
            for previous in self.prior["attribution"] + self.pending["attribution"]:
                previous_hash = previous.get("phash")
                if not previous_hash:
                    continue
                hamming = (current_hash ^ int(previous_hash, 16)).bit_count()
                color_distance = math.hypot(
                    mean_a - float(previous.get("mean_a", 0)),
                    mean_b - float(previous.get("mean_b", 0)),
                )
                if (
                    hamming <= MAX_PERCEPTUAL_HASH_DISTANCE
                    and color_distance <= 10
                ):
                    return False
            if not self.pending["image_count"]:
                self.pending["batch_id"] = uuid.uuid4().hex
            self.pending["image_count"] += 1
            for target, incoming in zip(self.pending["bins"], image_bins):
                target["count"] += incoming["count"]
                target["a_sum"] += incoming["a_sum"]
                target["b_sum"] += incoming["b_sum"]
            record = dict(attribution)
            record.update({"phash": phash, "mean_a": mean_a, "mean_b": mean_b})
            self.pending["attribution"].append(record)
            _atomic_write(
                self.pending_path,
                json.dumps(self.pending, separators=(",", ":"), ensure_ascii=True).encode("utf-8"),
            )
            if self.pending["image_count"] >= IMAGES_PER_UPDATE:
                self._commit_pending()
        return True

    def _backup_current(self):
        with open(self.path, "rb") as stream:
            content = stream.read()
        digest = hashlib.sha256(content).hexdigest()
        timestamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
        backup_path = os.path.join(
            self.backup_dir, "color_prior_{}_{}.json".format(timestamp, digest)
        )
        _atomic_write(backup_path, content)
        backups = sorted(
            (os.path.join(self.backup_dir, name) for name in os.listdir(self.backup_dir)
             if name.startswith("color_prior_")),
            key=os.path.getmtime,
            reverse=True,
        )
        for old_path in backups[MAX_BACKUPS:]:
            os.remove(old_path)

    def _commit_pending(self):
        pending = self.pending
        batch_id = pending.get("batch_id", "")
        if self.prior.get("last_batch_id") != batch_id:
            for target, incoming in zip(self.prior["bins"], pending["bins"]):
                target["count"] += incoming["count"]
                target["a_sum"] += incoming["a_sum"]
                target["b_sum"] += incoming["b_sum"]
            known = {str(item.get("source_id", "")) for item in self.prior["attribution"]}
            self.prior["attribution"].extend(
                item for item in pending["attribution"]
                if str(item.get("source_id", "")) not in known
            )
            self.prior["image_count"] += pending["image_count"]
            self.prior["last_batch_id"] = batch_id
            content = json.dumps(
                self.prior, separators=(",", ":"), ensure_ascii=True
            ).encode("utf-8")
            _atomic_write(self.path, content)
        self._backup_current()
        self.pending = self._empty_pending()
        _atomic_write(
            self.pending_path,
            json.dumps(self.pending, separators=(",", ":"), ensure_ascii=True).encode("utf-8"),
        )

    def apply_lab(self, lab_image, strength=0.20):
        with self.lock:
            prior = self.prior
            if prior["image_count"] == 0:
                return lab_image
            result = lab_image.copy()
            is_float_lab = np.issubdtype(result.dtype, np.floating)
            luminance = result[:, :, 0].astype(np.float32)
            if is_float_lab:
                luminance = np.clip(luminance * 2.55, 0, 255)
                chroma_offset = 0.0
            else:
                luminance = luminance.astype(np.int16)
                chroma_offset = 128.0
            for index, values in enumerate(prior["bins"]):
                if values["count"] <= 0:
                    continue
                mask = np.minimum(luminance // 32, 7) == index
                if not np.any(mask):
                    continue
                target_a = values["a_sum"] / values["count"]
                target_b = values["b_sum"] / values["count"]
                for channel, target in ((1, target_a), (2, target_b)):
                    current = result[:, :, channel].astype(np.float32) - chroma_offset
                    delta = np.clip(target - current, -6.0, 6.0) * strength
                    adjusted = current + chroma_offset
                    adjusted[mask] += delta[mask]
                    if is_float_lab:
                        result[:, :, channel] = adjusted
                    else:
                        result[:, :, channel] = np.clip(
                            np.round(adjusted), 0, 255
                        ).astype(np.uint8)
            return result


class WikimediaColorLearner:
    def __init__(self, store, learned_dir, status_callback=None, request_timeout=20):
        self.store = store
        self.learned_dir = learned_dir
        self.status_callback = status_callback or (lambda _message: None)
        self.request_timeout = request_timeout
        self.settings_path = os.path.join(learned_dir, "online_learning_settings.json")
        self.temp_root = os.path.join(learned_dir, "temporary_downloads")
        os.makedirs(self.temp_root, exist_ok=True)
        for name in os.listdir(self.temp_root):
            if name.startswith("commons-"):
                path = os.path.join(self.temp_root, name)
                if os.path.isfile(path):
                    os.remove(path)
        self.settings = self._load_settings()
        self._last_request = 0.0
        self._blocked_until = 0.0
        self._request_lock = threading.Lock()

    def _load_settings(self):
        try:
            with open(self.settings_path, "r", encoding="utf-8") as stream:
                settings = json.load(stream)
            if isinstance(settings, dict):
                raw_offsets = settings.get("offsets", [])
                if not isinstance(raw_offsets, list):
                    raw_offsets = []
                offsets = []
                for index in range(len(SEARCH_TERMS)):
                    try:
                        offset = int(raw_offsets[index]) if index < len(raw_offsets) else 0
                    except (TypeError, ValueError):
                        offset = 0
                    offsets.append(max(0, min(offset, MAX_SEARCH_OFFSET)))
                try:
                    next_run = max(0.0, float(settings.get("next_run", 0) or 0))
                except (TypeError, ValueError):
                    next_run = 0
                try:
                    search_index = int(settings.get("search_index", 0)) % len(SEARCH_TERMS)
                except (TypeError, ValueError):
                    search_index = 0
                return {
                    "enabled": settings.get("enabled") is True,
                    "paused": settings.get("paused") is True,
                    "next_run": next_run,
                    "offsets": offsets,
                    "search_index": search_index,
                }
        except (OSError, ValueError, TypeError):
            pass
        return {
            "enabled": False,
            "paused": False,
            "next_run": 0,
            "offsets": [0] * len(SEARCH_TERMS),
        }

    def save_settings(self):
        _atomic_write(
            self.settings_path,
            json.dumps(self.settings, separators=(",", ":")).encode("utf-8"),
        )

    def _request(self, url, max_bytes, cancel_check=None):
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        response = None

        def check_cancelled():
            if cancel_check is not None and cancel_check():
                raise NetworkAccessPaused(
                    "Commons request paused because app network access is off "
                    "or video processing is active."
                )

        def wait_or_cancel(delay):
            deadline = time.monotonic() + max(0.0, delay)
            while True:
                check_cancelled()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return
                time.sleep(min(remaining, 0.25))

        for attempt in range(MAX_REQUEST_RETRIES + 1):
            while True:
                check_cancelled()
                with self._request_lock:
                    now = time.monotonic()
                    request_wait = max(
                        self._last_request + 1.0 - now if self._last_request else 0,
                        self._blocked_until - now,
                        0,
                    )
                    if request_wait <= 0:
                        self._last_request = now
                        break
                wait_or_cancel(request_wait)
            check_cancelled()
            try:
                response = urllib.request.urlopen(
                    request, timeout=self.request_timeout
                )
                break
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504):
                    exc.close()
                    raise
                retry_after = exc.headers.get("Retry-After", "")
                try:
                    delay = float(retry_after)
                except (TypeError, ValueError):
                    try:
                        retry_date = parsedate_to_datetime(retry_after)
                        delay = max(
                            0.0,
                            (retry_date - datetime.now(timezone.utc)).total_seconds(),
                        )
                    except (TypeError, ValueError, OverflowError):
                        delay = 0.0
                if delay <= 0:
                    delay = float(2 ** attempt)
                if exc.code == 429 and not retry_after:
                    delay = max(delay, 60.0)
                if exc.code in (429, 503) and delay > 300:
                    with self._request_lock:
                        self._blocked_until = max(
                            self._blocked_until, time.monotonic() + delay
                        )
                    exc.close()
                    raise CommonsRateLimitError(
                        "Wikimedia requested a longer retry delay; this batch stopped."
                    ) from exc
                if attempt == MAX_REQUEST_RETRIES:
                    if exc.code in (429, 503):
                        with self._request_lock:
                            self._blocked_until = max(
                                self._blocked_until, time.monotonic() + delay
                            )
                        exc.close()
                        raise CommonsRateLimitError(
                            "Wikimedia rate-limited the learning request; this batch stopped."
                        ) from exc
                    exc.close()
                    raise
                with self._request_lock:
                    self._blocked_until = max(
                        self._blocked_until, time.monotonic() + delay
                    )
                exc.close()
                wait_or_cancel(delay)
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                if attempt == MAX_REQUEST_RETRIES:
                    raise
                wait_or_cancel(float(2 ** attempt))
        try:
            length = response.headers.get("Content-Length")
            if length and int(length) > max_bytes:
                raise RuntimeError("Wikimedia response exceeded the configured size limit.")
            return response
        except Exception:
            response.close()
            raise

    def _search_page(self, term_index, cancel_check=None):
        offsets = self.settings["offsets"]
        while len(offsets) < len(SEARCH_TERMS):
            offsets.append(0)
        params = {
            "action": "query",
            "generator": "search",
            "gsrnamespace": "6",
            "gsrsearch": "filetype:bitmap " + SEARCH_TERMS[term_index],
            "gsroffset": str(offsets[term_index]),
            "gsrlimit": "50",
            "prop": "imageinfo",
            "iiprop": "url|extmetadata",
            "iiurlwidth": "256",
            "iiextmetadatalanguage": "en",
            "format": "json",
        }
        url = COMMONS_API + "?" + urllib.parse.urlencode(params)
        with self._request(url, MAX_API_BYTES, cancel_check) as response:
            raw = response.read(MAX_API_BYTES + 1)
        if len(raw) > MAX_API_BYTES:
            raise RuntimeError("Wikimedia API response exceeded the configured size limit.")
        data = json.loads(raw.decode("utf-8"))
        offsets[term_index] = (
            0 if offsets[term_index] >= MAX_SEARCH_OFFSET
            else offsets[term_index] + 50
        )
        self.save_settings()
        pages = data.get("query", {}).get("pages", {})
        return list(pages.values())

    def _choose_term_index(self):
        counts = self.store.category_counts()
        lowest_count = min(counts.values())
        start = int(self.settings.get("search_index", 0)) % len(SEARCH_TERMS)
        for offset in range(len(SEARCH_TERMS)):
            index = (start + offset) % len(SEARCH_TERMS)
            if counts[SEARCH_TERMS[index]] == lowest_count:
                return index
        return start

    def _candidate(self, page, category):
        if not isinstance(page, dict):
            return None
        imageinfo = page.get("imageinfo")
        if not isinstance(imageinfo, list) or not imageinfo:
            return None
        info = imageinfo[0]
        if not isinstance(info, dict):
            return None
        metadata = info.get("extmetadata", {})
        if not isinstance(metadata, dict):
            return None

        def metadata_value(key):
            field = metadata.get(key, {})
            return _plain_text(field.get("value", "")) if isinstance(field, dict) else ""

        license_name = metadata_value("LicenseShortName")
        if not _accepted_license(license_name):
            return None
        thumb_url = info.get("thumburl", "")
        if not isinstance(thumb_url, str):
            return None
        parsed = urllib.parse.urlparse(thumb_url)
        if parsed.scheme != "https" or parsed.hostname != IMAGE_HOST:
            return None
        page_id = str(page.get("pageid", ""))
        if not page_id:
            return None
        creator = metadata_value("Artist")
        attribution = metadata_value("Attribution")
        source_url = "https://commons.wikimedia.org/?curid=" + page_id
        return {
            "source_id": page_id,
            "title": _plain_text(page.get("title", "")),
            "category": category,
            "source_url": source_url,
            "creator": creator,
            "license": license_name,
            "license_url": metadata_value("LicenseUrl"),
            "attribution": attribution or creator or "Creator not provided by Commons metadata",
            "thumbnail_url": thumb_url,
        }

    def _download_and_process(self, candidate, cancel_check):
        photo_path = None
        try:
            with self._request(
                candidate["thumbnail_url"], MAX_IMAGE_BYTES, cancel_check
            ) as response:
                final_url = urllib.parse.urlparse(response.geturl())
                if final_url.scheme != "https" or final_url.hostname != IMAGE_HOST:
                    return False
                content_type = response.headers.get("Content-Type", "").lower()
                if not content_type.startswith("image/"):
                    return False
                fd, photo_path = tempfile.mkstemp(
                    prefix="commons-", suffix=".image", dir=self.temp_root
                )
                total = 0
                with os.fdopen(fd, "wb") as output:
                    while True:
                        if cancel_check():
                            return False
                        block = response.read(64 * 1024)
                        if not block:
                            break
                        total += len(block)
                        if total > MAX_IMAGE_BYTES:
                            return False
                        output.write(block)
            if cancel_check():
                return False
            with Image.open(photo_path) as decoded:
                width, height = decoded.size
                if (
                    decoded.format not in ("JPEG", "PNG", "WEBP", "GIF", "BMP", "TIFF")
                    or width < 1
                    or height < 1
                    or width > MAX_IMAGE_DIMENSION
                    or height > MAX_IMAGE_DIMENSION
                    or width * height > MAX_IMAGE_PIXELS
                ):
                    return False
            with open(photo_path, "rb") as source:
                encoded = np.frombuffer(source.read(MAX_IMAGE_BYTES + 1), dtype=np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if image is None:
                return False
            return self.store.add_image(image, {
                key: value for key, value in candidate.items()
                if key != "thumbnail_url"
            })
        finally:
            if photo_path and os.path.exists(photo_path):
                os.remove(photo_path)

    def run_batch(self, cancel_check=lambda: False):
        os.makedirs(self.temp_root, exist_ok=True)
        successful = 0
        known_ids = self.store.known_source_ids()
        attempted_ids = set(known_ids)
        candidates_examined = 0
        pages_examined = 0
        term_index = self._choose_term_index()
        in_flight = {}

        def collect_completed(block):
            nonlocal successful
            if not in_flight:
                return
            done, _ = wait(
                in_flight,
                timeout=None if block else 0,
                return_when=FIRST_COMPLETED,
            )
            for future in done:
                source_id = in_flight.pop(future)
                try:
                    learned = future.result()
                except NetworkAccessPaused:
                    raise
                except CommonsRateLimitError:
                    raise
                except Exception as exc:
                    self.status_callback(
                        "Skipped a Commons image that could not be processed: {}".format(exc)
                    )
                    continue
                if learned:
                    known_ids.add(source_id)
                    successful += 1
                    self.status_callback(
                        "Online learning: processed {} of {} licensed images.".format(
                            successful, IMAGES_PER_UPDATE
                        )
                    )

        try:
            with ThreadPoolExecutor(
                max_workers=MAX_DOWNLOAD_WORKERS,
                thread_name_prefix="commons-learning",
            ) as executor:
                while (
                    successful < IMAGES_PER_UPDATE
                    and candidates_examined < MAX_CANDIDATES_PER_BATCH
                    and pages_examined < MAX_SEARCH_PAGES_PER_BATCH
                    and not cancel_check()
                ):
                    searched_index = term_index
                    pages = self._search_page(searched_index, cancel_check)
                    pages_examined += 1
                    self.settings["search_index"] = (searched_index + 1) % len(SEARCH_TERMS)
                    self.save_settings()
                    for page in pages:
                        if (
                            cancel_check()
                            or successful + len(in_flight) >= IMAGES_PER_UPDATE
                            or candidates_examined >= MAX_CANDIDATES_PER_BATCH
                        ):
                            break
                        candidates_examined += 1
                        try:
                            candidate = self._candidate(
                                page, SEARCH_TERMS[searched_index]
                            )
                        except (AttributeError, IndexError, TypeError, ValueError):
                            continue
                        if not candidate or candidate["source_id"] in attempted_ids:
                            continue
                        attempted_ids.add(candidate["source_id"])
                        future = executor.submit(
                            self._download_and_process, candidate, cancel_check
                        )
                        in_flight[future] = candidate["source_id"]
                        if len(in_flight) >= MAX_DOWNLOAD_WORKERS:
                            collect_completed(block=True)
                    while in_flight:
                        collect_completed(block=True)
                    term_index = self._choose_term_index()
        except NetworkAccessPaused:
            return successful
        except Exception as exc:
            self.status_callback("Online learning paused after an error: {}".format(exc))
            raise
        finally:
            for name in os.listdir(self.temp_root):
                if not name.startswith("commons-"):
                    continue
                path = os.path.join(self.temp_root, name)
                if os.path.isfile(path):
                    os.remove(path)
            try:
                os.rmdir(self.temp_root)
            except OSError:
                pass
        if successful == IMAGES_PER_UPDATE:
            self.status_callback("Learned prior updated from 50 licensed images and backed up.")
        elif successful:
            self.status_callback(
                "Processed {} licensed images; the prior updates after {}.".format(
                    successful, IMAGES_PER_UPDATE
                )
            )
        return successful


class BackgroundLearningService:
    INTERVAL_SECONDS = 24 * 60 * 60

    def __init__(self, learner, status_callback=None, busy_callback=None):
        self.learner = learner
        self.status_callback = status_callback or (lambda _message: None)
        self.busy_callback = busy_callback or (lambda: False)
        self.condition = threading.Condition()
        self.closed = False
        self.thread = None
        self._busy_interrupted = False
        self.running = False
        self.last_error = None

    def snapshot(self):
        with self.condition:
            return {
                "enabled": self.learner.settings["enabled"],
                "paused": self.learner.settings["paused"],
                "running": self.running,
                "error": self.last_error,
                "next_run": self.learner.settings.get("next_run", 0) or 0,
            }

    def _status(self, message):
        self.status_callback(message)

    def start_if_enabled(self):
        with self.condition:
            if self.learner.settings["enabled"]:
                self._ensure_thread()
                self.condition.notify_all()

    def enable(self):
        with self.condition:
            self.learner.settings.update({"enabled": True, "paused": False, "next_run": 0})
            self.last_error = None
            self.learner.save_settings()
            self._ensure_thread()
            self.condition.notify_all()
        self._status("Online Commons learning enabled; it runs quietly about once per day.")

    def pause(self):
        with self.condition:
            self.learner.settings["paused"] = True
            self.learner.save_settings()
            self.condition.notify_all()
        self._status("Online learning paused.")

    def resume(self):
        with self.condition:
            self.learner.settings["enabled"] = True
            self.learner.settings["paused"] = False
            self.last_error = None
            self.learner.save_settings()
            self._ensure_thread()
            self.condition.notify_all()
        self._status("Online learning resumed.")

    def disable(self):
        with self.condition:
            self.learner.settings.update({"enabled": False, "paused": False})
            self.learner.save_settings()
            self.condition.notify_all()
        self._status("Online learning disabled; no image downloads will run.")

    def _ensure_thread(self):
        if self.thread is None or not self.thread.is_alive():
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def _run(self):
        while True:
            with self.condition:
                while (
                    not self.closed
                    and (
                        not self.learner.settings["enabled"]
                        or self.learner.settings["paused"]
                        or self.busy_callback()
                    )
                ):
                    self.condition.wait(timeout=1)
                if self.closed:
                    return
                due = float(self.learner.settings.get("next_run", 0) or 0)
                remaining = due - time.time()
                if remaining > 0:
                    self.condition.wait(timeout=min(remaining, 3600))
                    continue
            with self.condition:
                self._busy_interrupted = False
                self.running = True
                self.last_error = None
            try:
                self.learner.run_batch(self._cancelled)
            except Exception as exc:
                with self.condition:
                    self.last_error = str(exc)
                self._status("Commons learning failed; a retry will be scheduled: {}".format(exc))
            finally:
                with self.condition:
                    self.running = False
            with self.condition:
                if self.closed:
                    return
                if self.learner.settings["enabled"] and not self.learner.settings["paused"]:
                    if self._busy_interrupted:
                        self.learner.settings["next_run"] = 0
                    else:
                        self.learner.settings["next_run"] = time.time() + self.INTERVAL_SECONDS
                    self.learner.save_settings()

    def shutdown(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()

    def _cancelled(self):
        busy = self.busy_callback()
        with self.condition:
            if busy:
                self._busy_interrupted = True
            return (
                self.closed
                or not self.learner.settings["enabled"]
                or self.learner.settings["paused"]
                or busy
            )
