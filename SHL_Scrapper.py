# -*- coding: utf-8 -*-
"""
SHL Catalog Scraper (Fixed)
============================
Scrapes Individual Test Solutions from:
https://www.shl.com/products/product-catalog/

Output: catalog.json

Usage:
    pip install httpx beautifulsoup4
    python shl_scraper.py
"""

import httpx
import json
import time
import re
import logging
from bs4 import BeautifulSoup
from urllib.parse import urljoin

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
log = logging.getLogger(__name__)

BASE_URL = "https://www.shl.com"
CATALOG_URL = (
    "https://www.shl.com/products/product-catalog/"
    "?type=1&action_doFilteringForm=Search&f=1&start={start}"
)
PAGE_SIZE = 12
MAX_PAGES = 60
DELAY     = 1.2
OUTPUT    = "catalog.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

TEST_TYPE_MAP = {
    "A": "Ability & Aptitude",
    "B": "Biodata & Situational Judgement",
    "C": "Competencies",
    "E": "Assessment Exercises",
    "K": "Knowledge & Skills",
    "M": "Motivation",
    "P": "Personality & Behavior",
    "S": "Simulations",
    "W": "Work Style",
}


def get_page(client, url):
    try:
        resp = client.get(url, headers=HEADERS, timeout=20, follow_redirects=True)
        resp.raise_for_status()
        return BeautifulSoup(resp.text, "html.parser")
    except httpx.HTTPStatusError as e:
        log.warning(f"HTTP {e.response.status_code} for {url}")
        return None
    except httpx.RequestError as e:
        log.warning(f"Request error for {url}: {e}")
        return None


def scrape_listing_urls(client):
    results   = []
    seen_urls = set()
    empty_pages = 0

    for page_num in range(MAX_PAGES):
        start = page_num * PAGE_SIZE
        url   = CATALOG_URL.format(start=start)
        log.info(f"Listing page {page_num + 1}  (start={start})")

        soup = get_page(client, url)
        if soup is None:
            break

        page_links = {}
        for a in soup.select("a[href*='/product-catalog/view/']"):
            href = urljoin(BASE_URL, a["href"].split("?")[0].rstrip("/") + "/")
            name = a.get_text(strip=True)
            if href and name and href not in page_links:
                page_links[href] = name

        new_count = 0
        for href, name in page_links.items():
            if href not in seen_urls:
                seen_urls.add(href)
                results.append({"name": name, "url": href, "test_type_codes": []})
                new_count += 1

        log.info(f"  New items: {new_count}  |  Total so far: {len(results)}")

        if new_count == 0:
            empty_pages += 1
            if empty_pages >= 2:
                log.info("Pagination complete.")
                break
        else:
            empty_pages = 0

        time.sleep(DELAY)

    log.info(f"Total unique assessments: {len(results)}")
    return results


def scrape_detail(client, item):
    soup = get_page(client, item["url"])
    if soup is None:
        return item

    enriched = dict(item)
    all_text = soup.get_text(" ", strip=True)

    desc_tag = (
        soup.select_one("div.product-catalogue__description p") or
        soup.select_one("div.catalogue__description p") or
        soup.select_one("meta[name='description']")
    )
    if desc_tag:
        if desc_tag.name == "meta":
            enriched["description"] = desc_tag.get("content", "").strip()
        else:
            enriched["description"] = desc_tag.get_text(" ", strip=True)
    else:
        enriched["description"] = ""
        for p in soup.find_all("p"):
            txt = p.get_text(strip=True)
            if len(txt) > 60:
                enriched["description"] = txt
                break

    known_levels = [
        "Entry-Level", "Graduate", "Manager", "Director",
        "Executive", "Mid-Professional", "Professional Individual Contributor",
        "Supervisor", "Front Line Manager", "General Population",
    ]
    enriched["job_levels"]     = [lvl for lvl in known_levels if lvl in all_text]
    enriched["remote_testing"] = "remote" in all_text.lower()
    enriched["adaptive_irt"]   = "adaptive" in all_text.lower() or "IRT" in all_text

    badge_letters = []
    for tag in soup.select("span, td"):
        txt = tag.get_text(strip=True)
        if len(txt) == 1 and txt.upper() in TEST_TYPE_MAP:
            badge_letters.append(txt.upper())
    enriched["test_type_codes"] = list(dict.fromkeys(badge_letters))
    enriched["test_types"] = [
        TEST_TYPE_MAP[c] for c in enriched["test_type_codes"] if c in TEST_TYPE_MAP
    ] or _infer_types(all_text)

    m = re.search(r"(\d{1,3})\s*minute", all_text, re.IGNORECASE)
    enriched["duration_minutes"] = int(m.group(1)) if m else None

    return enriched


def _infer_types(text):
    types = []
    mapping = {
        "personality":  "Personality & Behavior",
        "cognitive":    "Ability & Aptitude",
        "ability":      "Ability & Aptitude",
        "reasoning":    "Ability & Aptitude",
        "knowledge":    "Knowledge & Skills",
        "skills":       "Knowledge & Skills",
        "simulation":   "Simulations",
        "situational":  "Biodata & Situational Judgement",
        "competenc":    "Competencies",
        "motivation":   "Motivation",
    }
    t = text.lower()
    for kw, label in mapping.items():
        if kw in t and label not in types:
            types.append(label)
    return types


def build_embed_text(item):
    parts = [
        f"Assessment: {item.get('name', '')}",
        f"Test types: {', '.join(item.get('test_types', []))}",
        f"Job levels: {', '.join(item.get('job_levels', []))}",
        f"Description: {item.get('description', '')}",
    ]
    if item.get("duration_minutes"):
        parts.append(f"Duration: {item['duration_minutes']} minutes")
    if item.get("remote_testing"):
        parts.append("Supports remote testing.")
    if item.get("adaptive_irt"):
        parts.append("Uses adaptive / IRT scoring.")
    return " | ".join(filter(None, parts))


def main():
    log.info("Starting SHL catalog scrape...")

    with httpx.Client() as client:
        items = scrape_listing_urls(client)
        if not items:
            log.error("No items found!")
            return

        catalog = []
        for i, item in enumerate(items, 1):
            log.info(f"[{i}/{len(items)}] Detail: {item['name']}")
            enriched = scrape_detail(client, item)
            enriched["embed_text"] = build_embed_text(enriched)
            catalog.append(enriched)
            time.sleep(DELAY)

    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2, ensure_ascii=False)

    log.info(f"Done! Saved {len(catalog)} assessments to '{OUTPUT}'")

    types_count = {}
    for item in catalog:
        for t in item.get("test_types", []):
            types_count[t] = types_count.get(t, 0) + 1
    log.info("Breakdown by test type:")
    for t, n in sorted(types_count.items(), key=lambda x: -x[1]):
        log.info(f"  {t}: {n}")


if __name__ == "__main__":
    main()