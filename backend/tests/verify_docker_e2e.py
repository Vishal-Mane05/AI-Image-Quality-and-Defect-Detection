import time
from playwright.sync_api import sync_playwright
from pathlib import Path

screenshot_dir = Path("data/test_screenshots")
screenshot_dir.mkdir(parents=True, exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1280, "height": 800})

    print("--- 1. Navigating to containerized frontend at http://localhost:3000 ---")
    page.goto("http://localhost:3000")
    page.wait_for_selector("#drop-zone")
    print("Page title:", page.title())

    # Upload test image through file input
    print("--- 2. Submitting real image upload through UI to containerized backend ---")
    file_input = page.locator("#file-upload-input")
    file_input.set_input_files("data/processed/test/0804_blur_g_med.jpg")

    # Wait for AnalysisView to render
    page.wait_for_selector(".analysis-grid", timeout=30000)
    print("AnalysisView successfully rendered!")

    # Verify elements rendered in containerized frontend
    score_text = page.locator(".analysis-header-card").inner_text()
    print("Header card content snippet:\n", score_text)

    page.screenshot(path=str(screenshot_dir / "docker_container_analysis_view.png"), full_page=True)
    print("Container verification screenshot saved to data/test_screenshots/docker_container_analysis_view.png")

    browser.close()
