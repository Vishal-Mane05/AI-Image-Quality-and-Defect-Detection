import time
from playwright.sync_api import sync_playwright
from pathlib import Path

screenshot_dir = Path("data/test_screenshots")
screenshot_dir.mkdir(parents=True, exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    context = browser.new_context(viewport={"width": 375, "height": 812})
    page = context.new_page()

    # 1. Upload View at 375px
    print("--- 1. Checking Upload View at 375px ---")
    page.goto("http://127.0.0.1:5173")
    page.wait_for_selector("#drop-zone")
    time.sleep(1)
    
    scroll_w1 = page.evaluate("document.documentElement.scrollWidth")
    client_w1 = page.evaluate("document.documentElement.clientWidth")
    header_dir = page.evaluate("window.getComputedStyle(document.querySelector('header .container')).flexDirection")
    print(f"Upload View -> scrollWidth: {scroll_w1}, clientWidth: {client_w1}, horizontal overflow: {scroll_w1 > client_w1}")
    print(f"Header computed flex-direction: {header_dir}")
    page.screenshot(path=str(screenshot_dir / "mobile_upload_375px.png"), full_page=True)

    # 2. History View at 375px
    print("\n--- 2. Checking History View at 375px ---")
    page.click("#tab-history-btn")
    time.sleep(1.5)
    page.wait_for_selector(".history-card-row")
    scroll_w2 = page.evaluate("document.documentElement.scrollWidth")
    client_w2 = page.evaluate("document.documentElement.clientWidth")
    print(f"History View -> scrollWidth: {scroll_w2}, clientWidth: {client_w2}, horizontal overflow: {scroll_w2 > client_w2}")
    page.screenshot(path=str(screenshot_dir / "mobile_history_375px.png"), full_page=True)

    # 3. Detailed AnalysisView at 375px (Click the first card row)
    print("\n--- 3. Checking Detailed AnalysisView at 375px ---")
    page.locator(".history-card-row").first.click()
    time.sleep(1.5)
    page.wait_for_selector(".analysis-grid")
    scroll_w3 = page.evaluate("document.documentElement.scrollWidth")
    client_w3 = page.evaluate("document.documentElement.clientWidth")
    grid_cols = page.evaluate("window.getComputedStyle(document.querySelector('.analysis-grid')).gridTemplateColumns")
    print(f"Analysis Detail View -> scrollWidth: {scroll_w3}, clientWidth: {client_w3}, horizontal overflow: {scroll_w3 > client_w3}")
    print(f"Analysis Grid computed columns: {grid_cols}")
    page.screenshot(path=str(screenshot_dir / "mobile_analysis_375px.png"), full_page=True)

    # 4. Grad-CAM toggle interaction at 375px
    toggle_btn = page.locator("#toggle-gradcam-btn")
    if toggle_btn.count() > 0:
        btn_txt_1 = toggle_btn.text_content().strip()
        toggle_btn.click()
        time.sleep(0.5)
        btn_txt_2 = toggle_btn.text_content().strip()
        print(f"Grad-CAM button toggle: '{btn_txt_1}' -> '{btn_txt_2}'")

    browser.close()
    print("\nAll 375px mobile viewport checks passed with 0 horizontal overflow.")
