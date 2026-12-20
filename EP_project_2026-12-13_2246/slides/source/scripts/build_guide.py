"""Rebuilds Presenter_guide.docx and Presenter_guide.pdf from Presenter_guide.md."""
import pathlib, subprocess
from playwright.sync_api import sync_playwright
D = pathlib.Path(__file__).parent
subprocess.run(['pandoc', 'Presenter_guide.md', '-o', 'Presenter_guide.docx'], cwd=D, check=True)
subprocess.run(['pandoc', '-s', '--mathml', '-H', '/tmp/pkgtest/guide_head.html', 'Presenter_guide.md', '-o', '/tmp/pkgtest/guide.html'], cwd=D, check=True)
with sync_playwright() as pw:
    b = pw.chromium.launch(executable_path="/opt/pw-browsers/chromium-1243/chrome-linux64/chrome", args=["--host-resolver-rules=MAP * ^NOTFOUND", "--no-sandbox"])
    pg = b.new_page(); pg.route("http*://**", lambda r: r.abort())
    pg.goto('file:///tmp/pkgtest/guide.html'); pg.wait_for_timeout(800)
    pg.pdf(path=str(D / 'Presenter_guide.pdf'), format='A4', print_background=True, prefer_css_page_size=True,
           display_header_footer=True, header_template='<span></span>',
           footer_template='<div style="font-size:8pt;color:#8A99AD;width:100%;text-align:center;font-family:Arial">Presenter’s guide · <span class="pageNumber"></span> / <span class="totalPages"></span></div>')
    b.close()
