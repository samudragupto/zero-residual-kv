"""Playwright acceptance and layout-diagnostic checks for the DSS 2027 A0 poster.

Usage:
    python scripts/check_poster.py --diagnose          # Measure current HTML (before) without failing
    python scripts/check_poster.py                     # Export PDF+PNG and run all 8 acceptance tests
"""

from __future__ import annotations

import argparse
import functools
import http.server
import re
import socketserver
import sys
import threading
from pathlib import Path
from typing import Any

import cv2
import fitz  # PyMuPDF
from playwright.sync_api import sync_playwright

EXPECTED_QR_URL = "https://github.com/samudragupto/zero-residual-kv"
PAGE_W_MM = 841.0
PAGE_H_MM = 1189.0
MM_PER_PX = 25.4 / 96.0
PT_PER_PX = 0.75


def _find_chrome() -> str | None:
    for p in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ):
        if Path(p).is_file():
            return p
    return None


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass


def _start_server(root: Path) -> tuple[socketserver.TCPServer, int]:
    handler = functools.partial(_QuietHandler, directory=str(root))
    server = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = int(server.server_address[1])
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, port


def _measure_dom(page: Any) -> dict[str, Any]:
    return page.evaluate("""() => {
          const MM = 25.4 / 96;
          const PT = 0.75;
          const poster = document.querySelector('#poster') || document.querySelector('.poster-page');
          const pRect = poster.getBoundingClientRect();
          const footer = document.querySelector('footer');
          const fRect = footer ? footer.getBoundingClientRect() : null;

          const cols = Array.from(document.querySelectorAll('main .col, main .poster-col'));
          const colStats = cols.map((col) => {
            const cRect = col.getBoundingClientRect();
            const children = Array.from(col.children).filter(el => el.getBoundingClientRect().height > 0);
            const last = children[children.length - 1];
            const lastRect = last ? last.getBoundingClientRect() : cRect;
            const gaps = [];
            for (let i = 1; i < children.length; i++) {
              const prev = children[i - 1].getBoundingClientRect();
              const cur = children[i].getBoundingClientRect();
              gaps.push(+( (cur.top - prev.bottom) * MM ).toFixed(2));
            }
            const colOverflow = [];
            col.querySelectorAll('*').forEach(el => {
              if (el.closest('.katex-mathml')) return;
              const r = el.getBoundingClientRect();
              if (r.width === 0 || r.height === 0) return;
              if (r.right > cRect.right + 1.5 || r.left < cRect.left - 1.5 || r.bottom > cRect.bottom + 1.5) {
                colOverflow.push({ tag: el.tagName, cls: el.className.toString().slice(0, 30), overR: +((r.right - cRect.right)*MM).toFixed(1), overB: +((r.bottom - cRect.bottom)*MM).toFixed(1) });
              }
            });
            return {
              id: col.id,
              top_mm: +((cRect.top - pRect.top) * MM).toFixed(2),
              bottom_mm: +((cRect.bottom - pRect.top) * MM).toFixed(2),
              last_bottom_mm: +((lastRect.bottom - pRect.top) * MM).toFixed(2),
              empty_height_mm: +((cRect.bottom - lastRect.bottom) * MM).toFixed(2),
              gap_to_footer_mm: fRect ? +((fRect.top - lastRect.bottom) * MM).toFixed(2) : null,
              gaps_mm: gaps,
              max_gap_mm: gaps.length ? Math.max(...gaps) : 0,
              overflow_count: colOverflow.length,
              overflow_samples: colOverflow.slice(0, 5),
            };
          });

          // Safe margin check (15mm) for visible text & logo/QR/SVG elements
          const safe = 15 / MM;
          const safeViolations = [];
          const walker = document.createTreeWalker(poster, NodeFilter.SHOW_TEXT);
          let node;
          while ((node = walker.nextNode())) {
            if (!node.nodeValue || !node.nodeValue.trim()) continue;
            const parent = node.parentElement;
            if (!parent) continue;
            const tag = parent.tagName.toLowerCase();
            if (['script', 'style', 'noscript', 'title'].includes(tag)) continue;
            if (parent.closest('.katex-mathml')) continue;
            const range = document.createRange();
            range.selectNodeContents(node);
            const r = range.getBoundingClientRect();
            if (r.width === 0 || r.height === 0) continue;
            if (r.left < pRect.left + safe - 1 || r.right > pRect.right - safe + 1 || r.top < pRect.top + safe - 1 || r.bottom > pRect.bottom - safe + 1) {
              safeViolations.push({ text: node.nodeValue.trim().slice(0, 35), l: +((r.left-pRect.left)*MM).toFixed(1), t: +((r.top-pRect.top)*MM).toFixed(1), r: +((pRect.right-r.right)*MM).toFixed(1), b: +((pRect.bottom-r.bottom)*MM).toFixed(1) });
            }
          }
          poster.querySelectorAll('img, svg').forEach(el => {
            if (el.closest('.katex')) return;
            const r = el.getBoundingClientRect();
            if (r.width === 0 || r.height === 0) return;
            if (r.left < pRect.left + safe - 1 || r.right > pRect.right - safe + 1 || r.top < pRect.top + safe - 1 || r.bottom > pRect.bottom - safe + 1) {
              safeViolations.push({ tag: el.tagName, l: +((r.left-pRect.left)*MM).toFixed(1), t: +((r.top-pRect.top)*MM).toFixed(1), r: +((pRect.right-r.right)*MM).toFixed(1), b: +((pRect.bottom-r.bottom)*MM).toFixed(1) });
            }
          });

          // Images check
          const imgs = Array.from(poster.querySelectorAll('img')).map(img => ({
            src: img.getAttribute('src'),
            complete: img.complete,
            natW: img.naturalWidth,
            natH: img.naturalHeight,
            renW: +(img.getBoundingClientRect().width * MM).toFixed(1),
            renH: +(img.getBoundingClientRect().height * MM).toFixed(1),
          }));

          // Inline SVG arch diagram check
          const archSvg = poster.querySelector('.arch-wrap svg, .arch-svg svg');
          const qrSvg = poster.querySelector('.qr-svg svg');

          // Raw $ math check (outside script/style/code/katex)
          const rawDollars = [];
          const w2 = document.createTreeWalker(poster, NodeFilter.SHOW_TEXT);
          let n2;
          while ((n2 = w2.nextNode())) {
            if (!n2.nodeValue || !n2.nodeValue.includes('$')) continue;
            const p = n2.parentElement;
            if (!p) continue;
            if (['script', 'style', 'noscript', 'code', 'pre'].includes(p.tagName.toLowerCase())) continue;
            if (p.closest('.katex')) continue;
            rawDollars.push(n2.nodeValue.trim().slice(0, 60));
          }

          // Font size checks
          const getPt = (el) => +(parseFloat(getComputedStyle(el).fontSize) * PT).toFixed(2);
          const bodyMin = Math.min(...Array.from(poster.querySelectorAll('main p.body-text, main ul.editorial-list li, main ul.unboxed-stats li, .finding-text')).map(getPt));
          const captionMin = Math.min(...Array.from(poster.querySelectorAll('.caption')).map(getPt));
          const allTextMin = [];
          poster.querySelectorAll('h1, h2, h3, p, li, th, td, div, span, code, pre').forEach(el => {
            if (el.closest('svg') || el.closest('.katex')) return;
            const hasDirectText = Array.from(el.childNodes).some(c => c.nodeType === 3 && c.nodeValue.trim().length > 0);
            if (!hasDirectText) return;
            const pt = getPt(el);
            if (pt < 18.0) {
              allTextMin.push({ tag: el.tagName, cls: el.className.toString().slice(0, 28), pt, text: el.textContent.trim().slice(0, 30) });
            }
          });

          // Visible text (excluding scripts/styles/katex-mathml) for number audit
          const visibleText = (() => {
            const clone = poster.cloneNode(true);
            clone.querySelectorAll('script, style, noscript, .katex-mathml, .arch-wrap svg, .qr-svg svg').forEach(e => e.remove());
            return clone.innerText || clone.textContent || '';
          })();

          // Page overflow
          const posterOverflow = poster.scrollWidth > poster.clientWidth + 2 || poster.scrollHeight > poster.clientHeight + 2;

          // Loaded fonts
          const loadedFonts = Array.from(document.fonts).filter(f => f.status === 'loaded').map(f => `${f.family}:${f.weight}`);

          return {
            poster_w_mm: +(pRect.width * MM).toFixed(2),
            poster_h_mm: +(pRect.height * MM).toFixed(2),
            poster_scroll_w_mm: +(poster.scrollWidth * MM).toFixed(2),
            poster_scroll_h_mm: +(poster.scrollHeight * MM).toFixed(2),
            poster_overflow: posterOverflow,
            footer_top_mm: fRect ? +((fRect.top - pRect.top) * MM).toFixed(2) : null,
            col_stats: colStats,
            safe_violations: safeViolations.slice(0, 10),
            safe_violation_count: safeViolations.length,
            imgs,
            has_arch_svg: !!archSvg,
            arch_svg_size_mm: archSvg ? [+(archSvg.getBoundingClientRect().width*MM).toFixed(1), +(archSvg.getBoundingClientRect().height*MM).toFixed(1)] : null,
            has_qr_svg: !!qrSvg,
            qr_svg_size_mm: qrSvg ? [+(qrSvg.getBoundingClientRect().width*MM).toFixed(1), +(qrSvg.getBoundingClientRect().height*MM).toFixed(1)] : null,
            raw_dollars: rawDollars,
            body_min_pt: isFinite(bodyMin) ? bodyMin : null,
            caption_min_pt: isFinite(captionMin) ? captionMin : null,
            sub_18pt: allTextMin.slice(0, 10),
            sub_18pt_count: allTextMin.length,
            loaded_fonts: [...new Set(loadedFonts)].sort(),
            visible_text: visibleText,
          };
        }""")


def _audit_numbers(visible_text: str, md_path: Path) -> tuple[bool, list[str]]:
    """Verify every quantitative number on the rendered poster appears in the MD audit log."""
    md = md_path.read_text(encoding="utf-8")
    idx = md.find("## Claim-to-Source Audit Log")
    if idx == -1:
        return False, ["Missing '## Claim-to-Source Audit Log' section in companion Markdown"]
    audit_section = md[idx:]

    # Extract significant numeric tokens from poster text (decimals, scientific notation, comma-ints, percentages, multipliers)
    cleaned = re.sub(r"https?://\S+", "", visible_text)
    cleaned = re.sub(r"\barXiv:\d+\.\d+(?:v\d+)?\b", "", cleaned)
    cleaned = re.sub(r"\b[0-9a-f]{12,64}\b", "", cleaned)  # sha256 hashes
    cleaned = re.sub(r"Qwen2\.5-[\d.]+B", "", cleaned)
    cleaned = re.sub(r"sm_89|FP16|FNV-1a|Apache-2\.0|4-bit|2027|29 January", "", cleaned)

    tokens = set(
        re.findall(
            r"(?:\d{1,3}(?:,\d{3})+|\d+\.\d+(?:e[+-]?\d+)?|\d+(?:\.\d+)?×|\d+(?:\.\d+)?%)",
            cleaned,
        )
    )
    # Normalize unicode minus and whitespace
    audit_norm = audit_section.replace("−", "-").replace("×", "×").replace("{,}", ",")
    missing: list[str] = []
    for tok in sorted(tokens):
        tok_plain = tok.replace("×", "").replace("%", "")
        if tok in audit_norm or tok_plain in audit_norm:
            continue
        # Handle scientific notation formatting equivalence e.g. 1.970e-2 vs 1.970×10^-2
        m = re.match(r"^(\d+\.\d+)e([+-]?\d+)$", tok_plain)
        if m and (m.group(1) in audit_norm and m.group(2) in audit_norm):
            continue
        missing.append(tok)
    return len(missing) == 0, missing


def _decode_qr_from_png(png_path: Path) -> str:
    img = cv2.imread(str(png_path))
    if img is None:
        return ""
    det = cv2.QRCodeDetector()
    # Try full image first, then bottom-right quadrant crop (where QR lives on A0 poster)
    val, _, _ = det.detectAndDecode(img)
    if val:
        return val
    h, w = img.shape[:2]
    crop = img[int(h * 0.85) :, int(w * 0.78) :]
    val, _, _ = det.detectAndDecode(crop)
    if val:
        return val
    # Try upscaled crop with slight padding
    up = cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_NEAREST)
    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    val, _, _ = det.detectAndDecode(gray)
    return val or ""


def main() -> int:
    parser = argparse.ArgumentParser(description="Playwright acceptance test for DSS 2027 poster.")
    parser.add_argument("--html", default="outputs/dss2027_zrkv_poster.html")
    parser.add_argument("--md", default="outputs/dss2027_zrkv_poster.md")
    parser.add_argument("--pdf", default="outputs/dss2027_zrkv_poster.pdf")
    parser.add_argument("--png", default="outputs/dss2027_zrkv_poster.png")
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Report measurements only; allow network; do not fail.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    html_rel = Path(args.html).as_posix()
    pdf_path = repo_root / args.pdf
    png_path = repo_root / args.png
    md_path = repo_root / args.md

    chrome_exe = _find_chrome()
    server, port = _start_server(repo_root)
    url = f"http://127.0.0.1:{port}/{html_rel}"
    blocked_external: list[str] = []

    try:
        with sync_playwright() as p:
            launch_kw: dict[str, Any] = {"headless": True}
            if chrome_exe:
                launch_kw["executable_path"] = chrome_exe
            browser = p.chromium.launch(**launch_kw)
            context = browser.new_context(viewport={"width": 3179, "height": 4494})
            page = context.new_page()

            if not args.diagnose:

                def _block_ext(route: Any) -> None:
                    req_url = route.request.url
                    if req_url.startswith(f"http://127.0.0.1:{port}/") or req_url.startswith(
                        "data:"
                    ):
                        route.continue_()
                    else:
                        if "kaspersky-labs.com" not in req_url:
                            blocked_external.append(req_url)
                        route.abort()

                page.route("**/*", _block_ext)

            page.goto(url, wait_until="networkidle" if args.diagnose else "load")
            if args.diagnose:
                page.wait_for_timeout(3500)
            else:
                page.evaluate("() => document.fonts.ready")
                page.wait_for_timeout(600)

            page.emulate_media(media="print")
            page.wait_for_timeout(300)
            m = _measure_dom(page)

            if args.diagnose:
                pdf_tmp = repo_root / "outputs" / "_diagnose_tmp.pdf"
                page.pdf(
                    path=str(pdf_tmp),
                    width=f"{PAGE_W_MM}mm",
                    height=f"{PAGE_H_MM}mm",
                    print_background=True,
                    margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
                )
                doc = fitz.open(str(pdf_tmp))
                print("=== DIAGNOSE (CURRENT POSTER) ===")
                print(
                    f"PDF pages: {len(doc)} | size_mm: {doc[0].rect.width*25.4/72:.2f} x {doc[0].rect.height*25.4/72:.2f}"
                )
                doc.close()
                pdf_tmp.unlink(missing_ok=True)
                print(f"Footer top edge: {m['footer_top_mm']} mm")
                for c in m["col_stats"]:
                    print(
                        f"  {c['id']}: col_bottom={c['bottom_mm']} mm | last_elem_bottom={c['last_bottom_mm']} mm | "
                        f"empty_height={c['empty_height_mm']} mm | gap_to_footer={c['gap_to_footer_mm']} mm | max_gap={c['max_gap_mm']} mm"
                    )
                browser.close()
                return 0

            # Export final PDF via Playwright (exact A0 portrait, no margins)
            page.pdf(
                path=str(pdf_path),
                width=f"{PAGE_W_MM}mm",
                height=f"{PAGE_H_MM}mm",
                print_background=True,
                margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
            )
            browser.close()
    finally:
        server.shutdown()

    # Rasterise PDF to PNG via PyMuPDF (fitz)
    doc = fitz.open(str(pdf_path))
    n_pages = len(doc)
    pdf_w_mm = doc[0].rect.width * 25.4 / 72.0
    pdf_h_mm = doc[0].rect.height * 25.4 / 72.0
    pix = doc[0].get_pixmap(dpi=args.dpi)
    pix.save(str(png_path))
    doc.close()

    # High-res crop of bottom-right for reliable QR decoding if needed
    decoded_qr = _decode_qr_from_png(png_path)
    if not decoded_qr:
        doc2 = fitz.open(str(pdf_path))
        r = doc2[0].rect
        clip = fitz.Rect(r.width * 0.72, r.height * 0.85, r.width, r.height)
        pix_qr = doc2[0].get_pixmap(dpi=300, clip=clip)
        qr_tmp = repo_root / "outputs" / "_qr_crop_tmp.png"
        pix_qr.save(str(qr_tmp))
        doc2.close()
        decoded_qr = _decode_qr_from_png(qr_tmp)
        qr_tmp.unlink(missing_ok=True)

    # Audit numbers against MD log
    num_ok, num_missing = _audit_numbers(m["visible_text"], md_path)

    # Check citations: every [n] has a reference, every ref is cited, and all are VERIFIED
    ver_path = repo_root / "docs" / "references_verification.md"
    ver_text = ver_path.read_text(encoding="utf-8") if ver_path.is_file() else ""
    ref_items = re.findall(
        r"^\|\s*(\d+)\s*\|\s*`([^`]+)`\s*\|[^|]+\|\s*\*\*([A-Z]+)\*\*", ver_text, re.M
    )
    verified_nums = {int(n) for n, _k, st in ref_items if st == "VERIFIED"}
    unverified_nums = {int(n) for n, _k, st in ref_items if st != "VERIFIED"}

    # Look for [n] or [n, m] citation markers (only integers 1-9 to avoid array lists like [101, 202, ...])
    def _extract_cites(text: str) -> set[int]:
        nums: set[int] = set()
        for grp in re.findall(r"\[(\s*[1-9](?:\s*,\s*[1-9])*\s*)\]", text):
            for tok in grp.split(","):
                tok = tok.strip()
                if tok.isdigit() and 1 <= int(tok) <= 9:
                    nums.add(int(tok))
        return nums

    html_text = (repo_root / args.html).read_text(encoding="utf-8")
    body_part = (
        html_text.split('class="ref-ack-strip"')[0]
        if 'class="ref-ack-strip"' in html_text
        else html_text
    )
    body_no_tags = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", body_part, flags=re.S | re.I)
    body_no_tags = re.sub(r"<[^>]+>", " ", body_no_tags)
    cited_nums = _extract_cites(body_no_tags)
    ref_strip_part = (
        html_text.split('class="ref-ack-strip"')[1].split("<footer")[0]
        if 'class="ref-ack-strip"' in html_text
        else ""
    )
    ref_strip_text = re.sub(r"<[^>]+>", " ", ref_strip_part)
    listed_nums = _extract_cites(ref_strip_text)
    cite_ok = (
        bool(verified_nums) and not unverified_nums and cited_nums == listed_nums == verified_nums
    )
    cite_detail = f"cited={sorted(cited_nums)}, listed={sorted(listed_nums)}, verified={sorted(verified_nums)}, unverified={sorted(unverified_nums)}"

    # Check figure overlap test via make_figures.py --poster
    import subprocess

    fig_res = subprocess.run(
        [
            sys.executable,
            str(repo_root / "experiments" / "make_figures.py"),
            "--poster",
            "--figures-dir",
            str(repo_root / "figures" / "poster"),
        ],
        capture_output=True,
        text=True,
    )
    fig_overlap_ok = fig_res.returncode == 0 and "[overlap_check] PASS" in fig_res.stdout
    fig_overlap_detail = (
        f"rc={fig_res.returncode}, passes={fig_res.stdout.count('[overlap_check] PASS')}"
    )

    # Evaluate all checks
    col_bottoms = [c["last_bottom_mm"] for c in m["col_stats"]]
    col_spread = (max(col_bottoms) - min(col_bottoms)) if col_bottoms else 999.0
    max_empty = max((c["empty_height_mm"] for c in m["col_stats"]), default=999.0)
    max_gap = max((c["max_gap_mm"] for c in m["col_stats"]), default=999.0)
    col_overflows = sum(c["overflow_count"] for c in m["col_stats"])
    all_imgs_ok = len(m["imgs"]) >= 4 and all(i["complete"] and i["natW"] > 0 for i in m["imgs"])

    checks = [
        (
            "1. Single-page PDF at A0 (841×1189mm)",
            n_pages == 1 and abs(pdf_w_mm - PAGE_W_MM) <= 1.5 and abs(pdf_h_mm - PAGE_H_MM) <= 1.5,
            f"pages={n_pages}, size={pdf_w_mm:.2f}×{pdf_h_mm:.2f}mm",
        ),
        (
            "2. No overflow & 15mm safe margin clear",
            (not m["poster_overflow"]) and col_overflows == 0 and m["safe_violation_count"] == 0,
            f"poster_overflow={m['poster_overflow']}, col_overflows={col_overflows}, safe_violations={m['safe_violation_count']}",
        ),
        (
            "3. Column bottoms ≤8mm empty, ≤5mm spread",
            max_empty <= 8.0 and col_spread <= 5.0,
            f"max_empty={max_empty:.2f}mm, spread={col_spread:.2f}mm",
        ),
        ("4. Max inter-section gap ≤25mm", max_gap <= 25.0, f"max_gap={max_gap:.2f}mm"),
        (
            "5. Images loaded, no raw $, inline SVG present",
            all_imgs_ok
            and len(m["raw_dollars"]) == 0
            and m["has_arch_svg"]
            and len(blocked_external) == 0,
            f"imgs={len(m['imgs'])}, raw$={len(m['raw_dollars'])}, arch_svg={m['has_arch_svg']}, ext_blocked={len(blocked_external)}",
        ),
        (
            "6. Fonts: body≥24pt, captions≥20pt, min≥18pt",
            (m["body_min_pt"] or 0) >= 23.9
            and (m["caption_min_pt"] or 0) >= 19.9
            and m["sub_18pt_count"] == 0,
            f"body_min={m['body_min_pt']}pt, caption_min={m['caption_min_pt']}pt, sub18={m['sub_18pt_count']}",
        ),
        (
            "7. QR code decodes to exact repo URL",
            decoded_qr == EXPECTED_QR_URL and (m["qr_svg_size_mm"] or [0])[0] >= 45.0,
            f"decoded='{decoded_qr}', size={m['qr_svg_size_mm']}mm",
        ),
        ("8. Every poster number matches audit log", num_ok, f"missing={num_missing[:10]}"),
        ("9. Figure overlap test passes (all 4 figures)", fig_overlap_ok, fig_overlap_detail),
        ("10. Citations [n] match VERIFIED references", cite_ok, cite_detail),
    ]

    print("=== POSTER GEOMETRY & MEASUREMENTS ===")
    print(
        f"PDF: {pdf_path.name} ({pdf_w_mm:.2f} × {pdf_h_mm:.2f} mm, {n_pages} page(s)) | PNG: {png_path.name} ({args.dpi} DPI)"
    )
    print(
        f"Footer top edge: {m['footer_top_mm']} mm | Loaded fonts: {', '.join(m['loaded_fonts'][:12])}"
    )
    for c in m["col_stats"]:
        print(
            f"  {c['id']}: col_bottom={c['bottom_mm']} mm | last_elem_bottom={c['last_bottom_mm']} mm | "
            f"empty_height={c['empty_height_mm']} mm | gap_to_footer={c['gap_to_footer_mm']} mm | gaps={c['gaps_mm']}"
        )
    if m["safe_violations"]:
        print("Safe margin violations:", m["safe_violations"])
    for c in m["col_stats"]:
        if c["overflow_samples"]:
            print(f"Overflow samples ({c['id']}):", c["overflow_samples"])
    if m["sub_18pt"]:
        print("Sub-18pt elements:", m["sub_18pt"])
    if m["raw_dollars"]:
        print("Raw $ text:", m["raw_dollars"])
    if blocked_external:
        print("Blocked external requests:", blocked_external)
    print("\n=== ACCEPTANCE CHECKS ===")
    failed = 0
    for name, ok, detail in checks:
        tag = "PASS" if ok else "FAIL"
        if not ok:
            failed += 1
        print(f"  [{tag}] {name} — {detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
