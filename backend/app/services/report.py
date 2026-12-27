"""Self-contained HTML report for one analysis."""

from __future__ import annotations

import base64
from html import escape
from pathlib import Path

from app.schemas.models import Analysis
from app.services import imagery

TITLES = {
    "classification": "Land-cover classification",
    "segmentation": "Land-cover map",
    "change_detection": "Change detection",
}
STYLE = """body{font:16px/1.55 system-ui,sans-serif;max-width:760px;margin:48px auto;padding:0 20px;
color:#1c2321}h1{font-size:28px;margin-bottom:4px}h2{font-size:18px;margin-top:32px}
table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:6px 10px 6px 0;
border-bottom:1px solid #d9ddd8}figure{display:inline-block;margin:0 12px 12px 0}
img{width:230px;image-rendering:pixelated;display:block}figcaption{font-size:13px;color:#5c6662}
.note{color:#5c6662}"""


def _figure(path: Path, caption: str) -> str:
    data = base64.b64encode(path.read_bytes()).decode()
    return (
        f'<figure><img src="data:image/png;base64,{data}" alt="{escape(caption)}">'
        f"<figcaption>{escape(caption)}</figcaption></figure>"
    )


def _table(rows: list[dict]) -> str:
    head = "".join(f"<th>{escape(k.replace('_', ' '))}</th>" for k in rows[0])
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in r.values()) + "</tr>" for r in rows
    )
    return f"<table><tr>{head}</tr>{body}</table>"


def write_report(path: Path, a: Analysis) -> None:
    labels = ["Before", "After"] if len(a.images) == 2 else ["Input"]
    figures = [
        _figure(imagery.preview(i.id), f"{n}: {i.name}")
        for n, i in zip(labels, a.images, strict=True)
    ]
    captions = {
        "overlay": "Prediction",
        "gradcam": "Grad-CAM",
        "uncertainty": "Uncertainty",
        "probability": "Change probability",
    }
    figures += [
        _figure(path.parent / f"{k}.png", c)
        for k, c in captions.items()
        if (path.parent / f"{k}.png").exists()
    ]
    rows = a.result.get("probabilities") or a.result.get("shares") or []
    headline = ""
    if "label" in a.result:
        headline = (
            f"<p><strong>{escape(a.result['label'])}</strong>, model probability "
            f"{a.result['confidence']:.1%}.</p>"
        )
    elif "changed_share" in a.result:
        headline = f"<p>{a.result['changed_share']:.2%} of pixels flagged as changed.</p>"
    test = ", ".join(f"{k.replace('_', ' ')} {v:.3f}" for k, v in (a.model.test or {}).items())
    origin = "Example image shipped with TerraScope" if a.origin == "example" else "User upload"
    facts = [
        ("Created", a.created),
        ("Image source", origin),
        ("Model", a.model.id),
        ("Test scores", test or "not measured"),
        ("Training runs", ", ".join(a.model.run_ids)),
        ("Uncertainty", a.uncertainty_method),
        ("Coordinate system", a.images[0].crs or "none"),
    ]
    path.write_text(
        f"<!doctype html><html lang=en><meta charset=utf-8><title>{TITLES[a.task]}</title>"
        f"<style>{STYLE}</style><h1>{TITLES[a.task]}</h1><p class=note>TerraScope analysis {a.id}"
        f"</p>{headline}{''.join(figures)}<h2>Result</h2>{_table(rows) if rows else ''}"
        "<h2>How it was made</h2><table>"
        + "".join(f"<tr><th>{escape(k)}</th><td>{escape(str(v))}</td></tr>" for k, v in facts)
        + "</table><h2>Read with care</h2><ul>"
        + "".join(
            f"<li>{escape(w)}</li>"
            for w in [*a.warnings, "Model probabilities are not guarantees of correctness."]
        )
        + "</ul></html>"
    )
