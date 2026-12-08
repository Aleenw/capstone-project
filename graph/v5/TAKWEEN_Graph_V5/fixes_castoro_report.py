"""Fix for the Castoro multi-drawing report cell.

The failing line (notebook e31be955 / 8623317a, report cell):
    rows.append(dict(stem=d['stem'], status=d['status'], variant=name, **flatten(json.loads(p.read_text()))))
raises TypeError when the flattened graph has its own top-level 'status' key
(the graph status is 'candidate_requires_engineer_review').

Fix: keep the drawing status under 'status' and rename the graph's key to 'graph_status'.
"""


def merge_row(base, flat):
    """Merge flattened graph fields into a report row without key collisions."""
    row = dict(base)
    for k, v in flat.items():
        key = k if k not in row else f"graph_{k}"
        if key in row:
            raise KeyError(f"unresolvable collision on {k!r}")
        row[key] = v
    return row
