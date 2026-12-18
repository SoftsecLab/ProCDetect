"""Direct checks before reusing scored records."""

def validate_scored_inputs(rows, records, *, prompts=True):
    current = {r["id"]: r for r in records}
    seen = set()
    for row in rows:
        key = row.get("id")
        if key in seen or key not in current:
            raise ValueError("saved result has duplicate or unknown IDs; use --overwrite")
        seen.add(key)
        for field in ("HWT", "MGT") + (("HWT_prompt", "MGT_prompt") if prompts else ()):
            if row.get(field) != current[key].get(field):
                raise ValueError(f"saved result input {field} differs for ID {key}; use --overwrite")
