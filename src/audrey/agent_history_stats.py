"""Read-only, aggregate diagnostics for retained assignments across accounts."""

import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import median

# The suite and root replay commit together. A separate review can precede
# a final same-revision retest. Exclude time awaiting publication approval.
_REPORT = """
WITH recent AS (
  SELECT task_id,user_id FROM app_agent_tasks ORDER BY updated_at DESC,task_id DESC LIMIT 20
), releases AS (
  SELECT julianday(created_at) AS started, julianday(updated_at) AS finished,
         julianday(json_extract(steps_json,'$[1].test_result.tested_at')) AS paired_at,
         json_type(steps_json,'$[1].independent_check') IS NULL AS legacy,
         julianday(json_extract(steps_json,'$[1].independent_check.receipt.tested_at')) AS reviewed_at
  FROM recent JOIN app_agent_tasks USING(task_id,user_id)
  WHERE status='completed' AND coding_workspace=1 AND json_valid(steps_json)
    AND json_type(steps_json,'$[1].python_release')='text'
    AND json_extract(steps_json,'$[1].test_result.status')='passed'
    AND json_extract(steps_json,'$[1].release_check.acceptance.status')='passed'
    AND json_extract(steps_json,'$[1].test_result.revision')=json_extract(steps_json,'$[1].release_check.acceptance.revision')
    AND json_extract(steps_json,'$[1].release_check.sha256')=json_extract(steps_json,'$[2].release_download.sha256')
    AND (json_type(steps_json,'$[1].independent_check') IS NULL OR (
      json_extract(steps_json,'$[1].independent_check.sha256')=json_extract(steps_json,'$[1].release_check.sha256')
      AND json_extract(steps_json,'$[1].independent_check.receipt.revision')=json_extract(steps_json,'$[1].test_result.revision')
      AND json_extract(steps_json,'$[1].independent_check.receipt.preset')='python-acceptance'
      AND json_extract(steps_json,'$[1].independent_check.receipt.status')='passed'
      AND json_extract(steps_json,'$[1].independent_check.receipt.exit_code')=0
      AND json_extract(steps_json,'$[1].independent_check.receipt.tests_run')>=2
      AND json_extract(steps_json,'$[1].independent_check.receipt.skipped')=0
      AND json_extract(steps_json,'$[1].independent_check.receipt.failures')=0
      AND json_extract(steps_json,'$[1].independent_check.receipt.errors')=0
    ))
), verified AS (
  SELECT started, CASE WHEN legacy THEN paired_at ELSE max(paired_at,reviewed_at) END AS tested
  FROM releases
  WHERE paired_at BETWEEN started AND finished AND (legacy OR reviewed_at BETWEEN started AND finished)
), receipts AS (
  SELECT task_id,kind,state,json_type(receipt_json,'$.changed') AS changed,
         json_extract(receipt_json,'$.revision') AS revision
  FROM recent JOIN app_agent_actions USING(task_id,user_id) WHERE state!='pending'
), repeats AS (
  SELECT count(*)-1 AS extra FROM receipts
  WHERE kind IN ('workspace_test','workspace_repair') AND state='committed' AND typeof(revision)='integer' AND revision>0
  GROUP BY task_id,revision
), actions AS (
  SELECT count(*) FILTER (WHERE state='committed') AS committed,
         count(*) FILTER (WHERE state='rejected') AS rejected,
         count(*) FILTER (WHERE state='committed' AND kind IN ('workspace_edit','save_progress')
                           AND changed='false') AS unchanged
  FROM receipts
), questions AS (
  SELECT count(*) AS asked, count(answered_at) AS answered
  FROM recent JOIN app_agent_input_requests USING(task_id,user_id)
)
SELECT (SELECT count(*) FROM recent) AS agents, actions.*, questions.*,
       (SELECT coalesce(sum(extra),0) FROM repeats) AS repeated,
       (tested-started)*86400 AS seconds
FROM actions CROSS JOIN questions LEFT JOIN verified ON TRUE
ORDER BY tested DESC
"""


def history_lines(path: Path) -> list[str]:
    """Read one consistent WAL snapshot without running application migrations."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.row_factory = sqlite3.Row
        rows = db.execute(_REPORT).fetchall()

    totals = rows[0]  # The aggregate row survives even when no ZIP has passed.
    times = [row["seconds"] for row in rows if row["seconds"] is not None]
    timing = (f"n={len(times)} · median {median(times):.1f}s · latest {times[0]:.1f}s"
              if times else "no timed completions")
    return [
        f"Recently updated agents across accounts · {totals['agents']} retained (limit 20)",
        f"Completed Python ZIPs · creation to verified checks including waits and retries · {timing}",
        f"Retained actions (up to 64 per agent) · {totals['committed']} committed · {totals['rejected']} rejected",
        f"  Of those commits · {totals['unchanged']} saved without changes · "
        f"{totals['repeated']} retested the same revision for the same agent",
        f"Clarifications · {totals['asked']} asked · {totals['answered']} answered",
    ]
