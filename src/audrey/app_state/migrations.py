"""Ordered, additive migrations for Audrey's canonical application database."""

from __future__ import annotations

PRIVATE_PROCESSING_GUARDS_SQL: tuple[str, ...] = (
    """
    CREATE TRIGGER IF NOT EXISTS trg_app_conversations_private_no_downgrade
    BEFORE UPDATE OF private_required ON app_conversations
    WHEN OLD.private_required = 1 AND NEW.private_required != 1
    BEGIN
    SELECT RAISE(ABORT, 'private conversation restriction cannot be weakened');
    END;
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_app_projects_private_no_downgrade
    BEFORE UPDATE OF private_required ON app_projects
    WHEN OLD.private_required = 1 AND NEW.private_required != 1
    BEGIN
    SELECT RAISE(ABORT, 'private project restriction cannot be weakened');
    END;
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_app_runs_private_snapshot_immutable
    BEFORE UPDATE OF private_required ON app_runs
    WHEN OLD.private_required != NEW.private_required
    BEGIN
    SELECT RAISE(ABORT, 'run processing restriction is immutable');
    END;
    """,
)

PROJECT_FILE_ORIGIN_GUARD_SQL = """
CREATE TRIGGER IF NOT EXISTS trg_app_project_files_origin_immutable
  BEFORE UPDATE OF origin ON app_project_files WHEN OLD.origin != NEW.origin
  BEGIN SELECT RAISE(ABORT, 'project file origin is immutable'); END
"""


WATCH_PAGE_COLUMN_DEFINITIONS = {
    "app_watches": {
        "additional_urls_json": (
            "TEXT NOT NULL DEFAULT '[]' "
            "CHECK (length(additional_urls_json)<=25000 AND json_valid(additional_urls_json) "
            "AND json_type(additional_urls_json)='array' AND json_array_length(additional_urls_json)<=2 "
            "AND (source_kind='public_page' OR additional_urls_json='[]'))"
        ),
    },
    "app_watch_operations": {
        "source_index": (
            "INTEGER NOT NULL DEFAULT 0 CHECK (typeof(source_index)='integer' AND source_index BETWEEN 0 AND 2)"
        ),
    },
}

WATCH_PAGE_TABLE_SQL = (
    """
    CREATE TABLE IF NOT EXISTS app_watch_page_baselines (
      watch_id TEXT NOT NULL REFERENCES app_watches(watch_id) ON DELETE CASCADE,
      url TEXT NOT NULL CHECK (length(url) BETWEEN 1 AND 4096),
      snapshot_id TEXT NOT NULL REFERENCES app_watch_snapshots(snapshot_id)
        DEFERRABLE INITIALLY DEFERRED,
      PRIMARY KEY (watch_id,url)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS app_watch_run_sources (
      run_id TEXT NOT NULL REFERENCES app_watch_runs(run_id) ON DELETE CASCADE,
      source_index INTEGER NOT NULL CHECK (typeof(source_index)='integer' AND source_index BETWEEN 0 AND 2),
      url TEXT NOT NULL CHECK (length(url) BETWEEN 1 AND 4096),
      baseline_snapshot_id TEXT REFERENCES app_watch_snapshots(snapshot_id),
      PRIMARY KEY (run_id,source_index),
      UNIQUE (run_id,url)
    );
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_app_watch_run_source_immutable
    BEFORE UPDATE ON app_watch_run_sources BEGIN
      SELECT RAISE(ABORT,'Watch source inputs are immutable');
    END;
    """,
    """
    CREATE TABLE IF NOT EXISTS app_watch_page_results (
      run_id TEXT NOT NULL,
      source_index INTEGER NOT NULL,
      snapshot_id TEXT REFERENCES app_watch_snapshots(snapshot_id),
      outcome TEXT NOT NULL CHECK (outcome IN ('baseline','unchanged','changed','failed')),
      significant INTEGER CHECK (significant IN (0,1)),
      report TEXT NOT NULL CHECK (length(CAST(report AS BLOB))<=16000),
      diff TEXT NOT NULL CHECK (length(CAST(diff AS BLOB))<=16000),
      PRIMARY KEY (run_id,source_index),
      FOREIGN KEY (run_id,source_index) REFERENCES app_watch_run_sources(run_id,source_index) ON DELETE CASCADE,
      CHECK ((outcome='failed' AND snapshot_id IS NULL AND significant IS NULL AND diff='')
          OR (outcome!='failed' AND snapshot_id IS NOT NULL))
    );
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_app_watch_page_result_immutable
    BEFORE UPDATE ON app_watch_page_results BEGIN
      SELECT RAISE(ABORT,'Watch source results are immutable');
    END;
    """,
)


AGENT_INPUT_REQUEST_BASE_DEFINITION = (
    "INTEGER NOT NULL DEFAULT 0 CHECK (typeof(input_request_base)='integer' AND input_request_base>=0)"
)

AGENT_PRIVATE_REQUIRED_DEFINITION = (
    "INTEGER NOT NULL DEFAULT 0 CHECK (typeof(private_required)='integer' AND private_required IN (0,1))"
)
AGENT_PRIVACY_GUARD_SQL = """
CREATE TRIGGER IF NOT EXISTS trg_app_agent_privacy_immutable
BEFORE UPDATE OF private_required ON app_agent_tasks
WHEN NEW.private_required != OLD.private_required
BEGIN
  SELECT RAISE(ABORT,'Agent privacy scope is immutable');
END;
"""

AGENT_INPUT_REQUEST_HISTORY_SQL = (
    """
    CREATE TABLE app_agent_input_requests_v50 (
      request_id TEXT PRIMARY KEY,
      user_id TEXT NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
      task_id TEXT NOT NULL REFERENCES app_agent_tasks(task_id) ON DELETE CASCADE,
      task_revision INTEGER NOT NULL CHECK (task_revision>=1),
      sequence_no INTEGER NOT NULL CHECK (sequence_no>=1),
      step_id TEXT NOT NULL CHECK (step_id IN ('plan','research')),
      question TEXT NOT NULL CHECK (length(CAST(question AS BLOB)) BETWEEN 1 AND 2000),
      answer TEXT CHECK (length(CAST(answer AS BLOB)) BETWEEN 1 AND 8000),
      created_at TEXT NOT NULL,
      answered_at TEXT,
      answer_revision INTEGER CHECK (answer_revision>=1),
      dismissed_at TEXT,
      notice_title TEXT NOT NULL CHECK (length(notice_title) BETWEEN 1 AND 100),
      read_at TEXT,
      UNIQUE (task_id,sequence_no),
      CHECK ((answer IS NULL AND answered_at IS NULL AND answer_revision IS NULL)
        OR (answer IS NOT NULL AND answered_at IS NOT NULL AND answer_revision IS NOT NULL))
    );
    """,
    """
    INSERT INTO app_agent_input_requests_v50
      (request_id,user_id,task_id,task_revision,sequence_no,step_id,question,answer,
       created_at,answered_at,answer_revision,dismissed_at,notice_title,read_at)
      SELECT request_id,user_id,task_id,task_revision,sequence_no,step_id,question,answer,
             created_at,answered_at,answer_revision,dismissed_at,notice_title,read_at
      FROM app_agent_input_requests;
    """,
    "DROP TABLE app_agent_input_requests;",
    "ALTER TABLE app_agent_input_requests_v50 RENAME TO app_agent_input_requests;",
    """
    CREATE UNIQUE INDEX idx_app_agent_input_pending
      ON app_agent_input_requests(task_id) WHERE answer IS NULL AND dismissed_at IS NULL;
    """,
    """
    CREATE INDEX idx_app_agent_input_owner_task
      ON app_agent_input_requests(user_id,task_id,created_at,request_id);
    """,
)


AGENT_CODING_WORKSPACE_DEFINITION = (
    "INTEGER NOT NULL DEFAULT 0 CHECK (typeof(coding_workspace)='integer' AND coding_workspace IN (0,1))"
)
CODING_WORKSPACE_SCHEMA_SQL = (
    """
    CREATE TRIGGER IF NOT EXISTS trg_app_agent_coding_workspace_immutable
      BEFORE UPDATE OF coding_workspace ON app_agent_tasks
      WHEN OLD.coding_workspace != NEW.coding_workspace
      BEGIN SELECT RAISE(ABORT,'Agent coding workspace access is immutable'); END;
    """,
    """
    CREATE TABLE IF NOT EXISTS app_coding_workspace_revisions (
      project_id TEXT NOT NULL,
      user_id TEXT NOT NULL,
      revision INTEGER NOT NULL CHECK (typeof(revision)='integer' AND revision>=1),
      files_json TEXT NOT NULL CHECK (length(CAST(files_json AS BLOB))<=262144
        AND json_valid(files_json) AND json_type(files_json)='object'),
      PRIMARY KEY (project_id,user_id,revision),
      FOREIGN KEY (project_id,user_id) REFERENCES app_projects(project_id,user_id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TRIGGER IF NOT EXISTS trg_app_coding_workspace_revision_immutable
      BEFORE UPDATE ON app_coding_workspace_revisions
      BEGIN SELECT RAISE(ABORT,'Coding workspace revisions are immutable'); END;
    """,
)
CODING_WORKSPACE_EVENT_SCHEMA_SQL = (
    """
    CREATE TABLE app_agent_events_v52 (
      task_id TEXT NOT NULL REFERENCES app_agent_tasks(task_id) ON DELETE CASCADE,
      user_id TEXT NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
      seq INTEGER NOT NULL CHECK (typeof(seq)='integer' AND seq>=1),
      attempt INTEGER NOT NULL CHECK (typeof(attempt)='integer' AND attempt>=1),
      fence INTEGER NOT NULL CHECK (typeof(fence)='integer' AND fence>=1),
      stage TEXT NOT NULL CHECK (stage IN ('plan','research','review','title')),
      kind TEXT NOT NULL CHECK (kind IN ('stage','model','tool')),
      state TEXT NOT NULL CHECK (state IN ('started','completed','failed','interrupted')),
      tool TEXT CHECK (tool IN ('web_search','web_fetch','create_file','read_selected_file','search_selected_file','read_output_file','calculate','save_progress','coding_workspace')),
      created_at TEXT NOT NULL,
      finished_at TEXT,
      duration_ms INTEGER CHECK (duration_ms IS NULL OR (typeof(duration_ms)='integer' AND duration_ms>=0)),
      input_tokens INTEGER CHECK (input_tokens IS NULL OR (typeof(input_tokens)='integer' AND input_tokens>=0)),
      output_tokens INTEGER CHECK (output_tokens IS NULL OR (typeof(output_tokens)='integer' AND output_tokens>=0)),
      PRIMARY KEY (task_id,seq),
      FOREIGN KEY (task_id,user_id) REFERENCES app_agent_tasks(task_id,user_id) ON DELETE CASCADE,
      CHECK ((kind='tool' AND tool IS NOT NULL AND
                (stage='research' OR (stage='review' AND tool IN ('create_file','read_selected_file','search_selected_file','read_output_file','calculate','coding_workspace'))))
             OR (kind!='tool' AND tool IS NULL)),
      CHECK (stage!='title' OR kind='model'),
      CHECK (kind='model' OR (input_tokens IS NULL AND output_tokens IS NULL)),
      CHECK ((state='started' AND finished_at IS NULL AND duration_ms IS NULL
                AND input_tokens IS NULL AND output_tokens IS NULL)
             OR (state!='started' AND finished_at IS NOT NULL))
    );
    """,
    """
    INSERT INTO app_agent_events_v52
      (task_id,user_id,seq,attempt,fence,stage,kind,state,tool,created_at,finished_at,duration_ms,input_tokens,output_tokens)
      SELECT task_id,user_id,seq,attempt,fence,stage,kind,state,tool,created_at,finished_at,duration_ms,input_tokens,output_tokens
      FROM app_agent_events;
    """,
    "DROP TABLE app_agent_events;",
    "ALTER TABLE app_agent_events_v52 RENAME TO app_agent_events;",
    "CREATE INDEX idx_app_agent_events_owner ON app_agent_events(user_id,task_id,seq);",
)


AGENT_EVENT_MODEL_DEFINITION = (
    "TEXT CHECK (model IS NULL OR (kind='model' AND typeof(model)='text' "
    "AND length(model) BETWEEN 1 AND 200 AND instr(model,char(0))=0 "
    "AND model NOT GLOB '*[^a-zA-Z0-9._:/-]*'))"
)
AGENT_EVENT_WORKSPACE_DEFINITION = (
    "TEXT CHECK (workspace_json IS NULL OR (kind='tool' AND tool='coding_workspace' "
    "AND typeof(workspace_json)='text' AND length(CAST(workspace_json AS BLOB))<=512 "
    "AND json_valid(workspace_json) AND json_type(workspace_json)='object'))"
)

MIGRATIONS: tuple[tuple[int, str], ...] = (
    (
        1,
        """
        CREATE TABLE IF NOT EXISTS app_users (
          user_id            TEXT PRIMARY KEY,
          storage_namespace  TEXT NOT NULL UNIQUE,
          current_email      TEXT NOT NULL,
          display_name       TEXT NOT NULL DEFAULT '',
          role               TEXT NOT NULL CHECK (role IN ('user', 'admin')),
          status             TEXT NOT NULL DEFAULT 'active'
                             CHECK (status IN ('active', 'disabled')),
          created_at         TEXT NOT NULL,
          updated_at         TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS external_identities (
          provider       TEXT NOT NULL,
          subject        TEXT NOT NULL,
          user_id        TEXT NOT NULL,
          email          TEXT NOT NULL,
          created_at     TEXT NOT NULL,
          last_seen_at   TEXT NOT NULL,
          PRIMARY KEY (provider, subject),
          FOREIGN KEY (user_id) REFERENCES app_users(user_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_external_identities_user
          ON external_identities(user_id);
        """,
    ),
    (
        2,
        """
        CREATE TABLE IF NOT EXISTS personal_access_tokens (
          token_id       TEXT PRIMARY KEY,
          user_id        TEXT NOT NULL,
          name           TEXT NOT NULL,
          secret_hash    TEXT NOT NULL UNIQUE,
          scopes_json    TEXT NOT NULL,
          created_at     TEXT NOT NULL,
          expires_at     TEXT NOT NULL,
          last_used_at   TEXT,
          revoked_at     TEXT,
          FOREIGN KEY (user_id) REFERENCES app_users(user_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_personal_access_tokens_user
          ON personal_access_tokens(user_id);
        """,
    ),
    (
        3,
        """
        CREATE TABLE IF NOT EXISTS user_preferences (
          user_id                    TEXT PRIMARY KEY,
          timezone                   TEXT NOT NULL DEFAULT 'UTC',
          persona                    TEXT NOT NULL DEFAULT '',
          response_preferences_json TEXT NOT NULL DEFAULT '{}',
          created_at                 TEXT NOT NULL,
          updated_at                 TEXT NOT NULL,
          FOREIGN KEY (user_id) REFERENCES app_users(user_id) ON DELETE CASCADE
        );

        INSERT OR IGNORE INTO user_preferences
          (user_id, timezone, persona, response_preferences_json, created_at, updated_at)
        SELECT user_id, 'UTC', '', '{}', created_at, updated_at FROM app_users;

        CREATE TABLE IF NOT EXISTS app_conversations (
          conversation_id TEXT PRIMARY KEY,
          user_id          TEXT NOT NULL,
          title            TEXT NOT NULL DEFAULT '',
          default_mode     TEXT NOT NULL DEFAULT 'auto'
                           CHECK (default_mode IN
                             ('auto', 'fast', 'deep', 'research', 'local', 'cloud')),
          created_at       TEXT NOT NULL,
          updated_at       TEXT NOT NULL,
          last_message_at  TEXT,
          archived_at      TEXT,
          UNIQUE (conversation_id, user_id),
          FOREIGN KEY (user_id) REFERENCES app_users(user_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_app_conversations_user_activity
          ON app_conversations(user_id, last_message_at DESC, created_at DESC);

        CREATE TABLE IF NOT EXISTS app_runs (
          run_id            TEXT PRIMARY KEY,
          conversation_id   TEXT NOT NULL,
          user_id           TEXT NOT NULL,
          mode              TEXT NOT NULL CHECK (mode IN
                              ('auto', 'fast', 'deep', 'research', 'local', 'cloud')),
          status            TEXT NOT NULL CHECK (status IN
                              ('running', 'succeeded', 'cancelled', 'failed')),
          started_at        TEXT NOT NULL,
          completed_at      TEXT,
          finish_reason     TEXT NOT NULL DEFAULT '',
          error_code        TEXT NOT NULL DEFAULT '',
          virtual_model     TEXT NOT NULL DEFAULT '',
          concrete_model    TEXT NOT NULL DEFAULT '',
          prompt_tokens     INTEGER NOT NULL DEFAULT 0 CHECK (prompt_tokens >= 0),
          completion_tokens INTEGER NOT NULL DEFAULT 0 CHECK (completion_tokens >= 0),
          UNIQUE (run_id, conversation_id, user_id),
          CHECK (
            (status = 'running' AND completed_at IS NULL)
            OR (status != 'running' AND completed_at IS NOT NULL)
          ),
          FOREIGN KEY (conversation_id, user_id)
            REFERENCES app_conversations(conversation_id, user_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_app_runs_conversation_started
          ON app_runs(user_id, conversation_id, started_at, run_id);

        CREATE TRIGGER IF NOT EXISTS trg_app_runs_terminal_immutable
        BEFORE UPDATE OF status ON app_runs
        WHEN OLD.status != 'running'
        BEGIN
          SELECT RAISE(ABORT, 'terminal run outcome is immutable');
        END;

        CREATE TABLE IF NOT EXISTS app_messages (
          message_id      TEXT PRIMARY KEY,
          conversation_id TEXT NOT NULL,
          user_id         TEXT NOT NULL,
          run_id          TEXT,
          sequence_no     INTEGER NOT NULL CHECK (sequence_no > 0),
          role            TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'tool')),
          status          TEXT NOT NULL CHECK (status IN
                            ('in_progress', 'completed', 'incomplete')),
          content         TEXT NOT NULL DEFAULT '',
          created_at      TEXT NOT NULL,
          updated_at      TEXT NOT NULL,
          UNIQUE (conversation_id, sequence_no),
          FOREIGN KEY (conversation_id, user_id)
            REFERENCES app_conversations(conversation_id, user_id) ON DELETE CASCADE,
          FOREIGN KEY (run_id, conversation_id, user_id)
            REFERENCES app_runs(run_id, conversation_id, user_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_app_messages_owner_order
          ON app_messages(user_id, conversation_id, sequence_no);

        CREATE UNIQUE INDEX IF NOT EXISTS idx_app_messages_run_user
          ON app_messages(run_id) WHERE role = 'user';

        CREATE UNIQUE INDEX IF NOT EXISTS idx_app_messages_run_assistant
          ON app_messages(run_id) WHERE role = 'assistant';
        """,
    ),
    (
        4,
        """
        CREATE TABLE IF NOT EXISTS app_chat_projections (
          projection_id       TEXT PRIMARY KEY,
          user_id             TEXT NOT NULL,
          conversation_id     TEXT NOT NULL,
          user_message_id     TEXT,
          assistant_message_id TEXT,
          partial             INTEGER NOT NULL DEFAULT 0
                              CHECK (partial IN (0, 1)),
          virtual_model       TEXT NOT NULL DEFAULT '',
          concrete_model      TEXT NOT NULL DEFAULT '',
          prompt_tokens       INTEGER NOT NULL DEFAULT 0
                              CHECK (prompt_tokens >= 0),
          completion_tokens   INTEGER NOT NULL DEFAULT 0
                              CHECK (completion_tokens >= 0),
          created_at          TEXT NOT NULL,
          enqueued_at         TEXT,
          attempts            INTEGER NOT NULL DEFAULT 0
                              CHECK (attempts >= 0),
          last_attempt_at     TEXT,
          last_error          TEXT NOT NULL DEFAULT '',
          next_attempt_at     TEXT NOT NULL,
          CHECK (user_message_id IS NOT NULL OR assistant_message_id IS NOT NULL),
          UNIQUE (user_message_id, assistant_message_id),
          FOREIGN KEY (conversation_id, user_id)
            REFERENCES app_conversations(conversation_id, user_id) ON DELETE CASCADE,
          FOREIGN KEY (user_message_id)
            REFERENCES app_messages(message_id) ON DELETE CASCADE,
          FOREIGN KEY (assistant_message_id)
            REFERENCES app_messages(message_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_app_chat_projections_due
          ON app_chat_projections(enqueued_at, next_attempt_at, created_at);

        CREATE INDEX IF NOT EXISTS idx_app_chat_projections_user
          ON app_chat_projections(user_id, enqueued_at, next_attempt_at);

        CREATE TABLE IF NOT EXISTS app_chat_projection_deletions (
          deletion_id       TEXT PRIMARY KEY,
          user_id           TEXT NOT NULL,
          conversation_id   TEXT NOT NULL,
          requested_at      TEXT NOT NULL,
          completed_at      TEXT,
          attempts          INTEGER NOT NULL DEFAULT 0
                            CHECK (attempts >= 0),
          last_attempt_at   TEXT,
          last_error        TEXT NOT NULL DEFAULT '',
          next_attempt_at   TEXT NOT NULL,
          UNIQUE (user_id, conversation_id),
          FOREIGN KEY (user_id) REFERENCES app_users(user_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_app_chat_projection_deletions_due
          ON app_chat_projection_deletions(
            completed_at, next_attempt_at, requested_at
          );

        CREATE INDEX IF NOT EXISTS idx_app_chat_projection_deletions_user
          ON app_chat_projection_deletions(
            user_id, completed_at, next_attempt_at
          );

        """,
    ),
    (
        5,
        """
        PRAGMA legacy_alter_table = ON;

        ALTER TABLE app_runs RENAME TO app_runs_before_video_mode;

        CREATE TABLE app_runs (
          run_id            TEXT PRIMARY KEY,
          conversation_id   TEXT NOT NULL,
          user_id           TEXT NOT NULL,
          mode              TEXT NOT NULL CHECK (mode IN
                              ('auto', 'fast', 'deep', 'research', 'local', 'cloud',
                               'video')),
          status            TEXT NOT NULL CHECK (status IN
                              ('running', 'succeeded', 'cancelled', 'failed')),
          started_at        TEXT NOT NULL,
          completed_at      TEXT,
          finish_reason     TEXT NOT NULL DEFAULT '',
          error_code        TEXT NOT NULL DEFAULT '',
          virtual_model     TEXT NOT NULL DEFAULT '',
          concrete_model    TEXT NOT NULL DEFAULT '',
          prompt_tokens     INTEGER NOT NULL DEFAULT 0 CHECK (prompt_tokens >= 0),
          completion_tokens INTEGER NOT NULL DEFAULT 0 CHECK (completion_tokens >= 0),
          UNIQUE (run_id, conversation_id, user_id),
          CHECK (
            (status = 'running' AND completed_at IS NULL)
            OR (status != 'running' AND completed_at IS NOT NULL)
          ),
          FOREIGN KEY (conversation_id, user_id)
            REFERENCES app_conversations(conversation_id, user_id) ON DELETE CASCADE
        );

        INSERT INTO app_runs
          (run_id, conversation_id, user_id, mode, status, started_at,
           completed_at, finish_reason, error_code, virtual_model, concrete_model,
           prompt_tokens, completion_tokens)
        SELECT run_id, conversation_id, user_id, mode, status, started_at,
               completed_at, finish_reason, error_code, virtual_model, concrete_model,
               prompt_tokens, completion_tokens
        FROM app_runs_before_video_mode;

        DROP TABLE app_runs_before_video_mode;

        CREATE INDEX idx_app_runs_conversation_started
          ON app_runs(user_id, conversation_id, started_at, run_id);

        CREATE TRIGGER trg_app_runs_terminal_immutable
        BEFORE UPDATE OF status ON app_runs
        WHEN OLD.status != 'running'
        BEGIN
          SELECT RAISE(ABORT, 'terminal run outcome is immutable');
        END;

        ALTER TABLE app_conversations
          RENAME TO app_conversations_before_video_mode;

        CREATE TABLE app_conversations (
          conversation_id TEXT PRIMARY KEY,
          user_id          TEXT NOT NULL,
          title            TEXT NOT NULL DEFAULT '',
          default_mode     TEXT NOT NULL DEFAULT 'auto'
                           CHECK (default_mode IN
                             ('auto', 'fast', 'deep', 'research', 'local', 'cloud',
                              'video')),
          created_at       TEXT NOT NULL,
          updated_at       TEXT NOT NULL,
          last_message_at  TEXT,
          archived_at      TEXT,
          UNIQUE (conversation_id, user_id),
          FOREIGN KEY (user_id) REFERENCES app_users(user_id) ON DELETE CASCADE
        );

        INSERT INTO app_conversations
          (conversation_id, user_id, title, default_mode, created_at, updated_at,
           last_message_at, archived_at)
        SELECT conversation_id, user_id, title, default_mode, created_at, updated_at,
               last_message_at, archived_at
        FROM app_conversations_before_video_mode;

        DROP TABLE app_conversations_before_video_mode;

        CREATE INDEX idx_app_conversations_user_activity
          ON app_conversations(user_id, last_message_at DESC, created_at DESC);

        PRAGMA legacy_alter_table = OFF;
        """,
    ),
    (
        6,
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_app_messages_owner_id
          ON app_messages(message_id, conversation_id, user_id);

        CREATE TABLE IF NOT EXISTS app_message_attachments (
          message_id      TEXT NOT NULL,
          conversation_id TEXT NOT NULL,
          user_id         TEXT NOT NULL,
          position        INTEGER NOT NULL CHECK (position >= 0),
          file_id         TEXT NOT NULL,
          filename        TEXT NOT NULL,
          mime            TEXT NOT NULL,
          kind            TEXT NOT NULL CHECK (kind IN ('text', 'image', 'video')),
          bytes           INTEGER NOT NULL CHECK (bytes >= 0),
          PRIMARY KEY (message_id, position),
          UNIQUE (message_id, file_id),
          FOREIGN KEY (message_id, conversation_id, user_id)
            REFERENCES app_messages(message_id, conversation_id, user_id)
            ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_app_message_attachments_owner
          ON app_message_attachments(user_id, conversation_id, message_id, position);
        """,
    ),
    (
        7,
        """
        PRAGMA legacy_alter_table = ON;

        ALTER TABLE app_users RENAME TO app_users_before_access_groups;

        CREATE TABLE app_users (
          user_id            TEXT PRIMARY KEY,
          storage_namespace  TEXT NOT NULL UNIQUE,
          current_email      TEXT NOT NULL,
          display_name       TEXT NOT NULL DEFAULT '',
          role               TEXT NOT NULL CHECK (role IN ('user', 'admin')),
          status             TEXT NOT NULL DEFAULT 'active'
                             CHECK (status IN ('pending', 'active', 'disabled')),
          created_at         TEXT NOT NULL,
          updated_at         TEXT NOT NULL
        );

        INSERT INTO app_users
          (user_id, storage_namespace, current_email, display_name, role, status,
           created_at, updated_at)
        SELECT user_id, storage_namespace, current_email, display_name, role, status,
               created_at, updated_at
        FROM app_users_before_access_groups;

        DROP TABLE app_users_before_access_groups;

        CREATE TABLE IF NOT EXISTS access_groups (
          group_id    TEXT PRIMARY KEY,
          label       TEXT NOT NULL,
          description TEXT NOT NULL DEFAULT '',
          system      INTEGER NOT NULL DEFAULT 1 CHECK (system IN (0, 1)),
          created_at  TEXT NOT NULL
        );

        INSERT OR IGNORE INTO access_groups
          (group_id, label, description, system, created_at)
        VALUES
          ('users', 'Users', 'Approved Audrey users.', 1,
           strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now')),
          ('testers', 'Testers', 'Users with preview feature and model access.', 1,
           strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now')),
          ('admins', 'Admins', 'Audrey administrators.', 1,
           strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now'));

        CREATE TABLE IF NOT EXISTS user_group_memberships (
          user_id            TEXT NOT NULL,
          group_id           TEXT NOT NULL,
          granted_by_user_id TEXT,
          granted_at         TEXT NOT NULL,
          PRIMARY KEY (user_id, group_id),
          FOREIGN KEY (user_id) REFERENCES app_users(user_id) ON DELETE CASCADE,
          FOREIGN KEY (group_id) REFERENCES access_groups(group_id) ON DELETE RESTRICT,
          FOREIGN KEY (granted_by_user_id) REFERENCES app_users(user_id) ON DELETE SET NULL
        );

        INSERT OR IGNORE INTO user_group_memberships
          (user_id, group_id, granted_by_user_id, granted_at)
        SELECT user_id, 'users', NULL, created_at FROM app_users;

        INSERT OR IGNORE INTO user_group_memberships
          (user_id, group_id, granted_by_user_id, granted_at)
        SELECT user_id, 'admins', NULL, created_at
        FROM app_users WHERE role = 'admin';

        CREATE INDEX IF NOT EXISTS idx_user_group_memberships_group
          ON user_group_memberships(group_id, user_id);

        CREATE TABLE IF NOT EXISTS admin_audit_events (
          event_id      TEXT PRIMARY KEY,
          actor_user_id TEXT,
          target_type   TEXT NOT NULL CHECK (target_type IN ('user', 'model')),
          target_id     TEXT NOT NULL,
          action        TEXT NOT NULL,
          before_json   TEXT NOT NULL DEFAULT '{}',
          after_json    TEXT NOT NULL DEFAULT '{}',
          created_at    TEXT NOT NULL,
          FOREIGN KEY (actor_user_id) REFERENCES app_users(user_id) ON DELETE SET NULL
        );

        CREATE INDEX IF NOT EXISTS idx_admin_audit_events_created
          ON admin_audit_events(created_at DESC, event_id DESC);

        CREATE TABLE IF NOT EXISTS model_access_policies (
          model_id           TEXT PRIMARY KEY,
          enabled            INTEGER NOT NULL CHECK (enabled IN (0, 1)),
          audience           TEXT NOT NULL
                             CHECK (audience IN ('users', 'testers', 'admins')),
          updated_by_user_id TEXT,
          updated_at         TEXT NOT NULL,
          FOREIGN KEY (updated_by_user_id) REFERENCES app_users(user_id) ON DELETE SET NULL
        );

        PRAGMA legacy_alter_table = OFF;
        """,
    ),
    (
        8,
        """
        PRAGMA legacy_alter_table = ON;

        ALTER TABLE app_runs RENAME TO app_runs_before_model_selection;

        CREATE TABLE app_runs (
          run_id             TEXT PRIMARY KEY,
          conversation_id    TEXT NOT NULL,
          user_id            TEXT NOT NULL,
          mode               TEXT NOT NULL CHECK (mode IN
                               ('auto', 'fast', 'deep', 'research', 'local', 'cloud',
                                'video', 'direct')),
          requested_model_id TEXT NOT NULL DEFAULT 'auto',
          status             TEXT NOT NULL CHECK (status IN
                               ('running', 'succeeded', 'cancelled', 'failed')),
          started_at         TEXT NOT NULL,
          completed_at       TEXT,
          finish_reason      TEXT NOT NULL DEFAULT '',
          error_code         TEXT NOT NULL DEFAULT '',
          virtual_model      TEXT NOT NULL DEFAULT '',
          concrete_model     TEXT NOT NULL DEFAULT '',
          prompt_tokens      INTEGER NOT NULL DEFAULT 0 CHECK (prompt_tokens >= 0),
          completion_tokens  INTEGER NOT NULL DEFAULT 0 CHECK (completion_tokens >= 0),
          UNIQUE (run_id, conversation_id, user_id),
          CHECK (
            (status = 'running' AND completed_at IS NULL)
            OR (status != 'running' AND completed_at IS NOT NULL)
          ),
          FOREIGN KEY (conversation_id, user_id)
            REFERENCES app_conversations(conversation_id, user_id) ON DELETE CASCADE
        );

        INSERT INTO app_runs
          (run_id, conversation_id, user_id, mode, requested_model_id, status,
           started_at, completed_at, finish_reason, error_code, virtual_model,
           concrete_model, prompt_tokens, completion_tokens)
        SELECT run_id, conversation_id, user_id, mode,
               CASE
                 WHEN virtual_model != '' THEN
                   CASE virtual_model
                     WHEN 'audrey_auto' THEN 'auto'
                     WHEN 'audrey_fast' THEN 'fast'
                     WHEN 'audrey_deep' THEN 'deep'
                     WHEN 'audrey_research' THEN 'research'
                     WHEN 'audrey_local' THEN 'local'
                     WHEN 'audrey_cloud' THEN 'cloud'
                     WHEN 'audrey_video' THEN 'video'
                     ELSE virtual_model
                   END
                 ELSE mode
               END,
               status, started_at, completed_at, finish_reason, error_code,
               virtual_model, concrete_model, prompt_tokens, completion_tokens
        FROM app_runs_before_model_selection;

        DROP TABLE app_runs_before_model_selection;

        CREATE INDEX idx_app_runs_conversation_started
          ON app_runs(user_id, conversation_id, started_at, run_id);

        CREATE TRIGGER trg_app_runs_terminal_immutable
        BEFORE UPDATE OF status ON app_runs
        WHEN OLD.status != 'running'
        BEGIN
          SELECT RAISE(ABORT, 'terminal run outcome is immutable');
        END;

        ALTER TABLE app_conversations
          RENAME TO app_conversations_before_model_selection;

        CREATE TABLE app_conversations (
          conversation_id TEXT PRIMARY KEY,
          user_id          TEXT NOT NULL,
          title            TEXT NOT NULL DEFAULT '',
          default_mode     TEXT NOT NULL DEFAULT 'auto'
                           CHECK (default_mode IN
                             ('auto', 'fast', 'deep', 'research', 'local', 'cloud',
                              'video', 'direct')),
          default_model_id TEXT NOT NULL DEFAULT 'auto',
          created_at       TEXT NOT NULL,
          updated_at       TEXT NOT NULL,
          last_message_at  TEXT,
          archived_at      TEXT,
          UNIQUE (conversation_id, user_id),
          FOREIGN KEY (user_id) REFERENCES app_users(user_id) ON DELETE CASCADE
        );

        INSERT INTO app_conversations
          (conversation_id, user_id, title, default_mode, default_model_id,
           created_at, updated_at, last_message_at, archived_at)
        SELECT conversation_id, user_id, title, default_mode, default_mode,
               created_at, updated_at, last_message_at, archived_at
        FROM app_conversations_before_model_selection;

        DROP TABLE app_conversations_before_model_selection;

        CREATE INDEX idx_app_conversations_user_activity
          ON app_conversations(user_id, last_message_at DESC, created_at DESC);

        PRAGMA legacy_alter_table = OFF;
        """,
    ),
    (
        9,
        """
        CREATE TABLE IF NOT EXISTS account_deletion_requests (
          user_id           TEXT PRIMARY KEY,
          purge_id          TEXT NOT NULL UNIQUE,
          storage_namespace TEXT NOT NULL,
          requested_at      TEXT NOT NULL,
          FOREIGN KEY (user_id) REFERENCES app_users(user_id) ON DELETE CASCADE
        );
        """,
    ),
    (
        10,
        """
        CREATE TABLE IF NOT EXISTS model_publication_profiles (
          model_id           TEXT PRIMARY KEY,
          visibility         TEXT NOT NULL CHECK (visibility IN ('public', 'private')),
          roles_json         TEXT NOT NULL DEFAULT '[]',
          display_name       TEXT NOT NULL DEFAULT '',
          portrait_mime      TEXT NOT NULL DEFAULT '',
          portrait_data      BLOB,
          updated_by_user_id TEXT,
          updated_at         TEXT NOT NULL,
          FOREIGN KEY (updated_by_user_id) REFERENCES app_users(user_id) ON DELETE SET NULL
        );
        """,
    ),
    (
        11,
        """
        CREATE TABLE IF NOT EXISTS model_display_order (
          model_id           TEXT PRIMARY KEY,
          kind               TEXT NOT NULL CHECK (kind IN ('workflow', 'direct')),
          position           INTEGER NOT NULL CHECK (position >= 0),
          updated_by_user_id TEXT,
          updated_at         TEXT NOT NULL,
          FOREIGN KEY (updated_by_user_id) REFERENCES app_users(user_id) ON DELETE SET NULL
        );

        CREATE INDEX IF NOT EXISTS idx_model_display_order_kind_position
          ON model_display_order(kind, position, model_id);
        """,
    ),
    (
        12,
        """
        CREATE TABLE IF NOT EXISTS app_history_import_conversations (
          user_id                TEXT NOT NULL,
          source                 TEXT NOT NULL,
          source_conversation_id TEXT NOT NULL,
          conversation_id        TEXT NOT NULL UNIQUE,
          imported_at           TEXT NOT NULL,
          PRIMARY KEY (user_id, source, source_conversation_id),
          FOREIGN KEY (user_id) REFERENCES app_users(user_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS app_history_import_messages (
          user_id                TEXT NOT NULL,
          source                 TEXT NOT NULL,
          source_message_id      TEXT NOT NULL,
          source_conversation_id TEXT NOT NULL,
          message_id             TEXT NOT NULL UNIQUE,
          content_sha256         TEXT NOT NULL,
          role                   TEXT NOT NULL,
          source_created_at      TEXT NOT NULL,
          partial                INTEGER NOT NULL,
          virtual_model          TEXT NOT NULL DEFAULT '',
          concrete_model         TEXT NOT NULL DEFAULT '',
          prompt_tokens          INTEGER NOT NULL DEFAULT 0,
          completion_tokens      INTEGER NOT NULL DEFAULT 0,
          imported_at            TEXT NOT NULL,
          PRIMARY KEY (user_id, source, source_message_id),
          FOREIGN KEY (user_id, source, source_conversation_id)
            REFERENCES app_history_import_conversations
              (user_id, source, source_conversation_id) ON DELETE CASCADE
        );

        CREATE TRIGGER IF NOT EXISTS trg_app_history_import_conversation_deleted
        AFTER DELETE ON app_conversations
        BEGIN
          DELETE FROM app_history_import_messages
          WHERE user_id = OLD.user_id
            AND source_conversation_id IN (
              SELECT source_conversation_id
              FROM app_history_import_conversations
              WHERE user_id = OLD.user_id AND conversation_id = OLD.conversation_id
            );
        END;
        """,
    ),
    (
        13,
        """
        CREATE TABLE IF NOT EXISTS app_message_sources (
          message_id      TEXT NOT NULL,
          conversation_id TEXT NOT NULL,
          user_id         TEXT NOT NULL,
          position        INTEGER NOT NULL CHECK (position >= 0),
          source_id       TEXT NOT NULL,
          title           TEXT NOT NULL DEFAULT '',
          url             TEXT NOT NULL DEFAULT '',
          PRIMARY KEY (message_id, position),
          UNIQUE (message_id, source_id),
          FOREIGN KEY (message_id, conversation_id, user_id)
            REFERENCES app_messages(message_id, conversation_id, user_id)
            ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_app_message_sources_owner
          ON app_message_sources(user_id, conversation_id, message_id, position);
        """,
    ),
    (
        14,
        """
        CREATE TABLE IF NOT EXISTS app_message_tool_calls (
          message_id      TEXT NOT NULL,
          conversation_id TEXT NOT NULL,
          user_id         TEXT NOT NULL,
          position        INTEGER NOT NULL CHECK (position >= 0),
          tool_call_id    TEXT NOT NULL,
          name            TEXT NOT NULL,
          status          TEXT NOT NULL CHECK (status IN ('succeeded', 'failed', 'incomplete')),
          arguments_json  TEXT NOT NULL DEFAULT '{}',
          result_json     TEXT NOT NULL DEFAULT 'null',
          error_code      TEXT NOT NULL DEFAULT '',
          PRIMARY KEY (message_id, position),
          UNIQUE (message_id, tool_call_id),
          FOREIGN KEY (message_id, conversation_id, user_id)
            REFERENCES app_messages(message_id, conversation_id, user_id)
            ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_app_message_tool_calls_owner
          ON app_message_tool_calls(user_id, conversation_id, message_id, position);
        """,
    ),
    (
        15,
        """
        ALTER TABLE app_runs ADD COLUMN skill_id TEXT NOT NULL DEFAULT '';
        ALTER TABLE app_runs ADD COLUMN skill_version INTEGER NOT NULL DEFAULT 0;
        ALTER TABLE app_runs ADD COLUMN skill_digest TEXT NOT NULL DEFAULT '';
        ALTER TABLE app_runs ADD COLUMN skill_reason TEXT NOT NULL DEFAULT '';
        ALTER TABLE app_chat_projections ADD COLUMN skill_id TEXT NOT NULL DEFAULT '';
        ALTER TABLE app_chat_projections ADD COLUMN skill_version INTEGER NOT NULL DEFAULT 0;
        ALTER TABLE app_chat_projections ADD COLUMN skill_digest TEXT NOT NULL DEFAULT '';
        ALTER TABLE app_chat_projections ADD COLUMN skill_reason TEXT NOT NULL DEFAULT '';
        """,
    ),
    (
        16,
        """
        PRAGMA legacy_alter_table = ON;

        ALTER TABLE app_message_attachments
          RENAME TO app_message_attachments_before_audio;

        CREATE TABLE app_message_attachments (
          message_id      TEXT NOT NULL,
          conversation_id TEXT NOT NULL,
          user_id         TEXT NOT NULL,
          position        INTEGER NOT NULL CHECK (position >= 0),
          file_id         TEXT NOT NULL,
          filename        TEXT NOT NULL,
          mime            TEXT NOT NULL,
          kind            TEXT NOT NULL
                           CHECK (kind IN ('text', 'image', 'video', 'audio')),
          bytes           INTEGER NOT NULL CHECK (bytes >= 0),
          PRIMARY KEY (message_id, position),
          UNIQUE (message_id, file_id),
          FOREIGN KEY (message_id, conversation_id, user_id)
            REFERENCES app_messages(message_id, conversation_id, user_id)
            ON DELETE CASCADE
        );

        INSERT INTO app_message_attachments
          (message_id, conversation_id, user_id, position, file_id, filename,
           mime, kind, bytes)
        SELECT message_id, conversation_id, user_id, position, file_id, filename,
               mime, kind, bytes
        FROM app_message_attachments_before_audio;

        DROP TABLE app_message_attachments_before_audio;

        CREATE INDEX idx_app_message_attachments_owner
          ON app_message_attachments(user_id, conversation_id, message_id, position);

        PRAGMA legacy_alter_table = OFF;
        """,
    ),

    (
        17,
        """
        CREATE TABLE IF NOT EXISTS app_message_models (
          message_id      TEXT NOT NULL,
          conversation_id TEXT NOT NULL,
          user_id         TEXT NOT NULL,
          position        INTEGER NOT NULL CHECK (position >= 0),
          model           TEXT NOT NULL,
          calls           INTEGER NOT NULL CHECK (calls > 0),
          PRIMARY KEY (message_id, position),
          UNIQUE (message_id, model),
          FOREIGN KEY (message_id, conversation_id, user_id)
            REFERENCES app_messages(message_id, conversation_id, user_id)
            ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_app_message_models_owner
          ON app_message_models(user_id, conversation_id, message_id, position);
        """,
    ),
    (
        18,
        """
        PRAGMA legacy_alter_table = ON;

        INSERT OR IGNORE INTO access_groups
          (group_id, label, description, system, created_at)
        VALUES
          ('bots', 'Bots', 'Service accounts for API clients and automations.', 1,
           strftime('%Y-%m-%dT%H:%M:%f+00:00', 'now'));

        ALTER TABLE model_access_policies
          RENAME TO model_access_policies_before_bots;

        CREATE TABLE model_access_policies (
          model_id           TEXT PRIMARY KEY,
          enabled            INTEGER NOT NULL CHECK (enabled IN (0, 1)),
          audience           TEXT NOT NULL
                             CHECK (audience IN ('users', 'testers', 'bots', 'admins')),
          updated_by_user_id TEXT,
          updated_at         TEXT NOT NULL,
          FOREIGN KEY (updated_by_user_id) REFERENCES app_users(user_id) ON DELETE SET NULL
        );

        INSERT INTO model_access_policies
          (model_id, enabled, audience, updated_by_user_id, updated_at)
        SELECT model_id, enabled, audience, updated_by_user_id, updated_at
        FROM model_access_policies_before_bots;

        DROP TABLE model_access_policies_before_bots;

        PRAGMA legacy_alter_table = OFF;
        """,
    ),
    (
        19,
        """
        CREATE TABLE IF NOT EXISTS app_projects (
          project_id   TEXT PRIMARY KEY,
          user_id      TEXT NOT NULL,
          name         TEXT NOT NULL CHECK (length(name) BETWEEN 1 AND 100),
          instructions TEXT NOT NULL DEFAULT '' CHECK (length(instructions) <= 4000),
          created_at   TEXT NOT NULL,
          updated_at   TEXT NOT NULL,
          UNIQUE (project_id, user_id),
          FOREIGN KEY (user_id) REFERENCES app_users(user_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_app_projects_owner_updated
          ON app_projects(user_id, updated_at DESC, project_id DESC);

        CREATE TABLE IF NOT EXISTS app_project_files (
          project_id TEXT NOT NULL,
          file_id    TEXT NOT NULL,
          added_at   TEXT NOT NULL,
          PRIMARY KEY (project_id, file_id),
          FOREIGN KEY (project_id) REFERENCES app_projects(project_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_app_project_files_project_added
          ON app_project_files(project_id, added_at DESC, file_id);

        ALTER TABLE app_conversations
          ADD COLUMN project_id TEXT
          REFERENCES app_projects(project_id) ON DELETE SET NULL;

        CREATE INDEX IF NOT EXISTS idx_app_conversations_owner_project_activity
          ON app_conversations(
            user_id, project_id, archived_at,
            last_message_at DESC, created_at DESC, conversation_id DESC
          );
        """,
    ),
    (
        # Retained as deployed migration history. The Phase 16 document runtime
        # was retired; these inert tables remain for schema-20 compatibility,
        # backup verification, and privacy cleanup of any historical rows.
        20,
        """
        CREATE TABLE IF NOT EXISTS app_file_versions (
          version_id        TEXT PRIMARY KEY,
          user_id           TEXT NOT NULL,
          file_id           TEXT NOT NULL,
          version_number    INTEGER NOT NULL CHECK (version_number > 0),
          parent_version_id TEXT,
          filename          TEXT NOT NULL CHECK (length(filename) BETWEEN 1 AND 255),
          mime              TEXT NOT NULL CHECK (length(mime) BETWEEN 1 AND 200),
          bytes             INTEGER NOT NULL CHECK (bytes >= 0),
          content_sha256    TEXT NOT NULL CHECK (length(content_sha256) = 64),
          origin            TEXT NOT NULL CHECK (origin IN ('upload', 'derivation')),
          created_at        TEXT NOT NULL,
          UNIQUE (version_id, user_id),
          UNIQUE (user_id, file_id, version_number),
          UNIQUE (user_id, file_id, content_sha256),
          FOREIGN KEY (user_id) REFERENCES app_users(user_id) ON DELETE CASCADE,
          FOREIGN KEY (parent_version_id, user_id)
            REFERENCES app_file_versions(version_id, user_id)
        );

        CREATE INDEX IF NOT EXISTS idx_app_file_versions_owner_file
          ON app_file_versions(user_id, file_id, version_number DESC);

        CREATE TRIGGER IF NOT EXISTS trg_app_file_versions_immutable
        BEFORE UPDATE ON app_file_versions
        BEGIN
          SELECT RAISE(ABORT, 'file versions are immutable');
        END;

        CREATE TABLE IF NOT EXISTS app_document_jobs (
          job_id             TEXT PRIMARY KEY,
          user_id            TEXT NOT NULL,
          input_version_id   TEXT NOT NULL,
          operation          TEXT NOT NULL CHECK (length(operation) BETWEEN 1 AND 100),
          arguments_json     TEXT NOT NULL,
          operation_digest   TEXT NOT NULL CHECK (length(operation_digest) = 64),
          output_mime        TEXT NOT NULL CHECK (length(output_mime) BETWEEN 1 AND 200),
          summary            TEXT NOT NULL CHECK (length(summary) BETWEEN 1 AND 500),
          preview            TEXT NOT NULL CHECK (length(preview) <= 2000),
          requested_by_kind  TEXT NOT NULL
                             CHECK (requested_by_kind IN ('user', 'model', 'bot')),
          requested_by_id    TEXT NOT NULL,
          idempotency_key    TEXT NOT NULL CHECK (length(idempotency_key) BETWEEN 1 AND 200),
          status             TEXT NOT NULL CHECK (status IN (
                               'awaiting_approval', 'queued', 'running', 'succeeded',
                               'rejected', 'expired', 'cancelled', 'failed'
                             )),
          attempts           INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
          lease_id           TEXT NOT NULL DEFAULT '',
          lease_expires_at   TEXT,
          output_version_id  TEXT,
          error_code         TEXT NOT NULL DEFAULT '',
          created_at         TEXT NOT NULL,
          updated_at         TEXT NOT NULL,
          completed_at       TEXT,
          UNIQUE (job_id, user_id),
          UNIQUE (user_id, idempotency_key),
          FOREIGN KEY (user_id) REFERENCES app_users(user_id) ON DELETE CASCADE,
          FOREIGN KEY (input_version_id, user_id)
            REFERENCES app_file_versions(version_id, user_id),
          FOREIGN KEY (output_version_id, user_id)
            REFERENCES app_file_versions(version_id, user_id),
          CHECK (
            (status IN ('awaiting_approval', 'queued', 'running') AND completed_at IS NULL)
            OR (status NOT IN ('awaiting_approval', 'queued', 'running')
                AND completed_at IS NOT NULL)
          )
        );

        CREATE INDEX IF NOT EXISTS idx_app_document_jobs_owner_created
          ON app_document_jobs(user_id, created_at DESC, job_id DESC);

        CREATE INDEX IF NOT EXISTS idx_app_document_jobs_claim
          ON app_document_jobs(status, lease_expires_at, created_at, job_id);

        CREATE TABLE IF NOT EXISTS app_document_approvals (
          approval_id       TEXT PRIMARY KEY,
          job_id            TEXT NOT NULL,
          user_id           TEXT NOT NULL,
          operation_digest  TEXT NOT NULL CHECK (length(operation_digest) = 64),
          expires_at        TEXT NOT NULL,
          decision          TEXT NOT NULL CHECK (decision IN (
                              'pending', 'approved', 'rejected', 'expired',
                              'used', 'cancelled'
                            )),
          actor_user_id     TEXT,
          created_at        TEXT NOT NULL,
          decided_at        TEXT,
          used_at           TEXT,
          UNIQUE (approval_id, user_id),
          UNIQUE (job_id),
          FOREIGN KEY (job_id, user_id)
            REFERENCES app_document_jobs(job_id, user_id) ON DELETE CASCADE,
          FOREIGN KEY (actor_user_id) REFERENCES app_users(user_id) ON DELETE SET NULL
        );

        CREATE INDEX IF NOT EXISTS idx_app_document_approvals_owner_created
          ON app_document_approvals(user_id, created_at DESC, approval_id DESC);

        CREATE TABLE IF NOT EXISTS app_file_derivations (
          output_version_id TEXT PRIMARY KEY,
          input_version_id  TEXT NOT NULL,
          job_id             TEXT NOT NULL UNIQUE,
          user_id            TEXT NOT NULL,
          operation_digest   TEXT NOT NULL CHECK (length(operation_digest) = 64),
          worker_version     TEXT NOT NULL CHECK (length(worker_version) BETWEEN 1 AND 200),
          verified_at        TEXT NOT NULL,
          UNIQUE (output_version_id, user_id),
          FOREIGN KEY (output_version_id, user_id)
            REFERENCES app_file_versions(version_id, user_id) ON DELETE CASCADE,
          FOREIGN KEY (input_version_id, user_id)
            REFERENCES app_file_versions(version_id, user_id),
          FOREIGN KEY (job_id, user_id)
            REFERENCES app_document_jobs(job_id, user_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_app_file_derivations_owner_input
          ON app_file_derivations(user_id, input_version_id, verified_at DESC);
        """,
    ),
    (
        21,
        """
        CREATE TABLE IF NOT EXISTS app_responses (
          response_id          TEXT PRIMARY KEY,
          owner_id             TEXT NOT NULL,
          previous_response_id TEXT,
          created_at           INTEGER NOT NULL CHECK (created_at >= 0),
          expires_at           INTEGER NOT NULL CHECK (expires_at > created_at),
          response_json        TEXT NOT NULL,
          replay_json          TEXT NOT NULL,
          UNIQUE (response_id, owner_id),
          FOREIGN KEY (owner_id) REFERENCES app_users(user_id) ON DELETE CASCADE,
          FOREIGN KEY (previous_response_id)
            REFERENCES app_responses(response_id) ON DELETE CASCADE,
          FOREIGN KEY (previous_response_id, owner_id)
            REFERENCES app_responses(response_id, owner_id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_app_responses_owner_created
          ON app_responses(owner_id, created_at DESC, response_id);
        CREATE INDEX IF NOT EXISTS idx_app_responses_parent
          ON app_responses(previous_response_id);
        CREATE INDEX IF NOT EXISTS idx_app_responses_expires
          ON app_responses(expires_at);
        """,
    ),
    (
        22,
        """
        ALTER TABLE app_conversations ADD COLUMN private_required INTEGER NOT NULL
          DEFAULT 0 CHECK (typeof(private_required) = 'integer' AND private_required IN (0, 1));
        ALTER TABLE app_projects ADD COLUMN private_required INTEGER NOT NULL
          DEFAULT 0 CHECK (typeof(private_required) = 'integer' AND private_required IN (0, 1));
        ALTER TABLE app_runs ADD COLUMN private_required INTEGER NOT NULL
          DEFAULT 0 CHECK (typeof(private_required) = 'integer' AND private_required IN (0, 1));
        """ + "\n".join(PRIVATE_PROCESSING_GUARDS_SQL),
    ),
    (
        23,
        """
        CREATE TABLE IF NOT EXISTS app_tax_cases (
          case_id         TEXT PRIMARY KEY,
          conversation_id TEXT NOT NULL UNIQUE,
          user_id         TEXT NOT NULL,
          project_id      TEXT,
          revision        INTEGER NOT NULL CHECK (revision >= 1),
          record_json     TEXT NOT NULL CHECK (length(CAST(record_json AS BLOB)) <= 131072),
          created_at      TEXT NOT NULL,
          updated_at      TEXT NOT NULL,
          FOREIGN KEY (conversation_id, user_id)
            REFERENCES app_conversations(conversation_id, user_id) ON DELETE CASCADE,
          FOREIGN KEY (user_id) REFERENCES app_users(user_id) ON DELETE CASCADE,
          FOREIGN KEY (project_id) REFERENCES app_projects(project_id) ON DELETE SET NULL
        );
        CREATE INDEX IF NOT EXISTS idx_app_tax_cases_owner_conversation
          ON app_tax_cases(user_id, conversation_id);
        """,
    ),
    (
        24,
        """
        CREATE TABLE IF NOT EXISTS app_private_tasks (
          task_id          TEXT PRIMARY KEY,
          conversation_id  TEXT NOT NULL,
          user_id          TEXT NOT NULL,
          case_id          TEXT NOT NULL,
          status           TEXT NOT NULL CHECK (status IN (
                             'queued', 'running', 'waiting_for_user', 'paused',
                             'completed', 'cancelled', 'failed'
                           )),
          revision         INTEGER NOT NULL CHECK (revision >= 1),
          fence            INTEGER NOT NULL CHECK (fence >= 0),
          lease_token      TEXT NOT NULL DEFAULT '',
          lease_expires_at TEXT,
          record_json      TEXT NOT NULL CHECK (length(CAST(record_json AS BLOB)) <= 131072),
          created_at       TEXT NOT NULL,
          updated_at       TEXT NOT NULL,
          FOREIGN KEY (conversation_id, user_id)
            REFERENCES app_conversations(conversation_id, user_id) ON DELETE CASCADE,
          FOREIGN KEY (case_id) REFERENCES app_tax_cases(case_id) ON DELETE CASCADE
        );
        CREATE UNIQUE INDEX IF NOT EXISTS idx_app_private_tasks_active_conversation
          ON app_private_tasks(conversation_id)
          WHERE status IN ('queued', 'running', 'waiting_for_user', 'paused');
        CREATE INDEX IF NOT EXISTS idx_app_private_tasks_owner_created
          ON app_private_tasks(user_id, created_at DESC, task_id DESC);
        CREATE INDEX IF NOT EXISTS idx_app_private_tasks_claim
          ON app_private_tasks(status, lease_expires_at, created_at, task_id);
        """,
    ),
    (
        25,
        """
        ALTER TABLE app_project_files ADD COLUMN origin TEXT NOT NULL DEFAULT 'upload'
          CHECK (origin IN ('upload', 'generated'));
        """ + PROJECT_FILE_ORIGIN_GUARD_SQL + ";",
    ),
    (
        26,
        """
        CREATE TABLE IF NOT EXISTS app_agent_tasks (
          task_id          TEXT PRIMARY KEY,
          user_id          TEXT NOT NULL,
          request_id       TEXT NOT NULL CHECK (length(request_id) BETWEEN 1 AND 200),
          objective        TEXT NOT NULL CHECK (length(objective) BETWEEN 1 AND 8000),
          status           TEXT NOT NULL CHECK (status IN (
                             'queued', 'running', 'paused', 'completed', 'cancelled', 'failed'
                           )),
          revision         INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 1),
          attempts         INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
          fence            INTEGER NOT NULL DEFAULT 0 CHECK (fence >= 0),
          lease_token      TEXT NOT NULL DEFAULT '',
          lease_expires_at TEXT,
          accounted_at     TEXT,
          active_seconds   REAL NOT NULL DEFAULT 0 CHECK (active_seconds >= 0),
          operations       INTEGER NOT NULL DEFAULT 0 CHECK (operations >= 0),
          limits_json      TEXT NOT NULL CHECK (length(limits_json) <= 2000),
          steps_json       TEXT NOT NULL CHECK (length(CAST(steps_json AS BLOB)) <= 200000),
          result           TEXT NOT NULL DEFAULT '' CHECK (length(CAST(result AS BLOB)) <= 64000),
          error            TEXT NOT NULL DEFAULT '' CHECK (length(error) <= 2000),
          created_at       TEXT NOT NULL,
          updated_at       TEXT NOT NULL,
          UNIQUE (user_id, request_id),
          FOREIGN KEY (user_id) REFERENCES app_users(user_id) ON DELETE CASCADE,
          CHECK ((status = 'running' AND lease_token != '' AND lease_expires_at IS NOT NULL
                    AND accounted_at IS NOT NULL)
                 OR (status != 'running' AND lease_token = '' AND lease_expires_at IS NULL
                    AND accounted_at IS NULL))
        );
        CREATE INDEX IF NOT EXISTS idx_app_agent_tasks_owner_created
          ON app_agent_tasks(user_id, created_at DESC, task_id DESC);
        CREATE INDEX IF NOT EXISTS idx_app_agent_tasks_claim
          ON app_agent_tasks(status, lease_expires_at, created_at, task_id);
        CREATE UNIQUE INDEX IF NOT EXISTS idx_app_agent_tasks_active_owner
          ON app_agent_tasks(user_id) WHERE status = 'running';
        CREATE TABLE IF NOT EXISTS app_agent_operations (
          operation_id TEXT PRIMARY KEY,
          task_id      TEXT NOT NULL,
          fence        INTEGER NOT NULL CHECK (fence >= 1),
          step_id      TEXT NOT NULL CHECK (step_id IN ('plan', 'research', 'review')),
          status       TEXT NOT NULL CHECK (status IN ('reserved', 'committed')),
          created_at   TEXT NOT NULL,
          committed_at TEXT,
          FOREIGN KEY (task_id) REFERENCES app_agent_tasks(task_id) ON DELETE CASCADE
        );
        """,
    ),
    (
        27,
        """
        CREATE TABLE IF NOT EXISTS app_project_knowledge (
          entry_id TEXT PRIMARY KEY,
          project_id TEXT NOT NULL,
          user_id TEXT NOT NULL,
          kind TEXT NOT NULL CHECK (kind IN ('fact','decision','question','action')),
          text TEXT NOT NULL CHECK (length(text) BETWEEN 1 AND 8000),
          approval_state TEXT NOT NULL CHECK (approval_state IN
            ('approved','proposed','rejected','superseded')),
          work_status TEXT NOT NULL CHECK (work_status IN ('open','resolved','completed')),
          revision INTEGER NOT NULL CHECK (revision BETWEEN 1 AND 100),
          pinned INTEGER NOT NULL CHECK (typeof(pinned)='integer' AND pinned IN (0,1)),
          origin TEXT NOT NULL CHECK (origin IN ('user','agent_report')),
          sources_json TEXT NOT NULL CHECK (length(sources_json)<=12000),
          created_at TEXT NOT NULL,
          updated_at TEXT NOT NULL,
          approved_at TEXT,
          source_task_id TEXT,
          replaces_id TEXT,
          base_revision INTEGER CHECK (base_revision BETWEEN 1 AND 100),
          request_id TEXT,
          request_digest TEXT NOT NULL CHECK (length(request_digest)=64),
          UNIQUE (entry_id,user_id,project_id),
          UNIQUE (user_id,project_id,request_id),
          FOREIGN KEY (project_id,user_id)
            REFERENCES app_projects(project_id,user_id) ON DELETE CASCADE,
          CHECK (work_status='open' OR (kind='question' AND work_status='resolved')
            OR (kind='action' AND work_status='completed')),
          CHECK ((replaces_id IS NULL AND base_revision IS NULL)
            OR (replaces_id IS NOT NULL AND base_revision IS NOT NULL))
        );
        CREATE INDEX IF NOT EXISTS idx_app_project_knowledge_owner_updated
          ON app_project_knowledge(user_id,project_id,updated_at DESC,entry_id DESC);
        CREATE TABLE IF NOT EXISTS app_project_knowledge_revisions (
          entry_id TEXT NOT NULL,
          revision INTEGER NOT NULL CHECK (revision BETWEEN 1 AND 100),
          user_id TEXT NOT NULL,
          project_id TEXT NOT NULL,
          record_json TEXT NOT NULL CHECK (length(CAST(record_json AS BLOB))<=100000),
          created_at TEXT NOT NULL,
          PRIMARY KEY (entry_id,revision),
          FOREIGN KEY (entry_id,user_id,project_id)
            REFERENCES app_project_knowledge(entry_id,user_id,project_id) ON DELETE CASCADE
        );
        CREATE TRIGGER IF NOT EXISTS trg_app_project_knowledge_revision_immutable
        BEFORE UPDATE ON app_project_knowledge_revisions
        BEGIN
          SELECT RAISE(ABORT,'Project knowledge revisions are immutable');
        END;
        CREATE TABLE IF NOT EXISTS app_run_project_knowledge_snapshots (
          run_id TEXT PRIMARY KEY,
          user_id TEXT NOT NULL,
          project_id TEXT NOT NULL,
          FOREIGN KEY (run_id) REFERENCES app_runs(run_id) ON DELETE CASCADE,
          FOREIGN KEY (project_id,user_id)
            REFERENCES app_projects(project_id,user_id) ON DELETE CASCADE
        );
        CREATE TRIGGER IF NOT EXISTS trg_app_run_project_knowledge_snapshot_immutable
        BEFORE UPDATE ON app_run_project_knowledge_snapshots
        BEGIN
          SELECT RAISE(ABORT,'Run knowledge snapshots are immutable');
        END;
        CREATE TABLE IF NOT EXISTS app_run_project_knowledge (
          run_id TEXT NOT NULL,
          user_id TEXT NOT NULL,
          project_id TEXT NOT NULL,
          entry_id TEXT NOT NULL,
          revision INTEGER NOT NULL CHECK (revision BETWEEN 1 AND 100),
          PRIMARY KEY (run_id,entry_id),
          FOREIGN KEY (run_id) REFERENCES app_runs(run_id) ON DELETE CASCADE,
          FOREIGN KEY (project_id,user_id)
            REFERENCES app_projects(project_id,user_id) ON DELETE CASCADE,
          FOREIGN KEY (entry_id,user_id,project_id)
            REFERENCES app_project_knowledge(entry_id,user_id,project_id) ON DELETE CASCADE
        );
        CREATE TRIGGER IF NOT EXISTS trg_app_run_project_knowledge_immutable
        BEFORE UPDATE ON app_run_project_knowledge
        BEGIN
          SELECT RAISE(ABORT,'Run knowledge snapshots are immutable');
        END;
        """,
    ),
    (
        28,
        """
        ALTER TABLE app_agent_tasks ADD COLUMN title TEXT NOT NULL DEFAULT ''
          CHECK (length(title) <= 100);
        ALTER TABLE app_agent_tasks ADD COLUMN title_attempted INTEGER NOT NULL DEFAULT 0
          CHECK (typeof(title_attempted)='integer' AND title_attempted IN (0,1));
        """,
    ),
    (
        29,
        """
        CREATE TABLE IF NOT EXISTS app_watches (
          watch_id TEXT PRIMARY KEY,
          user_id TEXT NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
          request_id TEXT NOT NULL CHECK (length(request_id) BETWEEN 1 AND 200),
          request_digest TEXT NOT NULL CHECK (length(request_digest)=64),
          title TEXT NOT NULL CHECK (length(title) BETWEEN 1 AND 100),
          url TEXT NOT NULL CHECK (length(url) BETWEEN 1 AND 4096),
          criterion TEXT NOT NULL CHECK (length(criterion) BETWEEN 1 AND 2000),
          schedule_json TEXT NOT NULL CHECK (length(schedule_json)<=1000),
          limits_json TEXT NOT NULL CHECK (length(limits_json)<=1000),
          enabled INTEGER NOT NULL CHECK (typeof(enabled)='integer' AND enabled IN (0,1)),
          revision INTEGER NOT NULL DEFAULT 1 CHECK (revision>=1),
          next_run_at TEXT,
          failure_key TEXT NOT NULL DEFAULT '',
          created_at TEXT NOT NULL,
          updated_at TEXT NOT NULL,
          UNIQUE (user_id,request_id)
        );
        CREATE INDEX IF NOT EXISTS idx_app_watches_due ON app_watches(enabled,next_run_at);
        CREATE INDEX IF NOT EXISTS idx_app_watches_owner ON app_watches(user_id,created_at DESC,watch_id);
        CREATE TABLE IF NOT EXISTS app_watch_snapshots (
          snapshot_id TEXT PRIMARY KEY,
          watch_id TEXT NOT NULL REFERENCES app_watches(watch_id) ON DELETE CASCADE,
          record_json TEXT NOT NULL CHECK (length(CAST(record_json AS BLOB))<=400000),
          created_at TEXT NOT NULL
        );
        CREATE TRIGGER IF NOT EXISTS trg_app_watch_snapshot_immutable
        BEFORE UPDATE ON app_watch_snapshots BEGIN
          SELECT RAISE(ABORT,'Watch source snapshots are immutable');
        END;
        CREATE TABLE IF NOT EXISTS app_watch_baselines (
          watch_id TEXT PRIMARY KEY REFERENCES app_watches(watch_id) ON DELETE CASCADE,
          snapshot_id TEXT NOT NULL REFERENCES app_watch_snapshots(snapshot_id)
            DEFERRABLE INITIALLY DEFERRED
        );
        CREATE TABLE IF NOT EXISTS app_watch_runs (
          run_id TEXT PRIMARY KEY,
          watch_id TEXT NOT NULL REFERENCES app_watches(watch_id) ON DELETE CASCADE,
          user_id TEXT NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
          watch_revision INTEGER NOT NULL CHECK (watch_revision>=1),
          definition_json TEXT NOT NULL CHECK (length(CAST(definition_json AS BLOB))<=20000),
          limits_json TEXT NOT NULL CHECK (length(limits_json)<=1000),
          baseline_json TEXT CHECK (length(CAST(baseline_json AS BLOB))<=400000),
          kind TEXT NOT NULL CHECK (kind IN ('scheduled','catchup','manual')),
          scheduled_at TEXT NOT NULL,
          status TEXT NOT NULL CHECK (status IN ('queued','running','completed','failed','cancelled')),
          attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts>=0),
          fence INTEGER NOT NULL DEFAULT 0 CHECK (fence>=0),
          lease_token TEXT NOT NULL DEFAULT '',
          lease_expires_at TEXT,
          accounted_at TEXT,
          active_seconds REAL NOT NULL DEFAULT 0 CHECK (active_seconds>=0),
          operations INTEGER NOT NULL DEFAULT 0 CHECK (operations>=0),
          available_at TEXT NOT NULL,
          source_snapshot_id TEXT REFERENCES app_watch_snapshots(snapshot_id),
          outcome TEXT CHECK (outcome IN ('baseline','unchanged','changed')),
          significant INTEGER CHECK (significant IN (0,1)),
          report TEXT NOT NULL DEFAULT '' CHECK (length(CAST(report AS BLOB))<=16000),
          diff TEXT NOT NULL DEFAULT '' CHECK (length(CAST(diff AS BLOB))<=16000),
          error TEXT NOT NULL DEFAULT '' CHECK (length(error)<=2000),
          created_at TEXT NOT NULL,
          updated_at TEXT NOT NULL,
          completed_at TEXT,
          UNIQUE (watch_id,watch_revision,scheduled_at,kind),
          CHECK ((status='running' AND lease_token!='' AND lease_expires_at IS NOT NULL
            AND accounted_at IS NOT NULL) OR (status!='running' AND lease_token=''
            AND lease_expires_at IS NULL AND accounted_at IS NULL))
        );
        CREATE UNIQUE INDEX IF NOT EXISTS idx_app_watch_runs_active_watch
          ON app_watch_runs(watch_id) WHERE status IN ('queued','running');
        CREATE UNIQUE INDEX IF NOT EXISTS idx_app_watch_runs_active_owner
          ON app_watch_runs(user_id) WHERE status='running';
        CREATE INDEX IF NOT EXISTS idx_app_watch_runs_claim
          ON app_watch_runs(status,available_at,lease_expires_at,created_at);
        CREATE TRIGGER IF NOT EXISTS trg_app_watch_run_definition_immutable
        BEFORE UPDATE OF watch_id,user_id,watch_revision,definition_json,baseline_json,kind,scheduled_at
        ON app_watch_runs BEGIN
          SELECT RAISE(ABORT,'Watch run input snapshots are immutable');
        END;
        CREATE TABLE IF NOT EXISTS app_watch_operations (
          operation_id TEXT PRIMARY KEY,
          run_id TEXT NOT NULL REFERENCES app_watch_runs(run_id) ON DELETE CASCADE,
          fence INTEGER NOT NULL CHECK (fence>=1),
          kind TEXT NOT NULL CHECK (kind IN ('fetch','model')),
          status TEXT NOT NULL CHECK (status IN ('reserved','committed')),
          created_at TEXT NOT NULL,
          committed_at TEXT
        );
        CREATE TABLE IF NOT EXISTS app_watch_notices (
          notice_id TEXT PRIMARY KEY,
          user_id TEXT NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
          watch_id TEXT NOT NULL REFERENCES app_watches(watch_id) ON DELETE CASCADE,
          run_id TEXT NOT NULL REFERENCES app_watch_runs(run_id) ON DELETE CASCADE,
          dedup_key TEXT NOT NULL UNIQUE,
          kind TEXT NOT NULL CHECK (kind IN ('change','failure')),
          title TEXT NOT NULL CHECK (length(title)<=100),
          body TEXT NOT NULL CHECK (length(CAST(body AS BLOB))<=16000),
          created_at TEXT NOT NULL,
          read_at TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_app_watch_notices_owner
          ON app_watch_notices(user_id,created_at DESC,notice_id DESC);
        """,
    ),
    (
        30,
        """
        CREATE TABLE IF NOT EXISTS app_agent_notices (
          notice_id TEXT PRIMARY KEY,
          user_id TEXT NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
          task_id TEXT NOT NULL REFERENCES app_agent_tasks(task_id) ON DELETE CASCADE,
          task_revision INTEGER NOT NULL CHECK (task_revision>=1),
          kind TEXT NOT NULL CHECK (kind IN ('completed','failure')),
          title TEXT NOT NULL CHECK (length(title) BETWEEN 1 AND 100),
          body TEXT NOT NULL CHECK (length(body) BETWEEN 1 AND 200),
          created_at TEXT NOT NULL,
          read_at TEXT,
          UNIQUE (task_id,task_revision,kind)
        );
        CREATE INDEX IF NOT EXISTS idx_app_agent_notices_owner
          ON app_agent_notices(user_id,created_at DESC,notice_id DESC);
        """,
    ),
    (
        31,
        """
        CREATE TABLE IF NOT EXISTS app_agent_input_requests (
          request_id TEXT PRIMARY KEY,
          user_id TEXT NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
          task_id TEXT NOT NULL REFERENCES app_agent_tasks(task_id) ON DELETE CASCADE,
          task_revision INTEGER NOT NULL CHECK (task_revision>=1),
          sequence_no INTEGER NOT NULL CHECK (sequence_no BETWEEN 1 AND 3),
          step_id TEXT NOT NULL CHECK (step_id='plan'),
          question TEXT NOT NULL CHECK (length(CAST(question AS BLOB)) BETWEEN 1 AND 2000),
          answer TEXT CHECK (length(CAST(answer AS BLOB)) BETWEEN 1 AND 8000),
          created_at TEXT NOT NULL,
          answered_at TEXT,
          answer_revision INTEGER CHECK (answer_revision>=1),
          dismissed_at TEXT,
          notice_title TEXT NOT NULL CHECK (length(notice_title) BETWEEN 1 AND 100),
          read_at TEXT,
          UNIQUE (task_id,sequence_no),
          CHECK ((answer IS NULL AND answered_at IS NULL AND answer_revision IS NULL)
            OR (answer IS NOT NULL AND answered_at IS NOT NULL AND answer_revision IS NOT NULL))
        );
        CREATE UNIQUE INDEX IF NOT EXISTS idx_app_agent_input_pending
          ON app_agent_input_requests(task_id) WHERE answer IS NULL AND dismissed_at IS NULL;
        CREATE INDEX IF NOT EXISTS idx_app_agent_input_owner_task
          ON app_agent_input_requests(user_id,task_id,created_at,request_id);
        """,
    ),
    (
        32,
        """
        CREATE TABLE IF NOT EXISTS app_agent_project_contexts (
          task_id TEXT PRIMARY KEY REFERENCES app_agent_tasks(task_id) ON DELETE CASCADE,
          user_id TEXT NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
          project_id TEXT NOT NULL CHECK (length(project_id) BETWEEN 1 AND 300),
          instructions_sha256 TEXT NOT NULL CHECK (length(instructions_sha256)=64),
          instructions_chars INTEGER NOT NULL CHECK (instructions_chars BETWEEN 0 AND 20000),
          knowledge_json TEXT NOT NULL CHECK (length(knowledge_json)<=4000)
        );
        CREATE INDEX IF NOT EXISTS idx_app_agent_projects_owner
          ON app_agent_project_contexts(user_id,project_id,task_id);
        """,
    ),
    (
        33,
        """
        ALTER TABLE app_watches ADD COLUMN project_id TEXT
          CHECK (project_id IS NULL OR length(project_id) BETWEEN 1 AND 300);
        CREATE INDEX IF NOT EXISTS idx_app_watches_project
          ON app_watches(user_id,project_id,created_at DESC,watch_id);
        """,
    ),
    (
        34,
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_app_agent_tasks_task_owner
          ON app_agent_tasks(task_id,user_id);
        CREATE TABLE IF NOT EXISTS app_agent_outputs (
          file_id TEXT PRIMARY KEY CHECK (length(file_id)=36),
          task_id TEXT NOT NULL REFERENCES app_agent_tasks(task_id) ON DELETE CASCADE,
          user_id TEXT NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
          filename TEXT NOT NULL CHECK (length(filename) BETWEEN 1 AND 180),
          identity_sha256 TEXT NOT NULL CHECK (length(identity_sha256)=64),
          status TEXT NOT NULL CHECK (status IN ('reserved','ready')),
          created_at TEXT NOT NULL,
          committed_at TEXT,
          FOREIGN KEY (task_id,user_id) REFERENCES app_agent_tasks(task_id,user_id) ON DELETE CASCADE,
          CHECK ((status='reserved' AND committed_at IS NULL)
              OR (status='ready' AND committed_at IS NOT NULL))
        );
        CREATE INDEX IF NOT EXISTS idx_app_agent_outputs_task
          ON app_agent_outputs(task_id,created_at,file_id);
        """,
    ),
    (
        35,
        """
        CREATE TABLE IF NOT EXISTS app_agent_file_inputs (
          task_id TEXT NOT NULL REFERENCES app_agent_tasks(task_id) ON DELETE CASCADE,
          user_id TEXT NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
          project_id TEXT NOT NULL CHECK (length(project_id) BETWEEN 1 AND 300),
          position INTEGER NOT NULL CHECK (position BETWEEN 0 AND 2),
          file_id TEXT NOT NULL CHECK (length(file_id) BETWEEN 1 AND 200),
          pin_json TEXT NOT NULL CHECK (length(pin_json)<=8000),
          PRIMARY KEY (task_id,position),
          UNIQUE (task_id,file_id),
          FOREIGN KEY (task_id,user_id) REFERENCES app_agent_tasks(task_id,user_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_app_agent_file_inputs_owner
          ON app_agent_file_inputs(user_id,task_id);
        """,
    ),
    (
        36,
        """
        CREATE TABLE IF NOT EXISTS app_agent_events (
          task_id TEXT NOT NULL REFERENCES app_agent_tasks(task_id) ON DELETE CASCADE,
          user_id TEXT NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
          seq INTEGER NOT NULL CHECK (typeof(seq)='integer' AND seq>=1),
          attempt INTEGER NOT NULL CHECK (typeof(attempt)='integer' AND attempt>=1),
          fence INTEGER NOT NULL CHECK (typeof(fence)='integer' AND fence>=1),
          stage TEXT NOT NULL CHECK (stage IN ('plan','research','review','title')),
          kind TEXT NOT NULL CHECK (kind IN ('stage','model','tool')),
          state TEXT NOT NULL CHECK (state IN ('started','completed','failed','interrupted')),
          tool TEXT CHECK (tool IN ('web_search','web_fetch','create_file')),
          created_at TEXT NOT NULL,
          finished_at TEXT,
          duration_ms INTEGER CHECK (duration_ms IS NULL OR (typeof(duration_ms)='integer' AND duration_ms>=0)),
          input_tokens INTEGER CHECK (input_tokens IS NULL OR (typeof(input_tokens)='integer' AND input_tokens>=0)),
          output_tokens INTEGER CHECK (output_tokens IS NULL OR (typeof(output_tokens)='integer' AND output_tokens>=0)),
          PRIMARY KEY (task_id,seq),
          FOREIGN KEY (task_id,user_id) REFERENCES app_agent_tasks(task_id,user_id) ON DELETE CASCADE,
          CHECK ((kind='tool' AND tool IS NOT NULL AND stage='research') OR (kind!='tool' AND tool IS NULL)),
          CHECK (stage!='title' OR kind='model'),
          CHECK (kind='model' OR (input_tokens IS NULL AND output_tokens IS NULL)),
          CHECK ((state='started' AND finished_at IS NULL AND duration_ms IS NULL
                    AND input_tokens IS NULL AND output_tokens IS NULL)
                 OR (state!='started' AND finished_at IS NOT NULL))
        );
        CREATE INDEX IF NOT EXISTS idx_app_agent_events_owner
          ON app_agent_events(user_id,task_id,seq);
        """,
    ),
    (
        37,
        """
        CREATE TABLE IF NOT EXISTS app_agent_events_v37 (
          task_id TEXT NOT NULL REFERENCES app_agent_tasks(task_id) ON DELETE CASCADE,
          user_id TEXT NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
          seq INTEGER NOT NULL CHECK (typeof(seq)='integer' AND seq>=1),
          attempt INTEGER NOT NULL CHECK (typeof(attempt)='integer' AND attempt>=1),
          fence INTEGER NOT NULL CHECK (typeof(fence)='integer' AND fence>=1),
          stage TEXT NOT NULL CHECK (stage IN ('plan','research','review','title')),
          kind TEXT NOT NULL CHECK (kind IN ('stage','model','tool')),
          state TEXT NOT NULL CHECK (state IN ('started','completed','failed','interrupted')),
          tool TEXT CHECK (tool IN ('web_search','web_fetch','create_file','read_selected_file')),
          created_at TEXT NOT NULL,
          finished_at TEXT,
          duration_ms INTEGER CHECK (duration_ms IS NULL OR (typeof(duration_ms)='integer' AND duration_ms>=0)),
          input_tokens INTEGER CHECK (input_tokens IS NULL OR (typeof(input_tokens)='integer' AND input_tokens>=0)),
          output_tokens INTEGER CHECK (output_tokens IS NULL OR (typeof(output_tokens)='integer' AND output_tokens>=0)),
          PRIMARY KEY (task_id,seq),
          FOREIGN KEY (task_id,user_id) REFERENCES app_agent_tasks(task_id,user_id) ON DELETE CASCADE,
          CHECK ((kind='tool' AND tool IS NOT NULL AND stage='research') OR (kind!='tool' AND tool IS NULL)),
          CHECK (stage!='title' OR kind='model'),
          CHECK (kind='model' OR (input_tokens IS NULL AND output_tokens IS NULL)),
          CHECK ((state='started' AND finished_at IS NULL AND duration_ms IS NULL
                    AND input_tokens IS NULL AND output_tokens IS NULL)
                 OR (state!='started' AND finished_at IS NOT NULL))
        );
        INSERT INTO app_agent_events_v37 (task_id,user_id,seq,attempt,fence,stage,kind,state,tool,created_at,finished_at,duration_ms,input_tokens,output_tokens)
          SELECT task_id,user_id,seq,attempt,fence,stage,kind,state,tool,created_at,finished_at,duration_ms,input_tokens,output_tokens FROM app_agent_events;
        DROP TABLE app_agent_events;
        ALTER TABLE app_agent_events_v37 RENAME TO app_agent_events;
        CREATE INDEX idx_app_agent_events_owner ON app_agent_events(user_id,task_id,seq);
        """,
    ),
    (
        38,
        """
        CREATE TABLE app_project_knowledge_v38 (
          entry_id TEXT PRIMARY KEY,
          project_id TEXT NOT NULL,
          user_id TEXT NOT NULL,
          kind TEXT NOT NULL CHECK (kind IN ('fact','decision','question','action')),
          text TEXT NOT NULL CHECK (length(text) BETWEEN 1 AND 8000),
          approval_state TEXT NOT NULL CHECK (approval_state IN
            ('approved','proposed','rejected','superseded')),
          work_status TEXT NOT NULL CHECK (work_status IN ('open','resolved','completed')),
          revision INTEGER NOT NULL CHECK (revision BETWEEN 1 AND 9007199254740991),
          pinned INTEGER NOT NULL CHECK (typeof(pinned)='integer' AND pinned IN (0,1)),
          origin TEXT NOT NULL CHECK (origin IN ('user','agent_report')),
          sources_json TEXT NOT NULL CHECK (length(sources_json)<=12000),
          created_at TEXT NOT NULL,
          updated_at TEXT NOT NULL,
          approved_at TEXT,
          source_task_id TEXT,
          replaces_id TEXT,
          base_revision INTEGER CHECK (base_revision BETWEEN 1 AND 9007199254740991),
          request_id TEXT,
          request_digest TEXT NOT NULL CHECK (length(request_digest)=64),
          UNIQUE (entry_id,user_id,project_id),
          UNIQUE (user_id,project_id,request_id),
          FOREIGN KEY (project_id,user_id)
            REFERENCES app_projects(project_id,user_id) ON DELETE CASCADE,
          CHECK (work_status='open' OR (kind='question' AND work_status='resolved')
            OR (kind='action' AND work_status='completed')),
          CHECK ((replaces_id IS NULL AND base_revision IS NULL)
            OR (replaces_id IS NOT NULL AND base_revision IS NOT NULL))
        );
        CREATE TABLE app_project_knowledge_revisions_v38 (
          entry_id TEXT NOT NULL,
          revision INTEGER NOT NULL CHECK (revision BETWEEN 1 AND 9007199254740991),
          user_id TEXT NOT NULL,
          project_id TEXT NOT NULL,
          record_json TEXT NOT NULL CHECK (length(CAST(record_json AS BLOB))<=100000),
          created_at TEXT NOT NULL,
          PRIMARY KEY (entry_id,revision),
          FOREIGN KEY (entry_id,user_id,project_id)
            REFERENCES app_project_knowledge_v38(entry_id,user_id,project_id) ON DELETE CASCADE
        );
        CREATE TABLE app_run_project_knowledge_v38 (
          run_id TEXT NOT NULL,
          user_id TEXT NOT NULL,
          project_id TEXT NOT NULL,
          entry_id TEXT NOT NULL,
          revision INTEGER NOT NULL CHECK (revision BETWEEN 1 AND 9007199254740991),
          PRIMARY KEY (run_id,entry_id),
          FOREIGN KEY (run_id) REFERENCES app_runs(run_id) ON DELETE CASCADE,
          FOREIGN KEY (project_id,user_id)
            REFERENCES app_projects(project_id,user_id) ON DELETE CASCADE,
          FOREIGN KEY (entry_id,user_id,project_id)
            REFERENCES app_project_knowledge_v38(entry_id,user_id,project_id) ON DELETE CASCADE
        );
        INSERT INTO app_project_knowledge_v38
          (entry_id,project_id,user_id,kind,text,approval_state,work_status,revision,pinned,origin,
           sources_json,created_at,updated_at,approved_at,source_task_id,replaces_id,base_revision,
           request_id,request_digest)
          SELECT entry_id,project_id,user_id,kind,text,approval_state,work_status,revision,pinned,origin,
           sources_json,created_at,updated_at,approved_at,source_task_id,replaces_id,base_revision,
           request_id,request_digest FROM app_project_knowledge;
        INSERT INTO app_project_knowledge_revisions_v38
          (entry_id,revision,user_id,project_id,record_json,created_at)
          SELECT entry_id,revision,user_id,project_id,record_json,created_at FROM app_project_knowledge_revisions;
        INSERT INTO app_run_project_knowledge_v38 (run_id,user_id,project_id,entry_id,revision)
          SELECT run_id,user_id,project_id,entry_id,revision FROM app_run_project_knowledge;
        DROP TABLE app_run_project_knowledge;
        DROP TABLE app_project_knowledge_revisions;
        DROP TABLE app_project_knowledge;
        ALTER TABLE app_project_knowledge_v38 RENAME TO app_project_knowledge;
        ALTER TABLE app_project_knowledge_revisions_v38 RENAME TO app_project_knowledge_revisions;
        ALTER TABLE app_run_project_knowledge_v38 RENAME TO app_run_project_knowledge;
        CREATE INDEX idx_app_project_knowledge_owner_updated
          ON app_project_knowledge(user_id,project_id,updated_at DESC,entry_id DESC);
        CREATE TRIGGER trg_app_project_knowledge_revision_immutable
        BEFORE UPDATE ON app_project_knowledge_revisions
        BEGIN
          SELECT RAISE(ABORT,'Project knowledge revisions are immutable');
        END;
        CREATE TRIGGER trg_app_run_project_knowledge_immutable
        BEFORE UPDATE ON app_run_project_knowledge
        BEGIN
          SELECT RAISE(ABORT,'Run knowledge snapshots are immutable');
        END;
        """,
    ),
    (
        39,
        """
        CREATE TABLE app_agent_events_v39 (
          task_id TEXT NOT NULL REFERENCES app_agent_tasks(task_id) ON DELETE CASCADE,
          user_id TEXT NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
          seq INTEGER NOT NULL CHECK (typeof(seq)='integer' AND seq>=1),
          attempt INTEGER NOT NULL CHECK (typeof(attempt)='integer' AND attempt>=1),
          fence INTEGER NOT NULL CHECK (typeof(fence)='integer' AND fence>=1),
          stage TEXT NOT NULL CHECK (stage IN ('plan','research','review','title')),
          kind TEXT NOT NULL CHECK (kind IN ('stage','model','tool')),
          state TEXT NOT NULL CHECK (state IN ('started','completed','failed','interrupted')),
          tool TEXT CHECK (tool IN ('web_search','web_fetch','create_file','read_selected_file')),
          created_at TEXT NOT NULL,
          finished_at TEXT,
          duration_ms INTEGER CHECK (duration_ms IS NULL OR (typeof(duration_ms)='integer' AND duration_ms>=0)),
          input_tokens INTEGER CHECK (input_tokens IS NULL OR (typeof(input_tokens)='integer' AND input_tokens>=0)),
          output_tokens INTEGER CHECK (output_tokens IS NULL OR (typeof(output_tokens)='integer' AND output_tokens>=0)),
          PRIMARY KEY (task_id,seq),
          FOREIGN KEY (task_id,user_id) REFERENCES app_agent_tasks(task_id,user_id) ON DELETE CASCADE,
          CHECK ((kind='tool' AND tool IS NOT NULL AND
                    (stage='research' OR (stage='review' AND tool IN ('create_file','read_selected_file'))))
                 OR (kind!='tool' AND tool IS NULL)),
          CHECK (stage!='title' OR kind='model'),
          CHECK (kind='model' OR (input_tokens IS NULL AND output_tokens IS NULL)),
          CHECK ((state='started' AND finished_at IS NULL AND duration_ms IS NULL
                    AND input_tokens IS NULL AND output_tokens IS NULL)
                 OR (state!='started' AND finished_at IS NOT NULL))
        );
        INSERT INTO app_agent_events_v39
          (task_id,user_id,seq,attempt,fence,stage,kind,state,tool,created_at,finished_at,duration_ms,input_tokens,output_tokens)
          SELECT task_id,user_id,seq,attempt,fence,stage,kind,state,tool,created_at,finished_at,duration_ms,input_tokens,output_tokens
          FROM app_agent_events;
        DROP TABLE app_agent_events;
        ALTER TABLE app_agent_events_v39 RENAME TO app_agent_events;
        CREATE INDEX idx_app_agent_events_owner ON app_agent_events(user_id,task_id,seq);
        """,
    ),
    (
        40,
        """
        ALTER TABLE app_agent_tasks ADD COLUMN attempt_base INTEGER NOT NULL DEFAULT 0
          CHECK (typeof(attempt_base)='integer' AND attempt_base>=0 AND attempt_base<=attempts);
        """,
    ),
    (
        41,
        """
        CREATE TABLE app_agent_input_requests_v41 (
          request_id TEXT PRIMARY KEY,
          user_id TEXT NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
          task_id TEXT NOT NULL REFERENCES app_agent_tasks(task_id) ON DELETE CASCADE,
          task_revision INTEGER NOT NULL CHECK (task_revision>=1),
          sequence_no INTEGER NOT NULL CHECK (sequence_no BETWEEN 1 AND 3),
          step_id TEXT NOT NULL CHECK (step_id IN ('plan','research')),
          question TEXT NOT NULL CHECK (length(CAST(question AS BLOB)) BETWEEN 1 AND 2000),
          answer TEXT CHECK (length(CAST(answer AS BLOB)) BETWEEN 1 AND 8000),
          created_at TEXT NOT NULL,
          answered_at TEXT,
          answer_revision INTEGER CHECK (answer_revision>=1),
          dismissed_at TEXT,
          notice_title TEXT NOT NULL CHECK (length(notice_title) BETWEEN 1 AND 100),
          read_at TEXT,
          UNIQUE (task_id,sequence_no),
          CHECK ((answer IS NULL AND answered_at IS NULL AND answer_revision IS NULL)
            OR (answer IS NOT NULL AND answered_at IS NOT NULL AND answer_revision IS NOT NULL))
        );
        INSERT INTO app_agent_input_requests_v41
          (request_id,user_id,task_id,task_revision,sequence_no,step_id,question,answer,
           created_at,answered_at,answer_revision,dismissed_at,notice_title,read_at)
          SELECT request_id,user_id,task_id,task_revision,sequence_no,step_id,question,answer,
                 created_at,answered_at,answer_revision,dismissed_at,notice_title,read_at
          FROM app_agent_input_requests;
        DROP TABLE app_agent_input_requests;
        ALTER TABLE app_agent_input_requests_v41 RENAME TO app_agent_input_requests;
        CREATE UNIQUE INDEX idx_app_agent_input_pending
          ON app_agent_input_requests(task_id) WHERE answer IS NULL AND dismissed_at IS NULL;
        CREATE INDEX idx_app_agent_input_owner_task
          ON app_agent_input_requests(user_id,task_id,created_at,request_id);
        """,
    ),
    (
        42,
        """
        CREATE TABLE app_agent_events_v42 (
          task_id TEXT NOT NULL REFERENCES app_agent_tasks(task_id) ON DELETE CASCADE,
          user_id TEXT NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
          seq INTEGER NOT NULL CHECK (typeof(seq)='integer' AND seq>=1),
          attempt INTEGER NOT NULL CHECK (typeof(attempt)='integer' AND attempt>=1),
          fence INTEGER NOT NULL CHECK (typeof(fence)='integer' AND fence>=1),
          stage TEXT NOT NULL CHECK (stage IN ('plan','research','review','title')),
          kind TEXT NOT NULL CHECK (kind IN ('stage','model','tool')),
          state TEXT NOT NULL CHECK (state IN ('started','completed','failed','interrupted')),
          tool TEXT CHECK (tool IN ('web_search','web_fetch','create_file','read_selected_file','calculate')),
          created_at TEXT NOT NULL,
          finished_at TEXT,
          duration_ms INTEGER CHECK (duration_ms IS NULL OR (typeof(duration_ms)='integer' AND duration_ms>=0)),
          input_tokens INTEGER CHECK (input_tokens IS NULL OR (typeof(input_tokens)='integer' AND input_tokens>=0)),
          output_tokens INTEGER CHECK (output_tokens IS NULL OR (typeof(output_tokens)='integer' AND output_tokens>=0)),
          PRIMARY KEY (task_id,seq),
          FOREIGN KEY (task_id,user_id) REFERENCES app_agent_tasks(task_id,user_id) ON DELETE CASCADE,
          CHECK ((kind='tool' AND tool IS NOT NULL AND
                    (stage='research' OR (stage='review' AND tool IN ('create_file','read_selected_file','calculate'))))
                 OR (kind!='tool' AND tool IS NULL)),
          CHECK (stage!='title' OR kind='model'),
          CHECK (kind='model' OR (input_tokens IS NULL AND output_tokens IS NULL)),
          CHECK ((state='started' AND finished_at IS NULL AND duration_ms IS NULL
                    AND input_tokens IS NULL AND output_tokens IS NULL)
                 OR (state!='started' AND finished_at IS NOT NULL))
        );
        INSERT INTO app_agent_events_v42
          (task_id,user_id,seq,attempt,fence,stage,kind,state,tool,created_at,finished_at,duration_ms,input_tokens,output_tokens)
          SELECT task_id,user_id,seq,attempt,fence,stage,kind,state,tool,created_at,finished_at,duration_ms,input_tokens,output_tokens
          FROM app_agent_events;
        DROP TABLE app_agent_events;
        ALTER TABLE app_agent_events_v42 RENAME TO app_agent_events;
        CREATE INDEX idx_app_agent_events_owner ON app_agent_events(user_id,task_id,seq);
        """,
    ),
    (
        43,
        """
        CREATE TABLE app_agent_events_v43 (
          task_id TEXT NOT NULL REFERENCES app_agent_tasks(task_id) ON DELETE CASCADE,
          user_id TEXT NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
          seq INTEGER NOT NULL CHECK (typeof(seq)='integer' AND seq>=1),
          attempt INTEGER NOT NULL CHECK (typeof(attempt)='integer' AND attempt>=1),
          fence INTEGER NOT NULL CHECK (typeof(fence)='integer' AND fence>=1),
          stage TEXT NOT NULL CHECK (stage IN ('plan','research','review','title')),
          kind TEXT NOT NULL CHECK (kind IN ('stage','model','tool')),
          state TEXT NOT NULL CHECK (state IN ('started','completed','failed','interrupted')),
          tool TEXT CHECK (tool IN ('web_search','web_fetch','create_file','read_selected_file','calculate','save_progress')),
          created_at TEXT NOT NULL,
          finished_at TEXT,
          duration_ms INTEGER CHECK (duration_ms IS NULL OR (typeof(duration_ms)='integer' AND duration_ms>=0)),
          input_tokens INTEGER CHECK (input_tokens IS NULL OR (typeof(input_tokens)='integer' AND input_tokens>=0)),
          output_tokens INTEGER CHECK (output_tokens IS NULL OR (typeof(output_tokens)='integer' AND output_tokens>=0)),
          PRIMARY KEY (task_id,seq),
          FOREIGN KEY (task_id,user_id) REFERENCES app_agent_tasks(task_id,user_id) ON DELETE CASCADE,
          CHECK ((kind='tool' AND tool IS NOT NULL AND
                    (stage='research' OR (stage='review' AND tool IN ('create_file','read_selected_file','calculate'))))
                 OR (kind!='tool' AND tool IS NULL)),
          CHECK (stage!='title' OR kind='model'),
          CHECK (kind='model' OR (input_tokens IS NULL AND output_tokens IS NULL)),
          CHECK ((state='started' AND finished_at IS NULL AND duration_ms IS NULL
                    AND input_tokens IS NULL AND output_tokens IS NULL)
                 OR (state!='started' AND finished_at IS NOT NULL))
        );
        INSERT INTO app_agent_events_v43
          (task_id,user_id,seq,attempt,fence,stage,kind,state,tool,created_at,finished_at,duration_ms,input_tokens,output_tokens)
          SELECT task_id,user_id,seq,attempt,fence,stage,kind,state,tool,created_at,finished_at,duration_ms,input_tokens,output_tokens
          FROM app_agent_events;
        DROP TABLE app_agent_events;
        ALTER TABLE app_agent_events_v43 RENAME TO app_agent_events;
        CREATE INDEX idx_app_agent_events_owner ON app_agent_events(user_id,task_id,seq);
        """,
    ),
    (
        44,
        """
        CREATE TABLE app_agent_events_v44 (
          task_id TEXT NOT NULL REFERENCES app_agent_tasks(task_id) ON DELETE CASCADE,
          user_id TEXT NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
          seq INTEGER NOT NULL CHECK (typeof(seq)='integer' AND seq>=1),
          attempt INTEGER NOT NULL CHECK (typeof(attempt)='integer' AND attempt>=1),
          fence INTEGER NOT NULL CHECK (typeof(fence)='integer' AND fence>=1),
          stage TEXT NOT NULL CHECK (stage IN ('plan','research','review','title')),
          kind TEXT NOT NULL CHECK (kind IN ('stage','model','tool')),
          state TEXT NOT NULL CHECK (state IN ('started','completed','failed','interrupted')),
          tool TEXT CHECK (tool IN ('web_search','web_fetch','create_file','read_selected_file','search_selected_file','calculate','save_progress')),
          created_at TEXT NOT NULL,
          finished_at TEXT,
          duration_ms INTEGER CHECK (duration_ms IS NULL OR (typeof(duration_ms)='integer' AND duration_ms>=0)),
          input_tokens INTEGER CHECK (input_tokens IS NULL OR (typeof(input_tokens)='integer' AND input_tokens>=0)),
          output_tokens INTEGER CHECK (output_tokens IS NULL OR (typeof(output_tokens)='integer' AND output_tokens>=0)),
          PRIMARY KEY (task_id,seq),
          FOREIGN KEY (task_id,user_id) REFERENCES app_agent_tasks(task_id,user_id) ON DELETE CASCADE,
          CHECK ((kind='tool' AND tool IS NOT NULL AND
                    (stage='research' OR (stage='review' AND tool IN ('create_file','read_selected_file','search_selected_file','calculate'))))
                 OR (kind!='tool' AND tool IS NULL)),
          CHECK (stage!='title' OR kind='model'),
          CHECK (kind='model' OR (input_tokens IS NULL AND output_tokens IS NULL)),
          CHECK ((state='started' AND finished_at IS NULL AND duration_ms IS NULL
                    AND input_tokens IS NULL AND output_tokens IS NULL)
                 OR (state!='started' AND finished_at IS NOT NULL))
        );
        INSERT INTO app_agent_events_v44
          (task_id,user_id,seq,attempt,fence,stage,kind,state,tool,created_at,finished_at,duration_ms,input_tokens,output_tokens)
          SELECT task_id,user_id,seq,attempt,fence,stage,kind,state,tool,created_at,finished_at,duration_ms,input_tokens,output_tokens
          FROM app_agent_events;
        DROP TABLE app_agent_events;
        ALTER TABLE app_agent_events_v44 RENAME TO app_agent_events;
        CREATE INDEX idx_app_agent_events_owner ON app_agent_events(user_id,task_id,seq);
        """,
    ),
    (
        45,
        """
        CREATE TABLE app_agent_events_v45 (
          task_id TEXT NOT NULL REFERENCES app_agent_tasks(task_id) ON DELETE CASCADE,
          user_id TEXT NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
          seq INTEGER NOT NULL CHECK (typeof(seq)='integer' AND seq>=1),
          attempt INTEGER NOT NULL CHECK (typeof(attempt)='integer' AND attempt>=1),
          fence INTEGER NOT NULL CHECK (typeof(fence)='integer' AND fence>=1),
          stage TEXT NOT NULL CHECK (stage IN ('plan','research','review','title')),
          kind TEXT NOT NULL CHECK (kind IN ('stage','model','tool')),
          state TEXT NOT NULL CHECK (state IN ('started','completed','failed','interrupted')),
          tool TEXT CHECK (tool IN ('web_search','web_fetch','create_file','read_selected_file','search_selected_file','read_output_file','calculate','save_progress')),
          created_at TEXT NOT NULL,
          finished_at TEXT,
          duration_ms INTEGER CHECK (duration_ms IS NULL OR (typeof(duration_ms)='integer' AND duration_ms>=0)),
          input_tokens INTEGER CHECK (input_tokens IS NULL OR (typeof(input_tokens)='integer' AND input_tokens>=0)),
          output_tokens INTEGER CHECK (output_tokens IS NULL OR (typeof(output_tokens)='integer' AND output_tokens>=0)),
          PRIMARY KEY (task_id,seq),
          FOREIGN KEY (task_id,user_id) REFERENCES app_agent_tasks(task_id,user_id) ON DELETE CASCADE,
          CHECK ((kind='tool' AND tool IS NOT NULL AND
                    (stage='research' OR (stage='review' AND tool IN ('create_file','read_selected_file','search_selected_file','read_output_file','calculate'))))
                 OR (kind!='tool' AND tool IS NULL)),
          CHECK (stage!='title' OR kind='model'),
          CHECK (kind='model' OR (input_tokens IS NULL AND output_tokens IS NULL)),
          CHECK ((state='started' AND finished_at IS NULL AND duration_ms IS NULL
                    AND input_tokens IS NULL AND output_tokens IS NULL)
                 OR (state!='started' AND finished_at IS NOT NULL))
        );
        INSERT INTO app_agent_events_v45
          (task_id,user_id,seq,attempt,fence,stage,kind,state,tool,created_at,finished_at,duration_ms,input_tokens,output_tokens)
          SELECT task_id,user_id,seq,attempt,fence,stage,kind,state,tool,created_at,finished_at,duration_ms,input_tokens,output_tokens
          FROM app_agent_events;
        DROP TABLE app_agent_events;
        ALTER TABLE app_agent_events_v45 RENAME TO app_agent_events;
        CREATE INDEX idx_app_agent_events_owner ON app_agent_events(user_id,task_id,seq);
        """,
    ),
    (
        46,
        """
        CREATE TABLE app_watches_v46 (
          watch_id TEXT PRIMARY KEY,
          user_id TEXT NOT NULL REFERENCES app_users(user_id) ON DELETE CASCADE,
          request_id TEXT NOT NULL CHECK (length(request_id) BETWEEN 1 AND 200),
          request_digest TEXT NOT NULL CHECK (length(request_digest)=64),
          title TEXT NOT NULL CHECK (length(title) BETWEEN 1 AND 100),
          url TEXT,
          criterion TEXT NOT NULL CHECK (length(criterion) BETWEEN 1 AND 2000),
          schedule_json TEXT NOT NULL CHECK (length(schedule_json)<=1000),
          limits_json TEXT NOT NULL CHECK (length(limits_json)<=1000),
          enabled INTEGER NOT NULL CHECK (typeof(enabled)='integer' AND enabled IN (0,1)),
          revision INTEGER NOT NULL DEFAULT 1 CHECK (revision>=1),
          next_run_at TEXT,
          failure_key TEXT NOT NULL DEFAULT '',
          created_at TEXT NOT NULL,
          updated_at TEXT NOT NULL,
          project_id TEXT CHECK (project_id IS NULL OR length(project_id) BETWEEN 1 AND 300),
          source_kind TEXT NOT NULL DEFAULT 'public_page',
          CHECK ((source_kind='public_page' AND url IS NOT NULL AND length(url) BETWEEN 1 AND 4096)
              OR (source_kind='project_files' AND url IS NULL)),
          UNIQUE (user_id,request_id)
        );
        INSERT INTO app_watches_v46
          (watch_id,user_id,request_id,request_digest,title,url,criterion,schedule_json,limits_json,
           enabled,revision,next_run_at,failure_key,created_at,updated_at,project_id)
        SELECT watch_id,user_id,request_id,request_digest,title,url,criterion,schedule_json,limits_json,
               enabled,revision,next_run_at,failure_key,created_at,updated_at,project_id
        FROM app_watches;
        DROP TABLE app_watches;
        ALTER TABLE app_watches_v46 RENAME TO app_watches;
        CREATE INDEX idx_app_watches_due ON app_watches(enabled,next_run_at);
        CREATE INDEX idx_app_watches_owner ON app_watches(user_id,created_at DESC,watch_id);
        CREATE INDEX idx_app_watches_project ON app_watches(user_id,project_id,created_at DESC,watch_id);
        CREATE TRIGGER trg_app_watch_source_immutable BEFORE UPDATE OF source_kind ON app_watches
        WHEN NEW.source_kind != OLD.source_kind
        BEGIN
          SELECT RAISE(ABORT,'Watch source scope is immutable');
        END;
        """,
    ),
    (
        47,
        """
        ALTER TABLE app_watches ADD COLUMN source_filename TEXT
          CHECK (source_filename IS NULL OR (source_kind='project_files'
            AND length(trim(source_filename)) BETWEEN 1 AND 255
            AND length(source_filename)<=255 AND instr(source_filename,char(0))=0
            AND instr(source_filename,'/')=0 AND instr(source_filename,char(92))=0
            AND instr(source_filename,':')=0));
        CREATE TRIGGER IF NOT EXISTS trg_app_watch_filename_immutable BEFORE UPDATE OF source_filename ON app_watches
        WHEN NEW.source_filename IS NOT OLD.source_filename
        BEGIN
          SELECT RAISE(ABORT,'Watch source filename is immutable');
        END;
        CREATE TABLE IF NOT EXISTS app_watch_file_text_baselines (
          watch_id TEXT PRIMARY KEY NOT NULL REFERENCES app_watches(watch_id) ON DELETE CASCADE,
          project_id TEXT NOT NULL,
          file_id TEXT NOT NULL,
          digest TEXT NOT NULL CHECK (length(digest)=64 AND digest NOT GLOB '*[^a-f0-9]*'),
          extraction_version TEXT NOT NULL,
          FOREIGN KEY (project_id,file_id) REFERENCES app_project_files(project_id,file_id) ON DELETE CASCADE
        );
        CREATE INDEX IF NOT EXISTS idx_watch_file_text_baselines_attachment
          ON app_watch_file_text_baselines(project_id,file_id);
        """,
    ),
    (
        48,
        """
        ALTER TABLE app_watches ADD COLUMN private_required INTEGER NOT NULL DEFAULT 0
          CHECK (typeof(private_required)='integer' AND private_required IN (0,1)
            AND (private_required=0 OR (source_kind='project_files' AND source_filename IS NOT NULL
              AND project_id IS NOT NULL)));
        CREATE TRIGGER IF NOT EXISTS trg_app_watch_privacy_immutable
        BEFORE UPDATE OF private_required ON app_watches
        WHEN NEW.private_required != OLD.private_required
        BEGIN
          SELECT RAISE(ABORT,'Watch privacy scope is immutable');
        END;
        """,
    ),
    (
        49,
        "\n".join((
            *(f"ALTER TABLE {table} ADD COLUMN {column} {definition};"
              for table, columns in WATCH_PAGE_COLUMN_DEFINITIONS.items() for column, definition in columns.items()),
            *WATCH_PAGE_TABLE_SQL,
        )),
    ),
    (
        50,
        "\n".join((
            f"ALTER TABLE app_agent_tasks ADD COLUMN input_request_base {AGENT_INPUT_REQUEST_BASE_DEFINITION};",
            *AGENT_INPUT_REQUEST_HISTORY_SQL,
        )),
    ),
    (
        51,
        "\n".join((
            f"ALTER TABLE app_agent_tasks ADD COLUMN private_required {AGENT_PRIVATE_REQUIRED_DEFINITION};",
            AGENT_PRIVACY_GUARD_SQL,
        )),
    ),
    (
        52,
        "\n".join((
            f"ALTER TABLE app_agent_tasks ADD COLUMN coding_workspace {AGENT_CODING_WORKSPACE_DEFINITION};",
            *CODING_WORKSPACE_SCHEMA_SQL,
            *CODING_WORKSPACE_EVENT_SCHEMA_SQL,
        )),
    ),
    (53, f"ALTER TABLE app_agent_events ADD COLUMN model {AGENT_EVENT_MODEL_DEFINITION};"),
    (
        54,
        """
        CREATE TABLE IF NOT EXISTS app_agent_actions (
          action_id INTEGER PRIMARY KEY AUTOINCREMENT,
          task_id TEXT NOT NULL,
          user_id TEXT NOT NULL,
          stage TEXT NOT NULL CHECK (stage IN ('research','review')),
          kind TEXT NOT NULL,
          state TEXT NOT NULL CHECK (state IN ('pending','committed','rejected')),
          base_revision INTEGER CHECK (base_revision IS NULL OR
            (typeof(base_revision)='integer' AND base_revision>=0)),
          arguments_json TEXT CHECK (arguments_json IS NULL OR
            (typeof(arguments_json)='text' AND json_valid(arguments_json) AND json_type(arguments_json)='object')),
          receipt_json TEXT CHECK (receipt_json IS NULL OR
            (typeof(receipt_json)='text' AND json_valid(receipt_json) AND json_type(receipt_json)='object')),
          created_at TEXT NOT NULL,
          finished_at TEXT,
          FOREIGN KEY (task_id,user_id) REFERENCES app_agent_tasks(task_id,user_id) ON DELETE CASCADE,
          CHECK ((state='pending' AND arguments_json IS NOT NULL AND receipt_json IS NULL AND finished_at IS NULL)
            OR (state IN ('committed','rejected') AND arguments_json IS NULL
              AND receipt_json IS NOT NULL AND finished_at IS NOT NULL))
        );
        CREATE INDEX IF NOT EXISTS idx_app_agent_actions_task
          ON app_agent_actions(task_id,action_id);
        """,
    ),
    (
        55,
        """
        CREATE TABLE IF NOT EXISTS app_watch_price_targets (
          watch_id TEXT NOT NULL PRIMARY KEY REFERENCES app_watches(watch_id) ON DELETE CASCADE,
          target_json TEXT NOT NULL CHECK (json_valid(target_json) AND json_type(target_json)='object'),
          ends_at TEXT NOT NULL,
          summary_json TEXT NOT NULL CHECK (json_valid(summary_json) AND json_type(summary_json)='object'
            AND length(CAST(summary_json AS BLOB))<=64000)
        );
        CREATE TRIGGER IF NOT EXISTS trg_app_watch_price_target_immutable
        BEFORE UPDATE OF watch_id,target_json,ends_at ON app_watch_price_targets BEGIN
          SELECT RAISE(ABORT,'Price targets have fixed terms and expiry');
        END;
        CREATE TABLE IF NOT EXISTS app_watch_price_slots (
          run_id TEXT NOT NULL PRIMARY KEY REFERENCES app_watch_runs(run_id) ON DELETE CASCADE,
          covers_due INTEGER NOT NULL CHECK(covers_due IN (0,1)),
          missed_checks INTEGER NOT NULL CHECK(typeof(missed_checks)='integer' AND missed_checks>=0)
        );
        """,
    ),
    (56, f"ALTER TABLE app_agent_events ADD COLUMN workspace_json {AGENT_EVENT_WORKSPACE_DEFINITION};"),
)

__all__ = [
    "AGENT_PRIVATE_REQUIRED_DEFINITION", "AGENT_PRIVACY_GUARD_SQL",
    "AGENT_INPUT_REQUEST_BASE_DEFINITION", "AGENT_INPUT_REQUEST_HISTORY_SQL",
    "AGENT_CODING_WORKSPACE_DEFINITION", "CODING_WORKSPACE_SCHEMA_SQL", "CODING_WORKSPACE_EVENT_SCHEMA_SQL",
    "AGENT_EVENT_MODEL_DEFINITION", "AGENT_EVENT_WORKSPACE_DEFINITION",
    "MIGRATIONS", "PRIVATE_PROCESSING_GUARDS_SQL", "PROJECT_FILE_ORIGIN_GUARD_SQL",
    "WATCH_PAGE_COLUMN_DEFINITIONS", "WATCH_PAGE_TABLE_SQL",
]
