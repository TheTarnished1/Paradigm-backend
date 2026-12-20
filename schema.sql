-- Oris Study App — Lakebase Postgres Schema (Neon project: oris-study)
-- Apply via direct (non-pooled) connection string or Neon SQL migration.

CREATE TABLE IF NOT EXISTS oris_workspaces (
  id TEXT PRIMARY KEY,
  sync_token_hash TEXT NOT NULL,
  auth_user_id TEXT UNIQUE,
  learner_meta JSONB NOT NULL DEFAULT '{}'::jsonb,
  calibration JSONB NOT NULL DEFAULT '{}'::jsonb,
  exam_dates JSONB NOT NULL DEFAULT '{}'::jsonb,
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS oris_courses (
  id TEXT NOT NULL,
  workspace_id TEXT NOT NULL REFERENCES oris_workspaces(id) ON DELETE CASCADE,
  name TEXT NOT NULL,
  sub TEXT NOT NULL DEFAULT '',
  source TEXT NOT NULL DEFAULT 'manual',
  topics JSONB NOT NULL DEFAULT '[]'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  PRIMARY KEY (workspace_id, id)
);

CREATE TABLE IF NOT EXISTS oris_progress (
  workspace_id TEXT NOT NULL REFERENCES oris_workspaces(id) ON DELETE CASCADE,
  topic_id TEXT NOT NULL,
  mark_status TEXT,
  schedule JSONB,
  plate_override JSONB,
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  PRIMARY KEY (workspace_id, topic_id)
);

CREATE TABLE IF NOT EXISTS oris_mistakes (
  id TEXT NOT NULL,
  workspace_id TEXT NOT NULL REFERENCES oris_workspaces(id) ON DELETE CASCADE,
  course_id TEXT NOT NULL DEFAULT '',
  course_name TEXT NOT NULL DEFAULT '',
  topic_id TEXT NOT NULL DEFAULT '',
  topic_title TEXT NOT NULL DEFAULT '',
  tag TEXT NOT NULL,
  note TEXT NOT NULL DEFAULT '',
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  PRIMARY KEY (workspace_id, id)
);

CREATE TABLE IF NOT EXISTS oris_sources (
  id TEXT NOT NULL,
  workspace_id TEXT NOT NULL REFERENCES oris_workspaces(id) ON DELETE CASCADE,
  filename TEXT NOT NULL,
  char_count INTEGER NOT NULL DEFAULT 0,
  truncated BOOLEAN NOT NULL DEFAULT FALSE,
  chunks JSONB NOT NULL DEFAULT '[]'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  PRIMARY KEY (workspace_id, id)
);

CREATE INDEX IF NOT EXISTS idx_oris_courses_workspace ON oris_courses (workspace_id);
CREATE INDEX IF NOT EXISTS idx_oris_progress_workspace ON oris_progress (workspace_id);
CREATE INDEX IF NOT EXISTS idx_oris_mistakes_workspace ON oris_mistakes (workspace_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_oris_sources_workspace ON oris_sources (workspace_id);
