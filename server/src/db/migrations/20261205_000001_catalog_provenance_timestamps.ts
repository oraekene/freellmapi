// Migration: discovery provenance timestamps (model_discovery_provenance)
// Created: 2026-12-05
//
// DOWN: reversible (drops model_discovery_provenance)
//
// Kept as a dedicated companion table rather than ALTERing models /
// embedding_models / media_models directly so earlier table-rebuild and
// DROP COLUMN migrations (and upstream rebases) stay completely non-conflicting.

import type { Db } from '../types.js';

export function up(db: Db): void {
  db.exec(`
    CREATE TABLE IF NOT EXISTS model_discovery_provenance (
      kind TEXT NOT NULL DEFAULT 'chat',
      platform TEXT NOT NULL,
      model_id TEXT NOT NULL,
      source TEXT NOT NULL DEFAULT 'live-discovery',
      discovered_at TEXT NOT NULL DEFAULT (datetime('now')),
      PRIMARY KEY (kind, platform, model_id)
    );
    CREATE INDEX IF NOT EXISTS idx_model_discovery_provenance_source
      ON model_discovery_provenance(source);
  `);
}

export function down(db: Db): void {
  db.exec(`
    DROP INDEX IF EXISTS idx_model_discovery_provenance_source;
    DROP TABLE IF EXISTS model_discovery_provenance;
  `);
}
