import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import * as crypto from 'node:crypto';
import { initDb, getDb } from '../../db/index.js';
import {
  applyCatalog,
  syncCatalog,
  verifyCatalogSignature,
  catalogPruneMode,
  catalogSyncIntervalMs,
} from '../../services/catalog-sync.js';

type AnyCatalog = Parameters<typeof applyCatalog>[1];

const realFetch = globalThis.fetch;

function baseModel(over: Partial<AnyCatalog['models'][number]> = {}): AnyCatalog['models'][number] {
  return {
    platform: 'groq',
    modelId: 'test-model',
    displayName: 'Test Model',
    intelligenceRank: 10,
    speedRank: 5,
    sizeLabel: 'Medium',
    limits: { rpm: 30, rpd: 1000, tpm: 6000, tpd: null },
    monthlyTokenBudget: '',
    contextWindow: 8192,
    enabled: true,
    supportsVision: false,
    supportsTools: true,
    ...over,
  };
}

function existingCatalogModels(): AnyCatalog['models'] {
  const rows = getDb()
    .prepare(
      `SELECT platform, model_id, display_name, intelligence_rank, speed_rank, size_label,
              rpm_limit, rpd_limit, tpm_limit, tpd_limit, monthly_token_budget, context_window,
              enabled, supports_vision, supports_tools
         FROM models WHERE source = 'catalog'`,
    )
    .all() as Array<Record<string, unknown>>;
  return rows.map((r) =>
    baseModel({
      platform: r.platform as string,
      modelId: r.model_id as string,
      displayName: r.display_name as string,
      intelligenceRank: r.intelligence_rank as number,
      speedRank: r.speed_rank as number,
      sizeLabel: r.size_label as string,
      limits: {
        rpm: r.rpm_limit as number | null,
        rpd: r.rpd_limit as number | null,
        tpm: r.tpm_limit as number | null,
        tpd: r.tpd_limit as number | null,
      },
      monthlyTokenBudget: r.monthly_token_budget as string,
      contextWindow: r.context_window as number | null,
      enabled: (r.enabled as number) === 1,
      supportsVision: (r.supports_vision as number) === 1,
      supportsTools: (r.supports_tools as number) === 1,
    }),
  );
}

describe('Self-hosted live catalog sync extensions', () => {
  const { publicKey: pubA, privateKey: privA } = crypto.generateKeyPairSync('ed25519');
  const { publicKey: pubB, privateKey: privB } = crypto.generateKeyPairSync('ed25519');
  const pubAPem = pubA.export({ type: 'spki', format: 'pem' }).toString();
  const pubBDerB64 = (pubB.export({ type: 'spki', format: 'der' }) as Buffer).toString('base64');

  beforeEach(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    delete process.env.CATALOG_FEED_URL;
    delete process.env.CATALOG_PUBLIC_KEY;
    delete process.env.CATALOG_PUBLIC_KEY_PREVIOUS;
    delete process.env.CATALOG_PRUNE_MODE;
    delete process.env.CATALOG_DISABLE_SYNC;
    delete process.env.CATALOG_SYNC_INTERVAL_MS;
    initDb(':memory:');
  });

  afterEach(() => {
    globalThis.fetch = realFetch;
    vi.restoreAllMocks();
    delete process.env.CATALOG_FEED_URL;
    delete process.env.CATALOG_PUBLIC_KEY;
    delete process.env.CATALOG_PUBLIC_KEY_PREVIOUS;
    delete process.env.CATALOG_PRUNE_MODE;
    delete process.env.CATALOG_DISABLE_SYNC;
    delete process.env.CATALOG_SYNC_INTERVAL_MS;
  });

  it('verifies valid PEM and Base64 SPKI signatures, supports key rotation, and rejects tampered bytes', () => {
    const payload = Buffer.from(JSON.stringify({ version: '2099.01.01', models: [] }));
    const sigA = crypto.sign(null, payload, privA).toString('base64');
    const sigB = crypto.sign(null, payload, privB).toString('base64');

    expect(verifyCatalogSignature(payload, sigA, pubAPem)).toBe(true);
    expect(verifyCatalogSignature(payload, sigB, pubBDerB64)).toBe(true);
    // Rotation: primary is Key B, fallback previous is Key A
    expect(verifyCatalogSignature(payload, sigA, pubBDerB64, pubAPem)).toBe(true);
    expect(verifyCatalogSignature(payload, sigB, pubBDerB64, pubAPem)).toBe(true);

    const tampered = Buffer.from(JSON.stringify({ version: '2099.01.02', models: [] }));
    expect(verifyCatalogSignature(tampered, sigA, pubAPem)).toBe(false);
  });

  it('preserves user and live-discovery rows during custom-preserve pruning', () => {
    const db = getDb();
    db.exec(`
      INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, source, enabled)
      VALUES
        ('groq', 'stale-catalog', 'Stale', 10, 10, 'catalog', 1),
        ('groq', 'discovered-free', 'New Free Model', 10, 10, 'live-discovery', 1),
        ('custom', 'local-llama', 'Local Ollama', 10, 10, 'user', 1);
    `);

    const freshCatalog: AnyCatalog = {
      version: '2099.01.02',
      generatedAt: new Date().toISOString(),
      tier: 'live',
      models: [
        ...existingCatalogModels().filter((m) => !(m.platform === 'groq' && m.modelId === 'stale-catalog')),
        baseModel({ platform: 'groq', modelId: 'active-catalog', displayName: 'Active Model' }),
      ],
      quirks: [],
    };

    applyCatalog(db, freshCatalog, 'custom-preserve');

    const groqAndCustom = db
      .prepare("SELECT platform, model_id, source FROM models WHERE platform IN ('groq', 'custom') AND model_id IN ('stale-catalog', 'discovered-free', 'local-llama', 'active-catalog') ORDER BY model_id")
      .all();

    expect(groqAndCustom).toEqual([
      { platform: 'groq', model_id: 'active-catalog', source: 'catalog' },
      { platform: 'groq', model_id: 'discovered-free', source: 'live-discovery' },
      { platform: 'custom', model_id: 'local-llama', source: 'user' },
    ]);
  });

  it('skips all deletions in additive mode', () => {
    const db = getDb();
    db.exec(`
      INSERT INTO models (platform, model_id, display_name, intelligence_rank, speed_rank, source, enabled)
      VALUES ('groq', 'keep-even-if-omitted', 'Keep Me', 10, 10, 'catalog', 1);
    `);

    applyCatalog(db, {
      version: '2099.01.03',
      generatedAt: new Date().toISOString(),
      tier: 'live',
      models: [baseModel({ platform: 'groq', modelId: 'added-only' })],
      quirks: [],
    }, 'additive');

    const row = db.prepare("SELECT model_id FROM models WHERE platform = 'groq' AND model_id = 'keep-even-if-omitted'").get();
    expect(row).toBeTruthy();
  });

  it('fetches static CATALOG_FEED_URL with detached .sig sidecar and applies verified payload', async () => {
    const catalogPayload: AnyCatalog = {
      version: '2099.02.01',
      generatedAt: new Date().toISOString(),
      tier: 'live',
      models: [
        ...existingCatalogModels(),
        baseModel({ platform: 'cerebras', modelId: 'llama-3.3-70b', displayName: 'Cerebras Llama 3.3 70B' }),
      ],
      quirks: [],
    };
    const raw = Buffer.from(JSON.stringify(catalogPayload), 'utf8');
    const sig = crypto.sign(null, raw, privA).toString('base64');

    process.env.CATALOG_FEED_URL = 'https://example.github.io/freellmapi-catalog-pipeline/catalog.json';
    process.env.CATALOG_PUBLIC_KEY = pubAPem;
    process.env.CATALOG_SYNC_INTERVAL_MS = '21600000';

    expect(catalogPruneMode()).toBe('custom-preserve');
    expect(catalogSyncIntervalMs()).toBe(21600000);

    globalThis.fetch = vi.fn(async (input: string | URL) => {
      const url = String(input);
      if (url.endsWith('/catalog.json')) {
        return new Response(raw, { status: 200, headers: { 'content-type': 'application/json' } });
      }
      if (url.endsWith('/catalog.json.sig')) {
        return new Response(sig, { status: 200, headers: { 'content-type': 'text/plain' } });
      }
      return new Response('not found', { status: 404 });
    }) as any;

    const result = await syncCatalog();
    expect(result).toMatchObject({ ok: true, action: 'applied', version: '2099.02.01' });

    const inserted = getDb()
      .prepare("SELECT display_name, source FROM models WHERE platform = 'cerebras' AND model_id = 'llama-3.3-70b'")
      .get();
    expect(inserted).toEqual({ display_name: 'Cerebras Llama 3.3 70B', source: 'catalog' });
  });

  it('suspends outbound queries when CATALOG_DISABLE_SYNC=true', async () => {
    process.env.CATALOG_DISABLE_SYNC = 'true';
    const mockFetch = vi.fn();
    globalThis.fetch = mockFetch as any;

    const result = await syncCatalog();
    expect(result).toMatchObject({ ok: true, detail: 'disabled' });
    expect(mockFetch).not.toHaveBeenCalled();
  });
});
