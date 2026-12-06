import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { initDb, getDb } from '../../db/index.js';
import { encrypt } from '../../lib/crypto.js';
import {
  ModelDiscoveryService,
  startLiveModelDiscovery,
  triggerLiveModelDiscovery,
  resetLiveDiscoveryThrottle,
} from '../../services/model-discovery.js';
import { triggerBuiltinModelDiscovery } from '../../services/builtin-model-discovery.js';
import { NodeScheduler } from '../../lib/scheduler.js';
import { recordCatalogModelTombstone } from '../../services/model-state.js';

const realFetch = globalThis.fetch;

function addKey(platform: string, secret = 'sk-secret-key-123456', status = 'healthy') {
  const { encrypted, iv, authTag } = encrypt(secret);
  getDb()
    .prepare(
      `INSERT INTO api_keys (platform, label, encrypted_key, iv, auth_tag, status, enabled)
       VALUES (?, '', ?, ?, ?, ?, 1)`,
    )
    .run(platform, encrypted, iv, authTag, status);
}

describe('ModelDiscoveryService (live /v1/models discovery)', () => {
  beforeEach(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    delete process.env.DISCOVERY_ENABLED;
    delete process.env.DISCOVERY_INTERVAL_MS;
    delete process.env.DISCOVERY_AUTO_ENABLE;
    delete process.env.DISCOVERY_INCLUDE_FUNDED;
    delete process.env.DISCOVERY_PLATFORMS;
    resetLiveDiscoveryThrottle();
    initDb(':memory:');
  });

  afterEach(() => {
    globalThis.fetch = realFetch;
    vi.useRealTimers();
    vi.restoreAllMocks();
    delete process.env.DISCOVERY_ENABLED;
    delete process.env.DISCOVERY_INTERVAL_MS;
    delete process.env.DISCOVERY_AUTO_ENABLE;
    delete process.env.DISCOVERY_INCLUDE_FUNDED;
    delete process.env.DISCOVERY_PLATFORMS;
    resetLiveDiscoveryThrottle();
  });

  it('discovers OpenRouter :free models, Gemini generateContent models, and safe OpenAI-compat models while respecting tombstones', async () => {
    const db = getDb();
    addKey('openrouter', 'sk-or-secret');
    addKey('google', 'AIzaSySecretKey999');
    addKey('groq', 'gsk_secret');
    // Funded account must be excluded by default
    addKey('siliconflow', 'sk-sf-funded');

    recordCatalogModelTombstone(db, 'chat', 'groq', 'tombstoned-groq-model');

    globalThis.fetch = vi.fn(async (input: string | URL) => {
      const url = String(input);
      if (url.includes('openrouter.ai/api/v1/models')) {
        return new Response(
          JSON.stringify({
            data: [
              {
                id: 'meta-llama/new-free-model:free',
                context_length: 131072,
                pricing: { prompt: '0', completion: '0' },
                architecture: { modality: 'text+image->text' },
                description: 'Supports tools',
              },
              {
                id: 'openai/paid-gpt-5',
                context_length: 128000,
                pricing: { prompt: '0.00001', completion: '0.00003' },
              },
            ],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        );
      }
      if (url.includes('generativelanguage.googleapis.com/v1beta/models')) {
        return new Response(
          JSON.stringify({
            models: [
              {
                name: 'models/gemini-live-test-thinking',
                inputTokenLimit: 1048576,
                supportedGenerationMethods: ['generateContent'],
              },
              {
                name: 'models/embedding-001',
                supportedGenerationMethods: ['embedContent'],
              },
            ],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        );
      }
      if (url.includes('api.groq.com/openai/v1/models')) {
        return new Response(
          JSON.stringify({
            data: [{ id: 'fresh-groq-r1' }, { id: 'tombstoned-groq-model' }],
          }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        );
      }
      throw new Error(`Unexpected fetch to ${url}`);
    }) as any;

    const service = new ModelDiscoveryService(db);
    const result = await service.runDiscovery();

    expect(result.failures).toEqual([]);
    expect(result.tombstoned).toBeGreaterThanOrEqual(1);
    expect(result.added).toBeGreaterThanOrEqual(3);

    const orRow = db
      .prepare("SELECT source, supports_vision, supports_tools FROM models WHERE platform = 'openrouter' AND model_id = 'meta-llama/new-free-model:free'")
      .get() as any;
    expect(orRow).toMatchObject({ source: 'live-discovery', supports_vision: 1, supports_tools: 1 });

    const provRow = db
      .prepare("SELECT source, discovered_at FROM model_discovery_provenance WHERE kind = 'chat' AND platform = 'openrouter' AND model_id = 'meta-llama/new-free-model:free'")
      .get() as any;
    expect(provRow?.source).toBe('live-discovery');
    expect(provRow?.discovered_at).toBeTruthy();

    const paidRow = db
      .prepare("SELECT 1 FROM models WHERE platform = 'openrouter' AND model_id = 'openai/paid-gpt-5'")
      .get();
    expect(paidRow).toBeUndefined();

    const geminiRow = db
      .prepare("SELECT context_window, source FROM models WHERE platform = 'google' AND model_id = 'gemini-live-test-thinking'")
      .get() as any;
    expect(geminiRow).toEqual({ context_window: 1048576, source: 'live-discovery' });

    const groqTombstoned = db
      .prepare("SELECT 1 FROM models WHERE platform = 'groq' AND model_id = 'tombstoned-groq-model'")
      .get();
    expect(groqTombstoned).toBeUndefined();

    // Funded platform (siliconflow) should not be polled unless DISCOVERY_INCLUDE_FUNDED=true
    const sfFetch = (globalThis.fetch as any).mock.calls.some((c: any[]) => String(c[0]).includes('siliconflow'));
    expect(sfFetch).toBe(false);
  });

  it('redacts API keys from error logs if a Gemini poll fails', async () => {
    const db = getDb();
    addKey('google', 'AIzaSuperSecretTokenValue');
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});

    globalThis.fetch = vi.fn(async (input: string | URL) => {
      throw new Error(`Fetch failed for ${String(input)}`);
    }) as any;

    const service = new ModelDiscoveryService(db);
    const result = await service.runDiscovery('google');

    expect(result.failures).toHaveLength(1);
    expect(result.failures[0]!.error).not.toContain('AIzaSuperSecretTokenValue');
    expect(errSpy).toHaveBeenCalled();
    expect(String(errSpy.mock.calls[0]![0])).not.toContain('AIzaSuperSecretTokenValue');
  });

  it('triggers live discovery on key_added/healthy via triggerBuiltinModelDiscovery when DISCOVERY_ENABLED=true', async () => {
    const db = getDb();
    process.env.DISCOVERY_ENABLED = 'true';
    addKey('groq', 'gsk_trigger_secret');

    globalThis.fetch = vi.fn(async (input: string | URL) => {
      const url = String(input);
      if (url.includes('api.groq.com/openai/v1/models')) {
        return new Response(
          JSON.stringify({ data: [{ id: 'groq-triggered-model' }] }),
          { status: 200, headers: { 'content-type': 'application/json' } },
        );
      }
      throw new Error(`Unexpected fetch to ${url}`);
    }) as any;

    const directRun = triggerLiveModelDiscovery(db, 'groq', 'key_added');
    expect(directRun).not.toBeNull();
    const res = await directRun!;
    expect(res.added).toBe(1);

    const row = db
      .prepare("SELECT source FROM models WHERE platform = 'groq' AND model_id = 'groq-triggered-model'")
      .get() as { source: string } | undefined;
    expect(row?.source).toBe('live-discovery');

    resetLiveDiscoveryThrottle();
    (globalThis.fetch as any).mockImplementationOnce(async () =>
      new Response(
        JSON.stringify({ data: [{ id: 'groq-hook-triggered-model' }] }),
        { status: 200, headers: { 'content-type': 'application/json' } },
      ),
    );
    triggerBuiltinModelDiscovery(db, 'groq', 'key_added');
    await vi.waitFor(() => {
      const wiredRow = db
        .prepare("SELECT source FROM models WHERE platform = 'groq' AND model_id = 'groq-hook-triggered-model'")
        .get() as { source: string } | undefined;
      expect(wiredRow?.source).toBe('live-discovery');
    });
  });

  it('schedules a 15s boot pass and periodic interval via startLiveModelDiscovery', async () => {
    vi.useFakeTimers();
    const db = getDb();
    process.env.DISCOVERY_ENABLED = 'true';
    process.env.DISCOVERY_INTERVAL_MS = '60000';
    addKey('groq', 'gsk_sched_secret');

    let callCount = 0;
    globalThis.fetch = vi.fn(async () => {
      callCount += 1;
      return new Response(
        JSON.stringify({ data: [{ id: `groq-sched-model-${callCount}` }] }),
        { status: 200, headers: { 'content-type': 'application/json' } },
      );
    }) as any;

    const scheduler = new NodeScheduler();
    const stop = startLiveModelDiscovery(db, scheduler);
    expect(stop).not.toBeNull();

    await vi.advanceTimersByTimeAsync(15_000);
    expect(callCount).toBe(1);

    await vi.advanceTimersByTimeAsync(60_000);
    expect(callCount).toBe(2);

    stop!();
    await vi.advanceTimersByTimeAsync(60_000);
    expect(callCount).toBe(2);
  });
});

