import { describe, it, expect, beforeEach } from 'vitest';
import type { Express } from 'express';
import { createApp } from '../../app.js';
import { initDb, getDb } from '../../db/index.js';
import { mintDashboardToken } from '../helpers/auth.js';
import { recordCatalogModelTombstone } from '../../services/model-state.js';
import { applyDeclarativeConfig, parseSimpleYaml } from '../../services/declarative-config.js';
import { isIpInAllowedSubnets } from '../../lib/url-guard.js';

describe('POST /api/models/register & YAML declarative config & SSRF CIDR allowlist', () => {
  let app: Express;
  let token = '';

  beforeEach(() => {
    process.env.ENCRYPTION_KEY = '0'.repeat(64);
    initDb(':memory:');
    app = createApp();
    token = mintDashboardToken();
  });

  async function postJson(path: string, body: unknown) {
    const server = app.listen(0, '127.0.0.1');
    if (!server.listening) await new Promise<void>((resolve) => server.once('listening', () => resolve()));
    const addr = server.address() as { port: number };
    const res = await fetch(`http://127.0.0.1:${addr.port}${path}`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${token}`,
      },
      body: JSON.stringify(body),
    });
    const json = await res.json();
    server.close();
    return { status: res.status, body: json as any };
  }

  it('registers chat, custom:*, and search models with source=user and clears tombstones', async () => {
    const db = getDb();
    recordCatalogModelTombstone(db, 'chat', 'cerebras', 'llama-3.3-70b');

    const chatRes = await postJson('/api/models/register', {
      platform: 'cerebras',
      model_id: 'llama-3.3-70b',
      modality: 'chat',
      display_name: 'Cerebras Llama 3.3 70B',
      capabilities: { context_window: 128000, supports_tools: true },
    });
    expect(chatRes.status).toBe(200);
    expect(chatRes.body.success).toBe(true);

    const chatRow = db
      .prepare("SELECT source, enabled, context_window FROM models WHERE platform = 'cerebras' AND model_id = 'llama-3.3-70b'")
      .get();
    expect(chatRow).toEqual({ source: 'user', enabled: 1, context_window: 128000 });
    expect(
      db.prepare("SELECT 1 FROM catalog_model_tombstones WHERE platform = 'cerebras' AND model_id = 'llama-3.3-70b'").get(),
    ).toBeUndefined();

    const customRes = await postJson('/api/models/register', {
      platform: 'custom:homelab-ollama',
      model_id: 'qwen2.5-coder:32b',
      display_name: 'Qwen 2.5 Coder 32B (Local)',
      capabilities: { context_window: 32768, supports_tools: true },
    });
    expect(customRes.status).toBe(200);
    const customRow = db
      .prepare("SELECT source, endpoint_scope FROM models WHERE platform = 'custom' AND model_id = 'qwen2.5-coder:32b'")
      .get();
    expect(customRow).toEqual({ source: 'user', endpoint_scope: 'custom:homelab-ollama' });

    const searchRes = await postJson('/api/models/register', {
      platform: 'brave',
      model_id: 'brave-search',
      modality: 'search',
      display_name: 'Brave Search',
    });
    expect(searchRes.status).toBe(200);
    const searchRow = db
      .prepare("SELECT modality, source FROM media_models WHERE platform = 'brave' AND model_id = 'brave-search'")
      .get();
    expect(searchRow).toEqual({ modality: 'search', source: 'user' });
  });

  it('rejects unsupported platform or modality', async () => {
    const res = await postJson('/api/models/register', {
      platform: 'nonexistent-provider',
      model_id: 'foo',
      modality: 'chat',
    });
    expect(res.status).toBe(400);
  });

  it('parses YAML declarative catalog & discovery settings', () => {
    const yaml = `
catalog:
  feedUrl: "https://example.github.io/catalog.json"
  publicKey: "-----BEGIN PUBLIC KEY-----\\nABC\\n-----END PUBLIC KEY-----"
  pruneMode: "custom-preserve"
  syncIntervalMs: 21600000
discovery:
  enabled: true
  intervalMs: 43200000
  autoEnable: true
`;
    const parsed = parseSimpleYaml(yaml);
    applyDeclarativeConfig(parsed, 'freellmapi.config.yaml');
    expect(process.env.CATALOG_FEED_URL).toBe('https://example.github.io/catalog.json');
    expect(process.env.CATALOG_PRUNE_MODE).toBe('custom-preserve');
    expect(process.env.CATALOG_SYNC_INTERVAL_MS).toBe('21600000');
    expect(process.env.DISCOVERY_ENABLED).toBe('true');
    expect(process.env.DISCOVERY_INTERVAL_MS).toBe('43200000');
    expect(process.env.DISCOVERY_AUTO_ENABLE).toBe('true');
  });

  it('matches IPv4 CIDR overrides via SSRF_ALLOWED_SUBNETS', () => {
    expect(isIpInAllowedSubnets('192.168.1.42', '192.168.1.0/24,172.17.0.0/16')).toBe(true);
    expect(isIpInAllowedSubnets('172.17.0.5', '192.168.1.0/24,172.17.0.0/16')).toBe(true);
    expect(isIpInAllowedSubnets('10.0.0.5', '192.168.1.0/24,172.17.0.0/16')).toBe(false);
  });
});
