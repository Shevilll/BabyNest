/**
 * Tests for the real semantic-search path.
 *
 * Covers:
 *   - VectorStoreAdapter returns the true top-K nearest neighbours by cosine
 *     similarity (the fix for issue #232 — no more random-score retrieval).
 *   - EmbeddingService produces deterministic, content-dependent vectors and
 *     a working cosine-similarity helper (issue #231 support).
 *
 * These tests use small, hand-crafted unit vectors so they run quickly and
 * deterministically without downloading any model. The ONNX inference path
 * (Transformers.js) is integration-level and is exercised on-device at
 * runtime rather than in this unit test.
 */

import vectorStoreAdapter from '../VectorStoreAdapter';
import embeddingService from '../EmbeddingService';

describe('VectorStoreAdapter exact semantic search', () => {
  // 3-dim toy vectors keep the assertions easy to reason about.
  const DIM = 3;

  beforeEach(async () => {
    await vectorStoreAdapter.clear();
    vectorStoreAdapter.destroy();
    await vectorStoreAdapter.initialize({dimension: DIM});
  });

  it('reports the real exact-search mode (not mock)', () => {
    expect(vectorStoreAdapter.getStats().mode).toBe('exact');
  });

  it('ranks results by true cosine similarity to the query', async () => {
    // Three orthogonal-ish documents pointing along distinct axes.
    await vectorStoreAdapter.addDocument('x', {label: 'x-axis'}, [1, 0, 0]);
    await vectorStoreAdapter.addDocument('y', {label: 'y-axis'}, [0, 1, 0]);
    await vectorStoreAdapter.addDocument('z', {label: 'z-axis'}, [0, 0, 1]);

    // A query aligned mostly with the x-axis, slightly toward y.
    const results = await vectorStoreAdapter.search([0.9, 0.1, 0.0], 3);

    expect(results).toHaveLength(3);
    // The most similar document must be 'x', then 'y', then 'z'.
    expect(results.map(r => r.id)).toEqual(['x', 'y', 'z']);
    // Similarities must be sorted strictly descending and meaningful (not random).
    expect(results[0].similarity).toBeGreaterThan(results[1].similarity);
    expect(results[1].similarity).toBeGreaterThan(results[2].similarity);
    // Identical-direction vector scores ~1; orthogonal scores ~0.
    expect(results[0].similarity).toBeGreaterThan(0.99);
    expect(results[2].similarity).toBeLessThan(0.01);
  });

  it('honours topK', async () => {
    await vectorStoreAdapter.addDocument('a', {}, [1, 0, 0]);
    await vectorStoreAdapter.addDocument('b', {}, [0, 1, 0]);
    await vectorStoreAdapter.addDocument('c', {}, [0, 0, 1]);

    const results = await vectorStoreAdapter.search([1, 0, 0], 2);
    expect(results).toHaveLength(2);
    expect(results[0].id).toBe('a');
  });

  it('applies metadata filters before scoring', async () => {
    await vectorStoreAdapter.addDocument('p1', {priority: 'high'}, [1, 0, 0]);
    await vectorStoreAdapter.addDocument('p2', {priority: 'low'}, [1, 0, 0]);

    const results = await vectorStoreAdapter.search([1, 0, 0], 5, {
      priority: 'high',
    });
    expect(results).toHaveLength(1);
    expect(results[0].id).toBe('p1');
  });

  it('rejects query vectors of the wrong dimension', async () => {
    await expect(vectorStoreAdapter.search([1, 0], 1)).rejects.toThrow(
      /dimension mismatch/,
    );
  });
});

describe('EmbeddingService (mock fallback path)', () => {
  beforeEach(async () => {
    embeddingService.destroy();
    // Explicitly use the deterministic mock path so the test needs no model.
    await embeddingService.initialize({useMockEmbeddings: true});
  });

  it('reports mock mode when mock embeddings are requested', () => {
    expect(embeddingService.getStats().modelType).toBe('mock');
  });

  it('produces deterministic, unit-length, content-dependent vectors', async () => {
    const [a, b] = await embeddingService.embed(['hello world', 'goodbye']);
    const aAgain = await embeddingService.embed('hello world');

    expect(a).toHaveLength(embeddingService.getDimension());
    // Same text -> same vector (deterministic).
    expect(aAgain).toEqual(a);
    // Different text -> different vector.
    expect(a).not.toEqual(b);
    // L2-normalized.
    const norm = Math.sqrt(a.reduce((s, v) => s + v * v, 0));
    expect(norm).toBeCloseTo(1, 5);
  });

  it('computes cosine similarity correctly', () => {
    expect(embeddingService.cosineSimilarity([1, 0], [1, 0])).toBeCloseTo(1, 6);
    expect(embeddingService.cosineSimilarity([1, 0], [0, 1])).toBeCloseTo(0, 6);
    expect(embeddingService.cosineSimilarity([1, 0], [-1, 0])).toBeCloseTo(
      -1,
      6,
    );
  });
});
