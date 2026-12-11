/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */
const { ArtifactIndexedDBCache } = require("../../src/artifact_cache");

function createFakeIndexedDB({ abortAfterAddSuccess = false } = {}) {
  const records = new Map();

  function makeTransaction(mode) {
    const tx = {
      mode,
      error: null,
      oncomplete: null,
      onerror: null,
      onabort: null,
      objectStore() {
        return {
          get(key) {
            const req = { result: undefined, error: null, onsuccess: null, onerror: null };
            queueMicrotask(() => {
              req.result = records.get(key);
              if (req.onsuccess) req.onsuccess({ target: req });
              if (tx.oncomplete) tx.oncomplete({ target: tx });
            });
            return req;
          },
          add(record) {
            const req = { result: undefined, error: null, onsuccess: null, onerror: null };
            queueMicrotask(() => {
              if (req.onsuccess) req.onsuccess({ target: req });
              if (abortAfterAddSuccess) {
                tx.error = new Error("Simulated transaction abort");
                if (tx.onabort) tx.onabort({ target: tx });
                return;
              }
              records.set(record.url, record);
              if (tx.oncomplete) tx.oncomplete({ target: tx });
            });
            return req;
          },
          delete(key) {
            const req = { result: undefined, error: null, onsuccess: null, onerror: null };
            queueMicrotask(() => {
              records.delete(key);
              if (req.onsuccess) req.onsuccess({ target: req });
              if (tx.oncomplete) tx.oncomplete({ target: tx });
            });
            return req;
          },
        };
      },
    };
    return tx;
  }

  const db = {
    objectStoreNames: { contains: () => true },
    createObjectStore: () => {},
    transaction(_stores, mode) {
      return makeTransaction(mode);
    },
  };

  return {
    records,
    indexedDB: {
      open() {
        const req = { result: db, error: null, onupgradeneeded: null, onsuccess: null, onerror: null };
        queueMicrotask(() => {
          if (req.onsuccess) req.onsuccess({ target: req });
        });
        return req;
      },
    },
  };
}

describe("ArtifactIndexedDBCache", () => {
  const originalIndexedDB = global.indexedDB;
  const originalFetch = global.fetch;

  afterEach(() => {
    global.indexedDB = originalIndexedDB;
    global.fetch = originalFetch;
  });

  test("stores ArrayBuffer payloads as Blob and returns ArrayBuffer on read", async () => {
    const fake = createFakeIndexedDB();
    global.indexedDB = fake.indexedDB;
    const payload = new Uint8Array([10, 20, 30, 40]);
    global.fetch = async () => ({
      ok: true,
      clone() {
        return {
          arrayBuffer: async () => payload.buffer.slice(0),
        };
      },
    });

    const cache = new ArtifactIndexedDBCache("test-blob-cache");
    const url = "https://example.com/params_shard_0.bin";
    const result = await cache.fetchWithCache(url, "arraybuffer");

    const stored = fake.records.get(url);
    expect(stored).toBeDefined();
    expect(stored.data).toBeInstanceOf(Blob);
    expect(result).toBeInstanceOf(ArrayBuffer);
    expect(Array.from(new Uint8Array(result))).toEqual([10, 20, 30, 40]);
  });

  test("preserves backward compatibility with legacy raw ArrayBuffer entries", async () => {
    const fake = createFakeIndexedDB();
    const url = "https://example.com/legacy_shard.bin";
    const legacy = new Uint8Array([1, 2, 3, 4]).buffer;
    fake.records.set(url, { url, data: legacy });
    global.indexedDB = fake.indexedDB;

    const cache = new ArtifactIndexedDBCache("test-legacy-cache");
    const result = await cache.fetchWithCache(url, "arraybuffer");

    expect(result).toBe(legacy);
  });

  test("rejects addToIndexedDB when transaction aborts after request.onsuccess", async () => {
    const fake = createFakeIndexedDB({ abortAfterAddSuccess: true });
    global.indexedDB = fake.indexedDB;

    const cache = new ArtifactIndexedDBCache("test-abort-cache");
    await expect(
      cache.addToIndexedDB(
        "https://example.com/large_shard.bin",
        { arrayBuffer: async () => new Uint8Array([5, 6, 7]).buffer },
        "arraybuffer",
      ),
    ).rejects.toThrow("Simulated transaction abort");
    expect(fake.records.size).toBe(0);
  });
});
