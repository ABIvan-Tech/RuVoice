import { describe, expect, it } from "vitest";
import {
  CLONE_CONSENT_VERSION,
  MODEL_LICENSES,
  cloneConsentKey,
  grantCloneConsent,
  hasCloneConsent,
  runWithCloneConsent,
} from "./legal";

function makeMemoryStorage() {
  const map = new Map<string, string>();
  return {
    getItem: (k: string) => map.get(k) ?? null,
    setItem: (k: string, v: string) => {
      map.set(k, v);
    },
  };
}

describe("legal & clone consent", () => {
  it("lists all models with license, source url, and commercial flag", () => {
    const names = MODEL_LICENSES.map((m) => m.name);
    expect(names.some((n) => n.includes("Qwen3-TTS"))).toBe(true);
    expect(names.some((n) => n.includes("Chatterbox"))).toBe(true);
    expect(names.some((n) => n.includes("Whisper"))).toBe(true);
    expect(names.some((n) => n.includes("Silero Stress"))).toBe(true);
    for (const m of MODEL_LICENSES) {
      expect(m.license.length).toBeGreaterThan(0);
      if (m.url) expect(m.url.startsWith("https://")).toBe(true);
      expect(m.commercial).toBe("Да");
    }
  });

  it("blocks generate and preview without consent and runs after granting", () => {
    const store = makeMemoryStorage();
    let started = 0;
    let prompted = 0;
    const blocked = runWithCloneConsent({
      demoActive: false,
      voiceFolder: "/voices/actor",
      storage: store,
      onNeedsConsent: () => {
        prompted += 1;
      },
      run: () => {
        started += 1;
      },
    });
    expect(blocked).toBe(false);
    expect(started).toBe(0);
    expect(prompted).toBe(1);

    grantCloneConsent("/voices/actor", store);
    const allowed = runWithCloneConsent({
      demoActive: false,
      voiceFolder: "/voices/actor",
      storage: store,
      onNeedsConsent: () => {
        prompted += 1;
      },
      run: () => {
        started += 1;
      },
    });
    expect(allowed).toBe(true);
    expect(started).toBe(1);
    expect(prompted).toBe(1);
  });

  it("scopes clone consent to voice folder and consent version", () => {
    const store = makeMemoryStorage();
    expect(hasCloneConsent("/voices/hero", store)).toBe(false);
    grantCloneConsent("/voices/hero", store);
    expect(hasCloneConsent("/voices/hero", store)).toBe(true);
    expect(hasCloneConsent("/voices/other", store)).toBe(false);
    expect(cloneConsentKey("/voices/hero")).toContain(CLONE_CONSENT_VERSION);
  });
});
