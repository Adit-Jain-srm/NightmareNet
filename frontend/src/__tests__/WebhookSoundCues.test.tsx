import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { SettingsPanel } from "@/components/dashboard/SettingsPanel";
import { ToastProvider } from "@/components/ui/Toast";

const { testWebhook } = vi.hoisted(() => ({ testWebhook: vi.fn() }));

vi.mock("@/lib/api", () => ({
  getWebhooks: vi.fn().mockResolvedValue({
    webhooks: [{ url: "https://example.com/webhook", events: ["run_complete"] }],
  }),
  saveWebhooks: vi.fn(),
  testWebhook,
}));

describe("webhook connection outcome sounds", () => {
  let context: { state: string };
  let start: ReturnType<typeof vi.fn>;
  let frequency: ReturnType<typeof vi.fn>;

  beforeEach(() => {
    localStorage.clear();
    vi.stubGlobal("matchMedia", vi.fn((query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn(),
    })));
    testWebhook.mockReset();
    start = vi.fn();
    frequency = vi.fn();
    const mockContext = {
      state: "running",
      currentTime: 0,
      destination: {},
      createOscillator: () => ({
        type: "sine",
        frequency: { setValueAtTime: frequency },
        connect: vi.fn().mockReturnThis(),
        start,
        stop: vi.fn(),
      }),
      createGain: () => ({
        gain: {
          setValueAtTime: vi.fn(),
          exponentialRampToValueAtTime: vi.fn(),
          linearRampToValueAtTime: vi.fn(),
        },
        connect: vi.fn().mockReturnThis(),
      }),
    };
    context = mockContext;
    vi.stubGlobal("AudioContext", function () { return mockContext; });
  });

  afterEach(() => {
    cleanup();
    // The real sound module caches its context. Close this test's instance so
    // the next test exercises its own context and availability setting.
    context.state = "closed";
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  for (const outcome of ["success", "failure"] as const) {
    for (const mode of ["enabled", "muted", "reduced-motion", "unavailable"] as const) {
      it(`${outcome}: preserves visible feedback with sound ${mode}`, async () => {
        if (mode === "muted") {
          localStorage.setItem("nightmarenet-sound-enabled", "false");
        }
        if (mode === "reduced-motion") {
          vi.spyOn(window, "matchMedia").mockImplementation((query) => ({
            matches: true,
            media: query,
            onchange: null,
            addListener: vi.fn(),
            removeListener: vi.fn(),
            addEventListener: vi.fn(),
            removeEventListener: vi.fn(),
            dispatchEvent: vi.fn(),
          }));
        }
        if (mode === "unavailable") vi.stubGlobal("AudioContext", undefined);

        let resolve!: (value: { status: string }) => void;
        let reject!: (error: Error) => void;
        testWebhook.mockReturnValue(new Promise<{ status: string }>((res, rej) => {
          resolve = res;
          reject = rej;
        }));

        render(<ToastProvider><SettingsPanel /></ToastProvider>);
        fireEvent.click(screen.getByRole("button", { name: "Notifications" }));
        const button = await screen.findByRole("button", { name: "Test Connection" });
        fireEvent.click(button);
        expect(testWebhook).toHaveBeenCalledTimes(1);
        expect(screen.getByText("Testing Webhook")).toBeInTheDocument();
        // Pending feedback uses the notification cue, never an outcome cue.
        expect(frequency).not.toHaveBeenCalledWith(523, 0);
        expect(frequency).not.toHaveBeenCalledWith(200, 0);
        start.mockClear();
        frequency.mockClear();

        await act(async () => {
          if (outcome === "success") resolve({ status: "success" });
          else reject(new Error("Connection refused"));
        });

        expect(screen.getByText(
          outcome === "success" ? "Webhook Verified" : "Connection Failed",
        )).toBeInTheDocument();
        expect(screen.getByText(
          outcome === "success" ? "Test notification sent successfully." : "Connection refused",
        )).toBeInTheDocument();
        expect(start).toHaveBeenCalledTimes(mode === "enabled" ? 1 : 0);
        if (mode === "enabled") {
          expect(frequency).toHaveBeenCalledWith(outcome === "success" ? 523 : 200, 0);
          if (outcome === "success") expect(frequency).toHaveBeenCalledWith(659, 0.02);
        }
      });
    }

    it(`${outcome}: honors mute changes while the request is pending`, async () => {
      let finish!: () => void;
      testWebhook.mockReturnValue(new Promise<{ status: string }>((resolve, reject) => {
        finish = () => {
          if (outcome === "success") resolve({ status: "success" });
          else reject(new Error("Connection refused"));
        };
      }));
      render(<ToastProvider><SettingsPanel /></ToastProvider>);
      fireEvent.click(screen.getByRole("button", { name: "Notifications" }));
      fireEvent.click(await screen.findByRole("button", { name: "Test Connection" }));
      fireEvent.click(screen.getByRole("switch", { name: "Toggle UI sounds" }));
      expect(localStorage.getItem("nightmarenet-sound-enabled")).toBe("false");
      start.mockClear();
      await act(async () => finish());
      expect(screen.getByText(
        outcome === "success" ? "Webhook Verified" : "Connection Failed",
      )).toBeInTheDocument();
      expect(start).not.toHaveBeenCalled();
    });
  }
});
