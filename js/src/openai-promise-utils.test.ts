import { AsyncLocalStorage } from "node:async_hooks";
import { describe, expect, it } from "vite-plus/test";
import { newGlobalInvocationHook } from "./global-instrumentation-hooks";
import { openAIChannels } from "./instrumentation/providers/openai-interceptors";
import { wrapOpenAI } from "./wrappers/oai";
import {
  type APIPromise,
  createLazyAPIPromise,
} from "./wrappers/openai-promise-utils";

function apiPromise<T>(data: T, requestId: string): APIPromise<T> {
  const response = new Response(JSON.stringify(data), {
    headers: { "content-type": "application/json" },
  });
  const promise = Promise.resolve(data) as APIPromise<T>;
  promise.withResponse = async () => ({
    data,
    response,
    request_id: requestId,
  });
  promise.asResponse = async () => response;
  return promise;
}

describe("OpenAI API promise wrappers", () => {
  it("forwards asResponse without parsing the response body", async () => {
    const response = new Response(JSON.stringify({ value: "raw" }), {
      headers: { "content-type": "application/json" },
    });
    const nativePromise = apiPromise({ value: "parsed" }, "req_raw");
    let tracedWithResponseCalls = 0;
    let tracedAsResponseCalls = 0;
    const wrapped = createLazyAPIPromise(
      async () => {
        tracedWithResponseCalls++;
        return { data: { value: "parsed" }, response };
      },
      async () => {
        tracedAsResponseCalls++;
        return response;
      },
      () => nativePromise,
    );

    const raw = await wrapped.asResponse();
    expect(tracedWithResponseCalls).toBe(0);
    expect(tracedAsResponseCalls).toBe(1);
    await expect(raw.json()).resolves.toEqual({ value: "raw" });
  });

  it("does not trace the request again when parsed after asResponse", async () => {
    const response = new Response(JSON.stringify({ value: "raw" }), {
      headers: { "content-type": "application/json" },
    });
    const nativePromise = apiPromise({ value: "parsed" }, "req_raw");
    let tracedWithResponseCalls = 0;
    let tracedAsResponseCalls = 0;
    const wrapped = createLazyAPIPromise(
      async () => {
        tracedWithResponseCalls++;
        return { data: { value: "parsed" }, response };
      },
      async () => {
        tracedAsResponseCalls++;
        return response;
      },
      () => nativePromise,
    );

    await wrapped.asResponse();
    await expect(wrapped).resolves.toEqual({ value: "parsed" });
    expect(tracedWithResponseCalls).toBe(0);
    expect(tracedAsResponseCalls).toBe(1);
  });

  it("observes a manually wrapped and transformed create call once", async () => {
    const channel = openAIChannels.chatCompletionsCreate;
    const hook = newGlobalInvocationHook(
      `orchestrion:openai:${channel.channelName}`,
    );
    const observed: unknown[] = [];
    const received: unknown[] = [];
    const context = new AsyncLocalStorage<unknown>();
    const remove = channel.intercept((target, receiver, args, additional) => {
      observed.push(additional.span_info);
      return context.run(additional.span_info, () =>
        Reflect.apply(target, receiver, args),
      );
    });
    const resource = {
      create(
        params: { messages: unknown; span_info?: { name: string } },
        options?: unknown,
      ) {
        // This is the call emitted by the automatic instrumentation loader.
        return hook.invoke(
          (body, requestOptions) => {
            received.push([body, requestOptions, context.getStore()]);
            return apiPromise({ choices: [] }, "req");
          },
          this,
          [params, options],
          { moduleVersion: "7.0.0" },
        );
      },
    };
    try {
      const client = wrapOpenAI({
        chat: { completions: resource },
        embeddings: { create: () => apiPromise({ data: [] }, "req_embed") },
        moderations: {
          create: () => apiPromise({ results: [] }, "req_moderation"),
        },
      });
      const spanInfo = { name: "custom" };
      const options = { timeout: 10 };
      const result = client.chat.completions.create(
        { messages: [], span_info: spanInfo },
        options,
      );
      expect(received).toEqual([]);
      expect((await result.asResponse()).bodyUsed).toBe(false);
      await expect(result.withResponse()).resolves.toMatchObject({
        request_id: "req",
      });
      expect(received).toEqual([[{ messages: [] }, options, spanInfo]]);
      expect(observed).toEqual([spanInfo]);
      expect(Reflect.get(client.chat.completions, "parse")).toBeUndefined();
    } finally {
      remove();
    }
  });

  it("invokes the OpenAI hook for asResponse-only calls", async () => {
    const phases: string[] = [];
    let result: unknown;
    const remove = openAIChannels.chatCompletionsCreate.intercept(
      (target, receiver, args) => {
        phases.push("called");
        const promise = Reflect.apply(target, receiver, args);
        promise.then(
          (value) => {
            phases.push("resolved");
            result = value;
          },
          () => {
            phases.push("error");
          },
        );
        return promise;
      },
    );

    try {
      const client = wrapOpenAI({
        chat: {
          completions: {
            create: (_params: { messages: unknown }) =>
              apiPromise({ choices: [] }, "req_raw"),
          },
        },
        embeddings: { create: () => apiPromise({ data: [] }, "req_embed") },
        moderations: {
          create: () => apiPromise({ results: [] }, "req_moderation"),
        },
      });

      const response = await client.chat.completions
        .create({ messages: [] })
        .asResponse();
      expect(response.bodyUsed).toBe(false);
      await new Promise<void>((resolve) => setTimeout(resolve, 0));
    } finally {
      remove();
    }

    expect(phases).toEqual(["called", "resolved"]);
    expect(result).toBeUndefined();
  });

  it("does not consume a raw response body and preserves cancellation", async () => {
    let cancelled = false;
    let pulls = 0;
    const response = new Response(
      new ReadableStream(
        {
          pull(controller) {
            pulls++;
            controller.enqueue(
              new TextEncoder().encode(JSON.stringify({ choices: [] })),
            );
          },
          cancel() {
            cancelled = true;
          },
        },
        { highWaterMark: 0 },
      ),
      { headers: { "content-type": "application/json" } },
    );
    const promise: APIPromise<{ choices: unknown[] }> = Object.assign(
      Promise.resolve({ choices: [] as unknown[] }),
      {
        asResponse: async () => response,
        withResponse: async () => ({ data: { choices: [] }, response }),
      },
    );
    const phases: string[] = [];
    const remove = openAIChannels.chatCompletionsCreate.intercept(
      (target, receiver, args) => {
        phases.push("called");
        const promise = Reflect.apply(target, receiver, args);
        promise.then(
          (value) => {
            phases.push("resolved");
          },
          () => {
            phases.push("error");
          },
        );
        return promise;
      },
    );

    try {
      const client = wrapOpenAI({
        chat: {
          completions: {
            create: (_params: { messages: unknown }) => promise,
          },
        },
        embeddings: { create: () => apiPromise({ data: [] }, "req_embed") },
        moderations: {
          create: () => apiPromise({ results: [] }, "req_moderation"),
        },
      });

      const raw = await client.chat.completions
        .create({ messages: [] })
        .asResponse();
      expect(raw).toBe(response);
      expect(raw.bodyUsed).toBe(false);
      expect(pulls).toBe(0);
      expect(phases).toEqual(["called", "resolved"]);

      const reader = raw.body?.getReader();
      await reader?.read();
      await reader?.cancel();
      expect(cancelled).toBe(true);
    } finally {
      remove();
    }
  });

  it.each([false, true])(
    "preserves request_id for chat responses with stream=%s",
    async (stream) => {
      const client = wrapOpenAI({
        chat: {
          completions: {
            create: (_params: { messages: unknown; stream?: boolean }) =>
              apiPromise({ choices: [] }, "req_chat"),
          },
        },
        embeddings: { create: () => apiPromise({ data: [] }, "req_embed") },
        moderations: {
          create: () => apiPromise({ results: [] }, "req_moderation"),
        },
      });

      await expect(
        client.chat.completions.create({ messages: [], stream }).withResponse(),
      ).resolves.toMatchObject({ request_id: "req_chat" });
    },
  );
});
