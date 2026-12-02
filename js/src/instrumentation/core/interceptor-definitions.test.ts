import { randomUUID } from "node:crypto";
import { expect, it } from "vite-plus/test";
import { channel, defineInterceptor } from "./interceptor-definitions";

it("defines sync and async wrapping contracts without tracing configuration", async () => {
  const hooks = defineInterceptor(randomUUID(), {
    sync: channel<[number], number>({ channelName: "sync" }),
    async: channel<[string], Promise<string>, { suffix: string }>({
      channelName: "async",
    }),
  });
  expect(hooks.sync).not.toHaveProperty("tracingChannel");
  expect(hooks.sync).not.toHaveProperty("instrumentationName");
  const remove = hooks.sync.intercept(
    (target, receiver, [n]) => target.call(receiver, n + 1) * 2,
  );
  expect(hooks.sync.invoke((n) => n + 3, undefined, [2], {})).toBe(12);
  remove();
  hooks.async.intercept((target, receiver, [s], additional) =>
    target.call(receiver, s + additional.suffix),
  );
  expect(
    await hooks.async.invoke(async (s) => s.toUpperCase(), undefined, ["a"], {
      suffix: "b",
    }),
  ).toBe("AB");
});

it("leaves nested and independent calls to the same method intercepted", () => {
  const { method } = defineInterceptor(randomUUID(), {
    method: channel<[object], void>({ channelName: "method" }),
  });
  const receiver = { kind: "resource" };
  const request = { model: "test" };
  const observed: unknown[] = [];
  method.intercept((target, self, args) => {
    observed.push([self, args[0]]);
    return Reflect.apply(target, self, args);
  });
  const call = method.bindOriginal(function (this: object, value: object) {
    // The receiver and argument must both match the forwarded invocation.
    method.invoke(() => {}, null, [value], {});
    method.invoke(() => {}, this, [receiver], {});
    method.invoke(
      () => {
        method.invoke(() => {}, this, [value], {});
      },
      this,
      [value],
      {},
    );
  }, receiver);
  call(request);
  method.invoke(() => {}, receiver, [request], {});
  expect(observed).toEqual([
    [null, request],
    [receiver, receiver],
    [receiver, request],
    [receiver, request],
  ]);
});
