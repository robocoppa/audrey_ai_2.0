import AxeBuilder from "@axe-core/playwright";
import { expect, test, type BrowserContext, type Locator, type Page, type Route } from "@playwright/test";

const CONVERSATION_ID = "con_browser_test";

test("centers Audrey Auto with a glowing orbit and loading label", async ({ page }) => {
  let releaseSession: () => void = () => undefined;
  const sessionGate = new Promise<void>((resolve) => {
    releaseSession = resolve;
  });
  let releaseIdentity: () => void = () => undefined;
  const identityGate = new Promise<void>((resolve) => {
    releaseIdentity = resolve;
  });
  await page.route("**/api/**", async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname === "/api/me/preferences") {
      await sessionGate;
      await json(route, browserPreferences());
      return;
    }
    if (url.pathname === "/api/me") {
      await identityGate;
      await json(route, browserUser());
      return;
    }
    if (url.pathname === "/api/conversations" && route.request().method() === "GET") {
      await json(route, { items: [browserConversation("Loading workspace")], next_cursor: null });
      return;
    }
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}/messages`) {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/models") {
      await json(route, { items: browserModels() });
      return;
    }
    if (url.pathname === "/api/skills") {
      await json(route, { enabled: true, status: "ready", items: browserSkills() });
      return;
    }
    if (url.pathname === "/api/projects") {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./", { waitUntil: "domcontentloaded" });

  const accountCheck = page.getByRole("status", { name: "Processing Cloudflare Authentication" });
  await expect(accountCheck).toBeVisible();
  await expect(accountCheck.locator("strong")).toHaveText("Processing Cloudflare Authentication");
  await expect(accountCheck.locator(".audrey-loader-copy > span")).toHaveText("Please wait...");
  const assertRimCycle = async (status: Locator, cycleMs: number) => {
    const rim = status.locator(".audrey-loading-rim-fill");
    await expect(status.locator(".audrey-loading-rim")).toBeVisible();
    await expect(rim).toHaveAttribute("pathLength", "100");
    expect(await rim.evaluate((circle) => getComputedStyle(circle).strokeDasharray
      .split(/[,\s]+/u).filter(Boolean).map((value) => Number.parseFloat(value))))
      .toEqual([100, 100]);
    const motion = await status.evaluate((root, duration) => {
      const circle = root.querySelector(".audrey-loading-rim-fill")!;
      const leader = root.querySelector(".audrey-loading-orbit")!;
      const sweep = circle.getAnimations()[0];
      const orbit = leader.getAnimations()[0];
      if (!sweep || !orbit) throw new Error("The rim and its leader must animate together.");
      sweep.pause();
      orbit.pause();
      const offsets = [0, 0.25, 0.5, 0.75, 0.99999].map((fraction) => {
        sweep.currentTime = fraction * duration;
        return Number.parseFloat(getComputedStyle(circle).strokeDashoffset);
      });
      const clockwiseAngles = [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875].map((fraction) => {
        orbit.currentTime = fraction * duration;
        const matrix = new DOMMatrix(getComputedStyle(leader).transform);
        const angle = Math.atan2(matrix.b, matrix.a) * 180 / Math.PI;
        return (Math.round(angle) + 360) % 360;
      });
      return { sweepDuration: sweep.effect!.getComputedTiming().duration,
        leaderDuration: orbit.effect!.getComputedTiming().duration, offsets, clockwiseAngles };
    }, cycleMs);
    expect(motion.sweepDuration).toBe(cycleMs);
    expect(motion.leaderDuration).toBe(cycleMs / 2);
    for (const [index, expected] of [100, 50, 0, -50, -100].entries()) {
      expect(motion.offsets[index]).toBeCloseTo(expected, 1);
    }
    expect(motion.clockwiseAngles).toEqual([0, 90, 180, 270, 0, 90, 180, 270]);
  };
  await assertRimCycle(accountCheck, 120000);
  const authenticationRim = await accountCheck.locator(".audrey-loading-rim-fill").elementHandle();
  releaseIdentity();

  const loader = page.getByRole("status", { name: "Loading" });
  const portrait = loader.locator("img");
  const orbit = loader.locator(".audrey-loading-orbit");
  await expect(loader).toBeVisible();
  await expect(loader).toHaveText("Loading...");
  await expect.poll(() => authenticationRim!.evaluate((circle) => circle.isConnected)).toBe(false);
  await expect.poll(() => loader.locator(".audrey-loading-rim-fill").evaluate((circle) => (
    Number.parseFloat(getComputedStyle(circle).strokeDashoffset)
  ))).toBeGreaterThan(50);
  await assertRimCycle(loader, 4000);
  const dotCounts = await loader.locator(".audrey-loading-dots").evaluate((dots) => {
    const animations = dots.getAnimations({ subtree: true });
    for (const animation of animations) animation.pause();
    return [100, 900, 1500, 1900].map((time) => {
      for (const animation of animations) animation.currentTime = time;
      return [...dots.children].filter((dot) => Number(getComputedStyle(dot).opacity) > 0.5).length;
    });
  });
  expect(dotCounts).toEqual([1, 2, 3, 1]);
  await expect(portrait).toBeVisible();
  await expect.poll(
    () => portrait.evaluate((image) => (image as HTMLImageElement).naturalWidth),
  ).toBeGreaterThan(0);
  await expect.poll(
    () => orbit.evaluate((element) => getComputedStyle(element).animationName),
  ).toBe("audrey-loading-orbit");
  await expect.poll(
    () => orbit.evaluate((element) => getComputedStyle(element).filter),
  ).not.toBe("none");
  await expect.poll(
    () => portrait.evaluate((image) => getComputedStyle(image).opacity),
  ).toBe("0.8");

  const loaderBox = await loader.boundingBox();
  const portraitBox = await portrait.boundingBox();
  const viewport = page.viewportSize();
  expect(loaderBox).not.toBeNull();
  expect(portraitBox).not.toBeNull();
  expect(viewport).not.toBeNull();
  expect(Math.abs((portraitBox?.x ?? 0) + (portraitBox?.width ?? 0) / 2 - (viewport?.width ?? 0) / 2))
    .toBeLessThan(2);
  expect(Math.abs((portraitBox?.y ?? 0) + (portraitBox?.height ?? 0) / 2 - (viewport?.height ?? 0) / 2))
    .toBeLessThan(2);

  await page.emulateMedia({ reducedMotion: "reduce" });
  await expect(loader.locator(".audrey-loading-rim-fill")).toHaveCSS("stroke-dashoffset", "0px");
  await expect(loader.locator(".audrey-loading-rim-fill")).toHaveCSS("animation-name", "none");
  await expect(orbit).toHaveCSS("animation-name", "none");
  await expect.poll(() => orbit.evaluate((element) => getComputedStyle(element, "::after").display))
    .toBe("none");
  await page.emulateMedia({ reducedMotion: "no-preference" });
  releaseSession();
  await expect(page.getByRole("link", { name: "Audrey home" })).toBeVisible();
});

test("holds through multiple transient Access bootstrap rejections", async ({ page }) => {
  const sessionRequests: string[] = [];
  let identityReads = 0;

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/projects") return json(route, { items: [], next_cursor: null });
    if (url.pathname === "/api/skills") return json(route, { enabled: true, status: "ready", items: browserSkills() });
    if (url.pathname === "/api/me") {
      identityReads += 1;
      sessionRequests.push(url.pathname);
      if (identityReads <= 3) {
        await route.fulfill({
          status: 401,
          contentType: "application/json",
          body: JSON.stringify({ detail: "Missing bearer token." }),
        });
        return;
      }
      await json(route, browserUser());
      return;
    }
    if (url.pathname === "/api/me/preferences") {
      sessionRequests.push(url.pathname);
      await json(route, browserPreferences());
      return;
    }
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      await json(route, {
        items: [browserConversation("Recovered Access session")],
        next_cursor: null,
      });
      return;
    }
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}/messages`) {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/models") {
      await json(route, { items: browserModels() });
      return;
    }
    await route.abort("failed");
  });

  await page.goto(`/chat/${CONVERSATION_ID}?__cf_access_message=logged_out&kept=yes#chat`);

  const handoff = page.getByRole("status", { name: "Processing Cloudflare Authentication" });
  await expect(handoff.getByText("Processing Cloudflare Authentication", { exact: true })).toBeVisible();
  await expect(handoff.getByText("Please wait...", { exact: true })).toBeVisible();
  await expect(page.locator(".topbar")).toHaveCount(0);
  await expect(page.getByText("A quieter place to think.")).toHaveCount(0);

  await expect(page.getByRole("heading", { name: "Recovered Access session" })).toBeVisible();
  expect(sessionRequests).toEqual([
    "/api/me",
    "/api/me",
    "/api/me",
    "/api/me",
    "/api/me/preferences",
  ]);
  await expect(page.getByText("A quieter place to think.")).toHaveCount(0);
  await expect(page.getByText("Not connected")).toHaveCount(0);
  const recoveredUrl = new URL(page.url());
  expect(recoveredUrl.pathname).toBe(`/chat/${CONVERSATION_ID}`);
  expect(recoveredUrl.searchParams.get("kept")).toBe("yes");
  expect(recoveredUrl.searchParams.has("__cf_access_message")).toBe(false);
  expect(recoveredUrl.hash).toBe("#chat");
});

test("holds a valid new Access identity for Audrey approval", async ({ page }) => {
  const requests: string[] = [];
  await page.route("**/api/**", async (route) => {
    const url = new URL(route.request().url());
    requests.push(url.pathname);
    if (url.pathname === "/api/me") {
      await json(route, {
        ...browserUser(),
        id: "usr_pending",
        status: "pending",
        groups: [],
      });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./");

  await expect(page.getByRole("heading", { name: "Approval is pending" })).toBeVisible();
  await expect(page.getByText("alice@example.com")).toBeVisible();
  await expect(page.locator(".topbar")).toHaveCount(0);
  expect(requests).toEqual(["/api/me"]);
});

async function expectAdminDetailsAligned(rows: Locator, details: [string, string]) {
  const positions = await Promise.all(details.map(async (detail) => {
    const row = rows.filter({ hasText: detail });
    const subtitle = await row.getByText(detail, { exact: true }).evaluate((element) => {
      const range = document.createRange();
      range.selectNodeContents(element);
      const { right, y, height } = range.getBoundingClientRect();
      return { right, center: y + height / 2 };
    });
    const status = (await row.locator(".account-status, .admin-model-state").boundingBox())!;
    const picker = (await row.locator("select, .admin-model-role-trigger").boundingBox())!;
    const center = picker.y + picker.height / 2;
    expect(Math.abs(subtitle.center - center)).toBeLessThan(2);
    expect(Math.abs(status.y + status.height / 2 - center)).toBeLessThan(2);
    expect(subtitle.right).toBeLessThan(status.x);
    const gap = picker.x - status.x - status.width;
    expect(gap).toBeGreaterThan(0);
    expect(gap).toBeLessThan(24);
    return { subtitleRight: subtitle.right, statusRight: status.x + status.width, pickerLeft: picker.x };
  }));
  expect(positions[0].subtitleRight).toBeCloseTo(positions[1].subtitleRight, 0);
  expect(positions[0].statusRight).toBeCloseTo(positions[1].statusRight, 0);
  expect(positions[0].pickerLeft).toBe(positions[1].pickerLeft);
}

test("aligns admin controls, saves role access, and drags models into order", async ({ page }) => {
  let pending = {
    ...browserUser(),
    id: "usr_pending",
    email: "pending@example.com",
    display_name: "Pending Person",
    status: "pending",
    groups: [] as string[],
    created_at: "2026-09-15T00:00:00Z",
    updated_at: "2026-09-15T00:00:00Z",
    last_seen_at: "2026-09-15T00:00:00Z",
  };
  let directModel = {
    id: "direct/qwen3.8:latest",
    label: "Qwen 3.8",
    description: "Direct local Qwen.",
    kind: "direct",
    mode: "direct",
    presentation: "local",
    capabilities: ["text", "thinking"],
    enabled: true,
    audience: "testers",
    visibility: "public",
    roles: ["testers"],
    portrait_url: "",
    concrete_model: "qwen3.8:latest",
  };
  const freshSignup = {
    ...pending,
    id: "usr_fresh",
    email: "fresh@example.com",
    display_name: "Fresh Signup",
  };
  let includeFreshSignup = false;
  let adminUserLoads = 0;
  const modelPatches: unknown[] = [];
  const secondModel = { ...directModel, id: "direct/second:cloud", label: "Second", concrete_model: "second:cloud", policy_overridden: true };
  let orderedModels = [directModel, secondModel];
  const modelOrders: unknown[] = [];

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/me") {
      await json(route, {
        ...browserUser(),
        id: "usr_admin",
        role: "admin",
        groups: ["admins", "users"],
      });
      return;
    }
    if (url.pathname === "/api/skills") {
      await json(route, { enabled: true, status: "ready", items: browserSkills() });
      return;
    }
    if (url.pathname === "/api/capabilities") {
      await json(route, { status: "ready", generated_at: "2026-10-07T00:00:00Z", chat: { status: "available" }, tools: { status: "available" }, knowledge: { status: "available" }, skills: { status: "available" } });
      return;
    }
    if (url.pathname === "/api/me/preferences") {
      await json(route, browserPreferences());
      return;
    }
    if (url.pathname === "/api/models") {
      await json(route, {
        items: directModel.enabled
          ? browserModels()
          : browserModels().filter(({ id }) => id !== directModel.id),
      });
      return;
    }
    if (url.pathname === "/api/admin/users") {
      adminUserLoads += 1;
      await json(route, {
        items: [
          { ...pending, id: "usr_admin", display_name: "Owner", email: "owner@example.com", role: "admin", status: "active", groups: ["admins", "users"] },
          pending, ...(includeFreshSignup ? [freshSignup] : []),
        ],
      });
      return;
    }
    if (url.pathname === "/api/admin/users/usr_pending/approve") {
      pending = { ...pending, status: "active", groups: ["users"] };
      await json(route, pending);
      return;
    }
    if (url.pathname === "/api/admin/models") {
      await json(route, { items: orderedModels, source: "ollama", warning: "" });
      return;
    }
    if (url.pathname === "/api/admin/roles") {
      await json(route, { items: [
        { id: "users", name: "Users", description: "", system: true, user_count: 1 },
        { id: "testers", name: "Testers", description: "", system: true, user_count: 0 },
        { id: "bots", name: "Bots", description: "", system: true, user_count: 0 },
        { id: "admins", name: "Administrators", description: "", system: true, user_count: 1 },
      ] });
      return;
    }
    if (url.pathname === "/api/admin/model-profiles/direct%2Fqwen3.8%3Alatest") {
      const modelPatch = request.postDataJSON() as {
        visibility: string;
        roles: string[];
        display_name: string;
      };
      modelPatches.push(modelPatch);
      directModel = { ...directModel, ...modelPatch, policy_overridden: true };
      orderedModels = orderedModels.map((model) => model.id === directModel.id ? directModel : model);
      await json(route, directModel);
      return;
    }
    if (url.pathname === "/api/admin/model-order") {
      const order = request.postDataJSON() as { model_ids: string[] };
      modelOrders.push(order);
      orderedModels = order.model_ids.map((id) => orderedModels.find((model) => model.id === id)!);
      await json(route, order);
      return;
    }
    if (url.pathname === "/api/projects") {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      await json(route, {
        items: [{
          ...browserConversation("Admin recovery"),
          default_mode: "direct",
          default_model_id: directModel.id,
        }],
        next_cursor: null,
      });
      return;
    }
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}/messages`) {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./");
  await page.getByRole("button", { name: "Admin Panel" }).click();
  await expect(page.getByRole("dialog", { name: "Access control" })).toBeVisible();
  await expect(page.locator("#admin-accounts-panel .admin-record-list")).toHaveCSS("flex-direction", "column");

  const account = page.locator(".admin-record").filter({ hasText: "Pending Person" });
  await expect.poll(() => account.evaluate((row) => row.getBoundingClientRect().height)).toBeLessThan(110);
  await account.getByRole("button", { name: "Approve as user" }).click();
  await expect(account.getByText("active")).toBeVisible();
  await expect.poll(() => account.evaluate((row) => row.getBoundingClientRect().height)).toBeLessThan(70);

  await page.getByRole("tab", { name: /Models/u }).click();
  await expect(page.getByText("Live Ollama inventory")).toBeVisible();
  await expect(page.locator("#admin-models-panel .admin-record-list")).toHaveCSS("flex-direction", "column");
  const model = page.locator(".admin-model-record").filter({ hasText: "Qwen 3.8" });
  await expect.poll(() => model.evaluate((row) => row.getBoundingClientRect().height)).toBeLessThan(70);
  // The owner has no delete action, but the role/status columns retain their position.
  await page.getByRole("tab", { name: /Accounts/u }).click();
  await expectAdminDetailsAligned(page.locator(".admin-user-record"), ["owner@example.com", "pending@example.com"]);
  await page.getByRole("tab", { name: /Models/u }).click();
  await expectAdminDetailsAligned(page.locator(".admin-model-record"), ["qwen3.8:latest", "second:cloud"]);
  const access = model.getByRole("button", { name: "Model access for Qwen 3.8" });
  await access.click();
  await page.getByRole("checkbox", { name: "Testers" }).uncheck();
  await page.getByRole("checkbox", { name: "Bots" }).check();
  await page.getByRole("button", { name: "Save access" }).click();
  await expect(access).toHaveText(/Bots/u);
  expect(modelPatches).toEqual([{ visibility: "public", roles: ["bots"], display_name: "Qwen 3.8" }]);
  const second = page.locator(".admin-model-record").filter({ hasText: "Second" });
  await expectAdminDetailsAligned(page.locator(".admin-model-record"), ["qwen3.8:latest", "second:cloud"]);
  const grip = await second.getByRole("button", { name: "Reorder Second" }).boundingBox();
  const target = await model.boundingBox();
  await page.mouse.move(grip!.x + grip!.width / 2, grip!.y + grip!.height / 2);
  await page.mouse.down();
  await page.mouse.move(target!.x + 10, target!.y + 8, { steps: 8 });
  await page.mouse.up();
  await expect(page.locator(".admin-model-record").first()).toContainText("Second");
  expect(modelOrders).toEqual([{ kind: "direct", model_ids: [secondModel.id, directModel.id] }]);
  await access.click();
  await page.getByRole("heading", { name: "Models" }).click();
  await expect(page.getByRole("group", { name: "Available roles for Qwen 3.8" })).toHaveCount(0);

  await page.getByRole("button", { name: "Close administration" }).click();
  includeFreshSignup = true;
  await page.getByRole("button", { name: "Admin Panel" }).click();
  await expect(page.getByText("Fresh Signup")).toBeVisible();
  expect(adminUserLoads).toBe(2);
  await page.setViewportSize({ width: 360, height: 740 });
  await page.getByRole("tab", { name: /Models/u }).click();
  await page.getByRole("button", { name: "Model access for Qwen 3.8" }).click();
  const roleMenu = page.getByRole("group", { name: "Available roles for Qwen 3.8" });
  await expect(roleMenu).toBeVisible();
  const roleMenuBounds = await roleMenu.boundingBox();
  expect(roleMenuBounds!.x).toBeGreaterThanOrEqual(0);
  expect(roleMenuBounds!.x + roleMenuBounds!.width).toBeLessThanOrEqual(360);
  expect(roleMenuBounds!.y).toBeGreaterThanOrEqual(0);
  expect(roleMenuBounds!.y + roleMenuBounds!.height).toBeLessThanOrEqual(740);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(360);
  await page.keyboard.press("Escape");
  await expect(roleMenu).toHaveCount(0);
  await page.getByRole("button", { name: "Close administration" }).click();
});

test("hides direct models from basic users even if the catalog contains one", async ({ page }) => {
  await mockAudreyApi(
    page,
    undefined,
    [],
    browserPreferences(),
    browserUser(),
    browserModels(),
  );

  await page.goto("./");

  await page.getByRole("button", { name: "Audrey model", exact: true }).click();
  const picker = page.getByRole("dialog", { name: "Choose an Audrey model" });
  await expect(picker).toBeVisible();
  await expect(picker.getByRole("group", { name: "Direct models" })).toHaveCount(0);
  await expect(picker.getByRole("button", { name: "qwen3.8:latest", exact: true })).toHaveCount(0);
});

async function expectCompactModelTooltip(preview: Locator) {
  await expect(preview).toContainText("Local");
  await expect(preview).toContainText("Writing runnable code");
  await expect(preview).toContainText("* Main scores use different tests");
  await expect(preview.locator("dt")).toHaveText(["Reasoning", "Writing", "Coding", "Mathematics"]);
  await expect(preview.locator("dd")).toHaveText(["9.2", "0.0", "10.0", "9.5"]);
  await expect(preview).not.toContainText("Strong local structured answers");
  await expect(preview).not.toContainText(/2026|Samples|Tested|First text|tok\/s|Unrated|Knowledge|Tasks vary/u);
  const rows = await preview.locator("dd").evaluateAll((scores) => scores.map((score) => {
    const range = document.createRange();
    range.selectNodeContents(score);
    const number = range.getBoundingClientRect();
    const label = score.previousElementSibling!.getBoundingClientRect();
    return { top: label.top, bottom: label.bottom, left: label.left, right: number.right, valueY: number.y + number.height / 2 };
  }));
  for (const [index, row] of rows.entries()) {
    if (index) expect(row.top).toBeGreaterThanOrEqual(rows[index - 1].bottom);
    expect(row.left).toBeCloseTo(rows[0].left, 0);
    expect(row.right).toBeCloseTo(rows[0].right, 0);
    expect(Math.abs(row.valueY - (row.top + row.bottom) / 2)).toBeLessThan(2);
  }
  const bounds = (await preview.boundingBox())!;
  expect(bounds.width).toBeLessThanOrEqual(280);
  expect(bounds.height).toBeLessThanOrEqual(160);
  expect(bounds.x + bounds.width - rows[0].right).toBeLessThan(20);
  expect(await preview.evaluate((el) => el.scrollHeight <= el.clientHeight && el.scrollWidth <= el.clientWidth)).toBe(true);
  return bounds;
}

test("shows model details on hover or keyboard focus without changing selection", async ({ page }) => {
  await page.setViewportSize({ width: 1366, height: 768 });
  await mockAudreyApi(page);
  await page.goto("./");
  const trigger = page.getByRole("button", { name: "Audrey model", exact: true });
  await trigger.click();
  const picker = page.getByRole("dialog", { name: "Choose an Audrey model" });
  const choice = picker.getByRole("button", { name: "qwen3.8:latest", exact: true });
  const info = picker.getByRole("button", { name: "Scores for qwen3.8:latest" });
  const preview = picker.getByRole("tooltip");
  await expect(picker).toContainText("Scores out of 10");
  await expect(picker.locator(".model-choice-heading").first().locator("span")).toHaveText(["Reasoning", "Writing", "Coding"]);
  await expect(choice.locator("strong")).toHaveText("qwen3.8:latest*");
  await expect(choice).toHaveAccessibleDescription(/Main scores use different tests/u);
  await expect(choice.locator(".model-choice-score b")).toHaveText(["9.2", "0.0", "10.0"]);
  await expect(picker).not.toContainText("Mathematics");
  await expect(picker).not.toContainText("Writing runnable code");
  await expect(preview).toHaveCount(0);
  await info.hover();
  await expect(preview).toBeVisible({ timeout: 350 });
  await expectCompactModelTooltip(preview);
  await page.mouse.move(0, 0);
  await expect(preview).toHaveCount(0);
  await choice.hover();
  await expectInViewport(page, preview);
  const bounds = await expectCompactModelTooltip(preview);
  expect(bounds.x).toBeGreaterThanOrEqual(
    (await picker.boundingBox())!.x + (await picker.boundingBox())!.width,
  );
  await page.mouse.move(0, 0);
  await expect(preview).toHaveCount(0);
  await page.keyboard.press("End");
  await expect(choice).toBeFocused();
  await page.keyboard.press("Tab");
  await expect(info).toBeFocused();
  await expect(info).toHaveAccessibleDescription(/Mathematics/u);
  await expectInViewport(page, preview);
  await page.keyboard.press("Escape");
  await expect(preview).toHaveCount(0);
  await expect(info).toBeFocused();
  await expect(trigger).toHaveAttribute("data-value", "fast");
  await page.keyboard.press("ArrowUp");
  await expect(picker.getByRole("button", { name: "Video", exact: true })).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(trigger).toBeFocused();
});

test.describe("touch model scores", () => {
  test.use({ hasTouch: true, viewport: { width: 390, height: 740 } });
  test("tapping info toggles the tooltip and one tap on a model still selects it", async ({ page }) => {
    await mockAudreyApi(page);
    await page.goto("./");
    const trigger = page.getByRole("button", { name: "Audrey model", exact: true });
    await trigger.tap();
    const info = page.getByRole("button", { name: "Scores for qwen3.8:latest" });
    await expect(page.getByRole("button", { name: "qwen3.8:latest", exact: true }).getByText("*", { exact: true })).toBeVisible();
    await info.tap();
    const preview = page.getByRole("tooltip");
    await expectInViewport(page, preview);
    const bounds = await expectCompactModelTooltip(preview);
    expect(bounds.y + bounds.height).toBeLessThan((await info.boundingBox())!.y);
    await expect(trigger).toHaveAttribute("data-value", "fast");
    await info.tap();
    await expect(preview).toHaveCount(0);
    await page.getByRole("button", { name: "qwen3.8:latest", exact: true }).tap();
    await expect(trigger).toHaveAttribute("data-value", "direct/qwen3.8:latest");
  });
});

test("keeps a long direct model list ordered and readable on a small phone", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 640 });
  const models = browserModels();
  const direct = models.find((item) => item.kind === "direct")!;
  const recent = Array.from({ length: 39 }, (_, index) => ({
    ...direct,
    id: index ? `direct/model-${index}:cloud` : "direct/newly-pulled-model-with-a-long-tag:cloud",
    description: "Direct chat with no tools.",
    blurb: index ? "Python programming" : "Direct cloud chat",
    scorecard: undefined,
    strengths: index ? "Passed six Python checks." : "",
    capabilities: ["text", "tools"],
    presentation: "cloud",
    portrait_url: index === 0 ? "/api/model-portraits/missing" : index === 1 ? "/api/model-portraits/custom" : "",
  }));
  await mockAudreyApi(page, undefined, [], browserPreferences(), browserTester(), [
    ...models.filter((item) => item.kind === "workflow"), ...recent, direct,
  ]);
  await page.route("**/api/model-portraits/missing", (route) => route.fulfill({ status: 404 }));
  await page.route("**/api/model-portraits/custom", (route) => route.fulfill({
    contentType: "image/svg+xml",
    body: '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32"><circle cx="16" cy="16" r="16"/></svg>',
  }));
  await page.goto("./");
  const trigger = page.getByRole("button", { name: "Audrey model", exact: true });
  await trigger.click();
  const choices = page.getByRole("group", { name: "Direct models" }).locator("button[aria-pressed]");
  await expect(choices).toHaveCount(40);
  await expect(choices.first()).toHaveAccessibleName("newly-pulled-model-with-a-long-tag:cloud");
  await expect(choices.first()).toHaveAccessibleDescription(/Reasoning unrated.*Direct chat with no tools. Cloud · Text/u);
  await expect(choices.nth(1)).toHaveAccessibleDescription(/Passed six Python checks. Cloud · Text/u);
  await choices.first().scrollIntoViewIfNeeded();
  await expect(choices.first().locator("img")).toHaveAttribute("src", /cloudModel/u);
  const custom = choices.nth(1).locator("img");
  await expect.poll(() => custom.evaluate((image: HTMLImageElement) => image.naturalWidth)).toBe(32);
  await expect(choices.nth(1).locator(".model-choice-score b")).toHaveText(["—", "—", "—"]);
  await expect(choices.nth(1)).not.toContainText("Passed six Python checks.");
  await expectCompactModelRows(page);
  const list = page.locator(".model-picker-options");
  expect(await list.evaluate((el) => el.scrollHeight > el.clientHeight && el.scrollWidth <= el.clientWidth)).toBe(true);
  await page.keyboard.press("End");
  await expect(choices.last()).toBeInViewport();
  await choices.last().click();
  await expect(trigger).toHaveAttribute("data-value", direct.id);
  await trigger.click();
  await expect(choices.last()).toBeFocused();
  await expect(choices.last()).toBeInViewport();
});

async function expectCompactModelRows(page: Page) {
  const rows = page.locator(".model-picker-options .composer-choice-options button[aria-pressed]");
  const geometry = await rows.evaluateAll((buttons) => buttons.map((button) => ({
    row: button.getBoundingClientRect(),
    portrait: button.querySelector("img")!.getBoundingClientRect(),
    name: button.querySelector("strong")!.getBoundingClientRect(),
    scores: Array.from(button.querySelectorAll(".model-choice-score"), (score) => score.getBoundingClientRect()),
  })));
  expect(geometry.length).toBeGreaterThan(1);
  for (const [index, { row, portrait, name, scores }] of geometry.entries()) {
    if (index) expect(row.top).toBeGreaterThanOrEqual(geometry[index - 1].row.bottom);
    expect(portrait.width).toBeGreaterThanOrEqual(20);
    expect(portrait.right).toBeLessThan(name.left);
    expect(scores).toHaveLength(3);
    expect(name.right < scores[0].left || name.bottom < scores[0].top).toBe(true);
    for (const [column, score] of scores.entries()) {
      expect(score.left).toBeCloseTo(geometry[0].scores[column].left, 0);
      expect(score.right).toBeLessThanOrEqual(row.right);
    }
  }
}

test("restores a saved conversation on hard refresh without showing a landing page", async ({ page }) => {
  let conversationListReads = 0;
  let messageReads = 0;
  let releaseReloadList: () => void = () => undefined;
  let releaseReloadMessages: () => void = () => undefined;
  const reloadListGate = new Promise<void>((resolve) => {
    releaseReloadList = resolve;
  });
  const reloadMessagesGate = new Promise<void>((resolve) => {
    releaseReloadMessages = resolve;
  });

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/me/preferences") {
      await json(route, browserPreferences());
      return;
    }
    if (url.pathname === "/api/me") {
      await json(route, browserUser());
      return;
    }
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      conversationListReads += 1;
      if (conversationListReads === 2) await reloadListGate;
      await json(route, {
        items: [browserConversation("Hard refresh history")],
        next_cursor: null,
      });
      return;
    }
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}/messages`) {
      messageReads += 1;
      if (messageReads === 2) await reloadMessagesGate;
      await json(route, { items: canonicalBrowserTurn(), next_cursor: null });
      return;
    }
    if (url.pathname === "/api/models") {
      await json(route, { items: browserModels() });
      return;
    }
    if (url.pathname === "/api/projects") {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/skills") {
      await json(route, { enabled: true, status: "ready", items: browserSkills() });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./");
  await expect(page.getByRole("heading", { name: "Hard refresh history" })).toBeVisible();
  await expect(page.getByText("Canonical mode answer.")).toBeVisible();

  await page.reload({ waitUntil: "domcontentloaded" });
  await expect.poll(() => conversationListReads).toBe(2);
  const opening = page.getByRole("status", { name: "Opening conversation" });
  await expect(opening).toBeAttached();
  await expect(opening.locator("img, .audrey-loading-orbit, .audrey-loading-rim")).toHaveCount(0);
  await expect(page.getByText("What shall we work through?")).toHaveCount(0);

  releaseReloadList();
  const loading = page.getByRole("status", { name: "Loading conversation" });
  await expect(loading).toBeAttached();
  await expect(loading.locator("img, .audrey-loading-orbit, .audrey-loading-rim")).toHaveCount(0);

  releaseReloadMessages();
  await expect(page.getByRole("heading", { name: "Hard refresh history" })).toBeVisible();
  await expect(page.getByText("Canonical mode answer.")).toBeVisible();
});

test.describe("workspace URLs", () => {
  const date = "2026-12-17T12:00:00Z";
  const project = { id: "proj_station", name: "Station", instructions: "", created_at: date, updated_at: date };
  const first = browserConversation("First chat");
  const linked = { ...browserConversation("Station notes"), id: "con_station", project_id: project.id };
  const agents = ["Main engine", "Level design"].map((objective, index) => ({
    id: `agt_${index}`, objective, revision: 1, status: "completed", attempts: 1,
    created_at: date, updated_at: date, steps: [], result: `${objective} complete`, error: "",
  }));
  const watches = ["Releases", "Patch notes"].map((title, index) => ({
    id: `watch_${index}`, title, url: "https://example.com/", criterion: "New updates",
    schedule: { kind: "daily", time: "09:00", timezone: "UTC" }, enabled: false,
    revision: 1, next_run_at: null, active_run_id: null, latest_run: null, created_at: date, updated_at: date,
  }));

  test.beforeEach(async ({ context }) => {
    // New tabs must receive the same account data from their first request.
    await mockAudreyApi(context);
    const limits = { max_name_chars: 100, max_instructions_chars: 4000, max_files: 20 };
    await context.route("**/api/**", (route) => {
      if (route.request().method() !== "GET") return route.fallback();
      const path = new URL(route.request().url()).pathname;
      if (path === "/api/activity/unread") return json(route, { unread_count: 0 });
      if (path === "/api/conversations") return json(route, { items: [first, linked], next_cursor: null });
      if (path === `/api/conversations/${first.id}`) return json(route, first);
      if (path === `/api/conversations/${linked.id}`) return json(route, linked);
      if (path === `/api/conversations/${linked.id}/messages`) return json(route, { items: [], next_cursor: null });
      if (path === "/api/files") return json(route, browserFileListing([]));
      if (path === "/api/projects") return json(route, { items: [project], next_cursor: null, limits });
      if (path === `/api/projects/${project.id}`) return json(route, project);
      if (path === `/api/projects/${project.id}/conversations`) return json(route, { items: [linked], next_cursor: null });
      if (path === `/api/projects/${project.id}/files`) return json(route, { items: [], limits });
      if (path === `/api/projects/${project.id}/knowledge/text`) return json(route, { text: "", revision: "0".repeat(64), max_text_chars: 8000 });
      if (path === "/api/agents") return json(route, { items: agents });
      if (path.endsWith("/events")) return json(route, { items: [], has_more: false, truncated: false });
      if (path === "/api/watches") return json(route, { items: watches });
      if (path.endsWith("/runs")) return json(route, { items: [] });
      const detail = agents.find(({ id }) => path === `/api/agents/${id}`) ?? watches.find(({ id }) => path === `/api/watches/${id}`);
      return detail ? json(route, detail) : route.fallback();
    });
  });

  async function expectWorkspace(page: Page, path: string, heading: string) {
    await expect(page).toHaveURL(path);
    await expect(page.getByRole("heading", { name: heading, exact: true })).toBeVisible();
  }

  test("keeps a long current failure separate from scrollable repair history on laptop and mobile", async ({ page }) => {
    const testId = `test_acceptance.py::Counter.test_${"long_name_".repeat(24)}`;
    const counts = { tests_run: 9, failures: 1, errors: 0, skipped: 0 };
    const agent = { ...agents[0], status: "paused", coding_workspace: true, python_release: "counter.zip",
      test_result: { ...counts, current: true, revision: 3, preset: "python-unittest", status: "failed", tested_at: date,
        duration_ms: 500, exit_code: 1, output: "Private console", truncated: false, omitted_issues: 0,
        issues: [{ kind: "failure", test_id: testId, exception: "AssertionError", path: "counter.py", line: 1, message: "Private detail" }] },
    };
    const items = Array.from({ length: 7 }, (_, i) => ({
      seq: 7 - i, attempt: 1, stage: "research", kind: "tool", tool: "coding_workspace", state: "completed",
      created_at: date, finished_at: date, duration_ms: 500, input_tokens: null, output_tokens: null,
      workspace: i === 0 ? { revision: 3, action: "repair", outcome: "saved", check: "suite", ...counts } : undefined,
    }));
    await page.route("**/api/agents", (route) => json(route, { items: [agent] }));
    await page.route("**/api/agents/agt_0", (route) => json(route, agent));
    await page.route("**/api/agents/agt_0/events?**", (route) => json(route, { items, has_more: false, truncated: false }));
    await page.goto("/agents/agt_0");
    const activity = page.getByRole("region", { name: "Recent activity" });
    const list = activity.getByRole("list", { name: "Agent operations" });
    await expect(activity.getByTitle(testId)).toBeVisible();
    await expect(list).toContainText("Repair · Revision 3");
    await expect(list).toContainText("Python tests · 9 tests · 1 failure");
    await expect(list).not.toContainText(testId);
    await expect(activity).not.toContainText("Private");
    for (const viewport of [{ width: 1366, height: 768 }, { width: 390, height: 844 }]) {
      await page.setViewportSize(viewport);
      await expect(activity.getByTitle(testId)).toBeVisible();
      expect(await activity.evaluate((panel) => panel.scrollWidth <= panel.clientWidth)).toBe(true);
      expect(await list.evaluate((el) => el.scrollWidth <= el.clientWidth && el.clientHeight > 0 && el.scrollHeight > el.clientHeight)).toBe(true);
      await list.focus();
      await expect(list).toBeFocused();
    }
  });

  test("Ctrl-click opens the selected project in another tab and leaves the current chat intact", async ({ page, context }) => {
    await page.goto(`/projects/${project.id}`);
    await expectWorkspace(page, `/projects/${project.id}`, project.name);
    const navigation = page.getByRole("navigation", { name: "Workspaces" });
    await navigation.getByRole("link", { name: "Chat" }).click();
    await expectWorkspace(page, `/chat/${first.id}`, first.title);
    const chat = page.getByRole("textbox", { name: "Ask Audrey" });
    await chat.fill("Keep this draft in the original tab");
    const projects = navigation.getByRole("link", { name: "Projects" });
    await expect(projects).toHaveAttribute("href", `/projects/${project.id}`);
    const newTab = context.waitForEvent("page");
    await projects.click({ modifiers: ["ControlOrMeta"] });
    const other = await newTab;
    await expectWorkspace(other, `/projects/${project.id}`, project.name);
    await other.close();
    await expectWorkspace(page, `/chat/${first.id}`, first.title);
    await expect(chat).toHaveValue("Keep this draft in the original tab");
  });

  test("opens an exact linked conversation from a bookmarked project and restores both after reload", async ({ page }) => {
    await page.goto(`/projects/${project.id}`);
    await expectWorkspace(page, `/projects/${project.id}`, project.name);
    await page.getByRole("button", { name: /^Station notes/u }).click();
    await expectWorkspace(page, `/chat/${linked.id}`, linked.title);
    await page.reload();
    await expectWorkspace(page, `/chat/${linked.id}`, linked.title);
    await page.getByRole("button", { name: /^First chat/u }).click();
    await expectWorkspace(page, `/chat/${first.id}`, first.title);
    await page.goBack();
    await expectWorkspace(page, `/chat/${linked.id}`, linked.title);
    await page.goBack();
    await expectWorkspace(page, `/projects/${project.id}`, project.name);
    await page.goForward();
    await expectWorkspace(page, `/chat/${linked.id}`, linked.title);
  });

  test("keeps coding permissions accessible on laptop and phone while navigating the draft", async ({ page }) => {
    await page.setViewportSize({ width: 1280, height: 720 });
    await page.goto("/agents/new");
    await expectWorkspace(page, "/agents/new", "New agent");
    await page.getByRole("combobox", { name: "Project" }).selectOption(project.id);
    await page.getByRole("checkbox", { name: "Coding workspace" }).check();
    const start = page.getByRole("button", { name: "Start agent" });
    await expect(start).toBeInViewport({ ratio: 1 });
    await expect(start.locator('svg[aria-hidden="true"]')).toBeVisible();
    const mode = page.getByRole("combobox", { name: "Workspace mode" });
    const exports = page.getByRole("checkbox", { name: "Allow file exports" });
    await expect(exports).toBeChecked();
    await page.getByRole("checkbox", { name: "Verify Python ZIP" }).check();
    const repairs = page.getByRole("checkbox", { name: "Allow test setup repairs" });
    await expect(repairs).not.toBeChecked();
    await page.getByRole("checkbox", { name: "Ask before publishing" }).focus();
    await page.keyboard.press("Tab");
    await expect(repairs).toBeFocused();
    await page.keyboard.press("Space");
    await expect(repairs).toBeChecked();
    await expect(page.getByText(/Existing test modules are protected.*setUp.*start of a failing test method.*Assertions stay locked/)).toBeVisible();
    for (const width of [1280, 360]) {
      await page.setViewportSize({ width, height: 720 });
      await repairs.scrollIntoViewIfNeeded();
      await expect(repairs).toBeInViewport({ ratio: 1 });
      expect(await page.locator(".agents-draft-scroll").evaluate((element) => element.scrollWidth <= element.clientWidth)).toBe(true);
    }
    await mode.selectOption({ label: "Test only" });
    await expect(repairs).toHaveCount(0);
    await expect(exports).not.toBeChecked();
    await mode.focus();
    await page.keyboard.press("Tab");
    await expect(exports).toBeFocused();
    for (const width of [1280, 1024, 360]) {
      await page.setViewportSize({ width, height: 720 });
      if (width > 760) {
        const controls = await page.getByRole("button", { name: "New agent", exact: true }).boundingBox();
        const objective = await page.getByRole("textbox", { name: "Task objective" }).boundingBox();
        expect(controls!.x + controls!.width).toBeLessThan(objective!.x);
        await expect(start).toBeInViewport({ ratio: 1 });
      }
      await expect(mode).toHaveValue("Test only");
      await expect(exports).not.toBeChecked();
      await mode.scrollIntoViewIfNeeded();
      await expect(mode).toBeInViewport({ ratio: 1 });
      await expect(exports).toBeInViewport({ ratio: 1 });
      expect(await page.locator(".agents-draft-scroll").evaluate((element) => element.scrollWidth <= element.clientWidth)).toBe(true);
    }
    await mode.selectOption({ label: "Inspect only" });
    await exports.check();
    await expect(exports).toBeChecked();
  });

  test("keeps unsent chat and agent drafts across browser history without putting them in history state", async ({ page }) => {
    await page.goto(`/chat/${linked.id}`);
    await expectWorkspace(page, `/chat/${linked.id}`, linked.title);
    const chat = page.getByRole("textbox", { name: "Ask Audrey" });
    const objective = page.getByRole("textbox", { name: "Task objective" });
    const navigation = page.getByRole("navigation", { name: "Workspaces" });
    const agentsLink = navigation.getByRole("link", { name: "Agents" });
    const chatLink = navigation.getByRole("link", { name: "Chat" });
    await chat.fill("Unsent chat draft");
    await expect(agentsLink).toHaveAttribute("href", "/agents");
    await agentsLink.click();
    await expectWorkspace(page, "/agents/agt_0", agents[0].objective);
    await page.getByRole("button", { name: "New agent" }).click();
    await expectWorkspace(page, "/agents/new", "New agent");
    await objective.fill("Unsent task draft");
    await expect(chatLink).toHaveAttribute("href", `/chat/${linked.id}`);
    await chatLink.click();
    await expectWorkspace(page, `/chat/${linked.id}`, linked.title);
    await expect(chat).toHaveValue("Unsent chat draft");
    expect(await page.evaluate(() => JSON.stringify(history.state))).not.toContain("Unsent");
    await page.goBack();
    await expectWorkspace(page, "/agents/new", "New agent");
    await expect(objective).toHaveValue("Unsent task draft");
    expect(await page.evaluate(() => JSON.stringify(history.state))).not.toContain("Unsent");
    await page.goForward();
    await expect(chat).toHaveValue("Unsent chat draft");
  });

  test("fits watch details and schedule side by side on a laptop and stacks them on a phone", async ({ page }) => {
    await page.route("**/api/watches/preview", (route) => json(route, {
      occurrences: ["2026-12-18T09:00:00Z", "2026-12-19T09:00:00Z", "2026-12-20T09:00:00Z"],
    }));
    await page.setViewportSize({ width: 1280, height: 720 });
    await page.goto("/watches/new");
    const pane = page.getByRole("region", { name: "Selected watch" });
    const form = page.getByRole("form", { name: "Create watch" });
    const details = form.getByRole("group", { name: "Watch details" });
    const schedule = form.getByRole("group", { name: "Schedule" });
    await expect(schedule.getByText("Next three checks (UTC)")).toBeVisible();
    expect((await schedule.boundingBox())!.y).toBeCloseTo((await details.boundingBox())!.y, 0);
    await expect(form.getByRole("button", { name: "Create watch" })).toBeInViewport({ ratio: 1 });
    expect(await pane.evaluate((el) => el.scrollHeight <= el.clientHeight)).toBe(true);

    await page.setViewportSize({ width: 360, height: 720 });
    await details.getByRole("button", { name: "Add another page" }).click();
    await expect(details.getByRole("textbox", { name: "Additional page URL 2" })).toBeVisible();
    const box = (await details.boundingBox())!;
    expect((await schedule.boundingBox())!.y).toBeGreaterThanOrEqual(box.y + box.height);
    expect(await pane.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true);
  });

  test("restores exact agents and watches across tab changes, reload and browser history", async ({ page }) => {
    await page.goto("/agents/agt_1");
    await expectWorkspace(page, "/agents/agt_1", agents[1].objective);
    await page.getByRole("button", { name: "Watches" }).click();
    await expectWorkspace(page, "/watches/watch_0", watches[0].title);
    await page.getByRole("button", { name: "Open watch: Patch notes" }).click();
    await expectWorkspace(page, "/watches/watch_1", watches[1].title);
    await page.reload();
    await expectWorkspace(page, "/watches/watch_1", watches[1].title);
    await page.goBack();
    await expectWorkspace(page, "/watches/watch_0", watches[0].title);
    await page.goBack();
    await expectWorkspace(page, "/agents/agt_1", agents[1].objective);
    await page.goForward();
    await expectWorkspace(page, "/watches/watch_0", watches[0].title);
  });

  test("a missing mobile agent bookmark offers recovery without opening a different result", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto("/agents/removed");
    await expect(page).toHaveURL("/agents");
    await expect(page.getByRole("alert")).toHaveText("This agent is unavailable.");
    await expect(page.getByRole("heading", { name: "Result" })).toHaveCount(0);
    await page.getByRole("button", { name: "Agent controls" }).click();
    await page.getByRole("button", { name: "Open agent: Level design" }).click();
    await expectWorkspace(page, "/agents/agt_1", agents[1].objective);
    await expect(page.getByText(agents[1].result)).toBeVisible();
  });

  test("restores Files and Settings without losing the workspace underneath", async ({ page }) => {
    await page.goto(`/projects/${project.id}`);
    await expectWorkspace(page, `/projects/${project.id}`, project.name);
    await openFilesFromTopbar(page);
    const files = page.getByRole("dialog", { name: "Your files" });
    await expect(page).toHaveURL("/files");
    await expect(files).toBeVisible();
    await page.goBack();
    await expect(files).toBeHidden();
    await expectWorkspace(page, `/projects/${project.id}`, project.name);
    await page.goForward();
    await expect(files).toBeVisible();
    await page.getByRole("button", { name: "Close files" }).click();
    await expectWorkspace(page, `/projects/${project.id}`, project.name);
    await page.getByRole("button", { name: "Open account settings" }).click();
    await expect(page).toHaveURL("/settings");
    await page.reload();
    await expect(page.getByRole("dialog", { name: "Settings" })).toBeVisible();
    await page.getByRole("button", { name: "Close settings" }).click();
    await expectWorkspace(page, `/projects/${project.id}`, project.name);
  });
});

test("runs a native turn with typed stage, tool, and source activity", async ({ page }) => {
  let requestBody: Record<string, unknown> | null = null;
  await mockAudreyApi(page, async (route) => {
    requestBody = route.request().postDataJSON() as Record<string, unknown>;
    await route.fulfill({
      status: 200,
      contentType: "text/event-stream",
      body: aguiStream([
        { type: "RUN_STARTED", timestamp: 1, threadId: CONVERSATION_ID, runId: "run_browser" },
        { type: "TEXT_MESSAGE_START", timestamp: 2, messageId: "msg_browser" },
        { type: "STEP_STARTED", timestamp: 3, stepName: "researching" },
        {
          type: "CUSTOM",
          timestamp: 4,
          name: "audrey.stage.progress",
          value: { stage: "researching", delta: "Checking current sources" },
        },
        {
          type: "CUSTOM",
          timestamp: 5,
          name: "audrey.model.used",
          value: { model: "qwen-router:latest" },
        },
        {
          type: "CUSTOM",
          timestamp: 5,
          name: "audrey.model.used",
          value: { model: "qwen-worker:latest" },
        },
        {
          type: "CUSTOM",
          timestamp: 5,
          name: "audrey.model.used",
          value: { model: "qwen-worker:latest" },
        },
        {
          type: "CUSTOM",
          timestamp: 5,
          name: "audrey.source.observed",
          value: {
            sourceId: "source_1",
            title: "Official source",
            url: "https://example.org/report?private=discard#section",
          },
        },
        {
          type: "CUSTOM",
          timestamp: 5,
          name: "audrey.source.observed",
          value: {
            sourceId: "source_2",
            title: "Untrusted source",
            url: "javascript:alert(1)",
          },
        },
        {
          type: "CUSTOM",
          timestamp: 5,
          name: "audrey.source.observed",
          value: {
            sourceId: "source_1",
            title: "Official source",
            url: "https://example.org/report",
          },
        },
        {
          type: "TOOL_CALL_START",
          timestamp: 6,
          toolCallId: "tool_1",
          toolCallName: "web_search",
          parentMessageId: "msg_browser",
        },
        {
          type: "TOOL_CALL_ARGS",
          timestamp: 7,
          toolCallId: "tool_1",
          delta: JSON.stringify({ query: "Audrey native UI" }),
        },
        { type: "TOOL_CALL_END", timestamp: 8, toolCallId: "tool_1" },
        {
          type: "TOOL_CALL_RESULT",
          timestamp: 9,
          messageId: "tool_result_1",
          toolCallId: "tool_1",
          content: JSON.stringify({ results: 1 }),
        },
        { type: "STEP_FINISHED", timestamp: 10, stepName: "researching" },
        {
          type: "TEXT_MESSAGE_CONTENT",
          timestamp: 11,
          messageId: "msg_browser",
          delta: "Browser-native **answer** with `code`.\n\n- First\n- Second",
        },
        { type: "TEXT_MESSAGE_END", timestamp: 12, messageId: "msg_browser" },
        {
          type: "RUN_FINISHED",
          timestamp: 13,
          threadId: CONVERSATION_ID,
          runId: "run_browser",
          outcome: { type: "success" },
        },
      ]),
    });
  });

  await page.goto("./");
  await expect(page).toHaveTitle("Audrey by Builtryte");
  await expect.poll(
    () => page.evaluate(() => getComputedStyle(document.documentElement).colorScheme),
  ).toBe("dark");
  await expect.poll(
    () => page.evaluate(() => getComputedStyle(document.documentElement).backgroundColor),
  ).toBe("rgb(7, 16, 31)");
  const brandWordmark = page.locator(".brand-wordmark img");
  await expect(brandWordmark).toBeVisible();
  await expect(page.locator("#light-wordmark-on-dark feColorMatrix")).toHaveAttribute(
    "values",
    /0\.843.*0\.886.*0\.945/u,
  );
  await expect.poll(
    () => brandWordmark.evaluate((image) => (image as HTMLImageElement).naturalWidth),
  ).toBeGreaterThan(0);
  await expect(brandWordmark).toHaveAttribute("src", /builtryte-wordmark/u);
  const brandBox = await page.locator(".brand-wordmark").boundingBox();
  const sidebarBox = await page.locator(".sidebar").boundingBox();
  expect(brandBox).not.toBeNull();
  expect(sidebarBox).not.toBeNull();
  expect(Math.abs(
    (brandBox?.x ?? 0) + (brandBox?.width ?? 0) / 2
      - ((sidebarBox?.x ?? 0) + (sidebarBox?.width ?? 0) / 2),
  )).toBeLessThan(2);
  await expect(page.locator('link[rel="icon"]')).toHaveAttribute(
    "href",
    /builtryte-favicon/u,
  );
  await expect(page.getByRole("heading", { name: "Browser smoke" })).toBeVisible();
  const sidebar = page.getByRole("complementary", { name: "Conversations" });
  const newConversation = sidebar.getByRole("button", { name: "New conversation" });
  const filesButton = page.getByRole("button", { name: "Add files to My Files" });
  await expect(newConversation).toBeVisible();
  await expect(sidebar.getByText("Workspace", { exact: true })).toHaveCount(0);
  await expect(sidebar.getByText("Alice", { exact: true })).toHaveCount(0);
  await expect(filesButton).toBeVisible();
  await expect(sidebar.getByRole("button", { name: "My Files", exact: true })).toHaveCount(0);
  const newConversationBox = await newConversation.boundingBox();
  const primaryActionWidth = await sidebar.locator(".workspace-sidebar-header").evaluate((header) => {
    const style = getComputedStyle(header);
    return header.clientWidth - Number.parseFloat(style.paddingLeft) - Number.parseFloat(style.paddingRight);
  });
  const filesBox = await filesButton.boundingBox();
  const accountBox = await page.getByLabel("Signed in user").boundingBox();
  expect(newConversationBox).not.toBeNull();
  expect(primaryActionWidth).toBeGreaterThan(0);
  expect(filesBox).not.toBeNull();
  expect(accountBox).not.toBeNull();
  expect((newConversationBox?.width ?? 0) / primaryActionWidth).toBeGreaterThan(0.9);
  expect((accountBox?.x ?? 0) - ((filesBox?.x ?? 0) + (filesBox?.width ?? 0))).toBeGreaterThan(15);
  await expect(page.getByRole("group", { name: "File actions" }))
    .toHaveCSS("border-right-style", "solid");
  await expect(page.locator(".brand-product")).toHaveText("Audrey");
  const brandProductBox = await page.locator(".brand-product").boundingBox();
  const productTextBox = await page.locator(".brand-product").evaluate((element) => {
    const range = document.createRange();
    range.selectNodeContents(element);
    const rect = range.getBoundingClientRect();
    return { x: rect.x, y: rect.y, height: rect.height };
  });
  expect(brandProductBox).not.toBeNull();
  const dividerCenter = (brandProductBox?.x ?? 0) + 0.5;
  const logoClearance = dividerCenter - ((brandBox?.x ?? 0) + (brandBox?.width ?? 0));
  const productClearance = productTextBox.x - dividerCenter;
  expect(Math.abs(logoClearance - productClearance)).toBeLessThan(2);
  expect(Math.abs((brandProductBox?.x ?? 0) - ((sidebarBox?.x ?? 0) + (sidebarBox?.width ?? 0))))
    .toBeLessThan(2);
  await expect.poll(
    () => page.locator(".brand-product").evaluate(
      (element) => Number.parseFloat(getComputedStyle(element).fontSize),
    ),
  ).toBeGreaterThanOrEqual(16);
  await expect(page.getByRole("button", { name: "Audrey model", exact: true })).toHaveAttribute("data-value", "fast");
  await expect(page.getByLabel("Signed in user")).toContainText("Alice");
  await expect(page.getByRole("link", { name: "Log out" })).toHaveAttribute(
    "href",
    "/cdn-cgi/access/logout",
  );
  const portrait = page.locator(".composer-model-picker img");
  await expect(portrait).toBeVisible();
  const modelPicker = page.getByRole("button", { name: "Audrey model", exact: true });
  await expect(modelPicker).toHaveAttribute("data-value", "fast");
  await modelPicker.click();
  const modelPanel = page.getByRole("dialog", { name: "Choose an Audrey model" });
  const workflowOptions = modelPanel.getByRole("group", { name: "Audrey models" });
  const directOptions = modelPanel.getByRole("group", { name: "Direct models" });
  await expect(modelPanel.getByRole("group").first()).toHaveAttribute("aria-label", "Audrey models");
  await expect(workflowOptions.getByRole("button", { name: "Video", exact: true })).toBeVisible();
  const fastChoice = workflowOptions.getByRole("button", { name: "Fast", exact: true });
  await expect(fastChoice).toHaveAttribute("aria-pressed", "true");
  await expect(fastChoice.locator(".model-choice-score b")).toHaveText(["—", "—", "—"]);
  await expect(fastChoice.locator("img")).toHaveAttribute("src", (await portrait.getAttribute("src"))!);
  await expectCompactModelRows(page);
  expect((await fastChoice.boundingBox())!.height).toBeLessThanOrEqual(40);
  await expect(fastChoice).toHaveAccessibleDescription(/Quick, direct answers.*Text · Files · Tools/u);
  await expect(modelPicker).toHaveAttribute("data-value", "fast");
  const firstDirectModel = directOptions.getByRole("button", { name: "qwen3.8:latest", exact: true });
  await expect(firstDirectModel.locator(".model-choice-score b")).toHaveText(["9.2", "0.0", "10.0"]);
  await expect(firstDirectModel.locator("img")).toHaveAttribute("src", /localModel/u);
  await expect(firstDirectModel).toHaveAccessibleDescription(/Strong local structured answers.*Local · Text · Reasoning/u);
  await expect(firstDirectModel).toHaveAttribute("aria-pressed", "false");
  await fastChoice.press("End");
  await expect(firstDirectModel).toBeFocused();
  await expect(firstDirectModel).toBeInViewport();
  await firstDirectModel.press("Escape");
  await expect(modelPanel).toHaveCount(0);
  await chooseAudreyModel(page, "Research");
  await expect(portrait).toHaveAttribute("src", /audrey8/u);
  await chooseAudreyModel(page, "Video");
  await expect(portrait).toHaveAttribute("src", /audrey9/u);
  await expect.poll(() => portrait.evaluate((image) => (image as HTMLImageElement).naturalWidth)).toBeGreaterThan(0);
  await chooseAudreyModel(page, "Fast");
  await expect(portrait).toHaveAttribute("src", /audrey3/u);
  await expect.poll(() => portrait.evaluate((image) => (image as HTMLImageElement).naturalWidth)).toBeGreaterThan(0);
  await expect(page.getByText("Quick, direct answers for everyday questions and tasks.")).toBeVisible();
  await expect(page.locator(".model-picker-copy")).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "Ask Audrey", exact: true })).toHaveCount(0);
  await expect(page.getByText("The server will load this conversation's canonical history.")).toHaveCount(0);
  const portraitBox = await portrait.boundingBox();
  const pickerBox = await page.getByRole("button", { name: "Audrey model", exact: true }).boundingBox();
  const composerBox = await page.locator(".composer").boundingBox();
  const emptyDockBox = await page.locator(".composer-dock").boundingBox();
  const threadViewportBox = await page.locator(".thread-viewport").boundingBox();
  const viewport = page.viewportSize();
  expect(portraitBox).not.toBeNull();
  expect(pickerBox).not.toBeNull();
  expect(composerBox).not.toBeNull();
  expect(emptyDockBox).not.toBeNull();
  expect(threadViewportBox).not.toBeNull();
  expect(viewport).not.toBeNull();
  expect(portraitBox?.width ?? 0).toBeGreaterThanOrEqual(200);
  expect(pickerBox?.y ?? 0)
    .toBeGreaterThan((portraitBox?.y ?? 0) + (portraitBox?.height ?? 0));
  expect(composerBox?.width ?? Number.POSITIVE_INFINITY).toBeLessThanOrEqual(896);
  await page.mouse.move(0, 0);
  await expect.poll(
    () => portrait.evaluate((element) => Number.parseFloat(getComputedStyle(element).opacity)),
  ).toBe(0.8);
  const restingShadow = await portrait.evaluate((element) => getComputedStyle(element).boxShadow);
  await portrait.hover();
  await expect.poll(
    () => portrait.evaluate((element) => Number.parseFloat(getComputedStyle(element).opacity)),
  ).toBe(0.8);
  await expect.poll(() => portrait.evaluate((element) => getComputedStyle(element).boxShadow))
    .not.toBe(restingShadow);
  await expect(page.locator(".composer-model-picker")).toHaveCSS("isolation", "isolate");
  await expect(page.locator(".composer-control-rail")).toBeVisible();
  await expect(page.locator(".compact-model-picker")).toContainText("Model");
  const railControlBoxes = await page.locator(".composer-control-rail > *").evaluateAll(
    (controls) => controls.map((control) => {
      const box = control.getBoundingClientRect();
      return { x: box.x, y: box.y, width: box.width, height: box.height };
    }),
  );
  expect(railControlBoxes).toHaveLength(4);
  expect(Math.max(...railControlBoxes.map(({ width }) => width))
    - Math.min(...railControlBoxes.map(({ width }) => width))).toBeLessThan(2);
  expect(Math.max(...railControlBoxes.map(({ height }) => height))
    - Math.min(...railControlBoxes.map(({ height }) => height))).toBeLessThan(2);
  expect(Math.max(...railControlBoxes.map(({ y }) => y))
    - Math.min(...railControlBoxes.map(({ y }) => y))).toBeLessThan(2);
  expect((composerBox?.y ?? 0) + (composerBox?.height ?? 0)).toBeLessThanOrEqual(viewport?.height ?? 0);
  expect(Math.abs(
    (portraitBox?.x ?? 0) + (portraitBox?.width ?? 0) / 2
      - ((composerBox?.x ?? 0) + (composerBox?.width ?? 0) / 2),
  )).toBeLessThan(2);

  await expect.poll(
    () => page.locator(".model-description").evaluate((element) => Number.parseFloat(getComputedStyle(element).fontSize)),
  ).toBeGreaterThanOrEqual(14);
  await expect.poll(
    () => page.getByRole("button", { name: "Audrey model", exact: true }).evaluate((element) => Number.parseFloat(getComputedStyle(element).fontSize)),
  ).toBeGreaterThanOrEqual(14);
  await expect(page.getByRole("button", { name: "Send message" }).locator("svg")).toBeVisible();

  const composer = page.getByRole("textbox", { name: "Ask Audrey" });
  await composer.focus();
  await expect.poll(() => composer.evaluate((input) => getComputedStyle(input).outlineStyle)).toBe("none");
  await expect.poll(() => page.locator(".composer").evaluate((root) => getComputedStyle(root).boxShadow)).not.toBe("none");
  await composer.fill("Exercise the native browser path");
  await composer.press("Enter");

  const assistantMessage = page.locator(".message-assistant");
  await expect(assistantMessage.getByText("answer", { exact: true })).toHaveJSProperty("tagName", "STRONG");
  await expect(assistantMessage.getByText("code", { exact: true })).toHaveJSProperty("tagName", "CODE");
  await expect(assistantMessage.getByRole("listitem")).toHaveCount(2);
  await expect(assistantMessage).not.toContainText("**answer**");
  await expect(page.getByText("web_search · complete")).toBeHidden();
  await expect(page.locator(".tool-activity")).toHaveCount(0);
  const sourceSummary = assistantMessage.locator(".saved-sources summary");
  const modelSummary = page.locator(".saved-models summary");
  const toolSummary = page.locator(".saved-tools summary");
  await expect(sourceSummary).toBeVisible();
  await expect(modelSummary).toHaveText("2 models");
  await expect(toolSummary).toHaveText("1 tool call");
  const liveSourceSummaryBox = await sourceSummary.boundingBox();
  const liveModelSummaryBox = await modelSummary.boundingBox();
  const liveToolSummaryBox = await toolSummary.boundingBox();
  expect(liveSourceSummaryBox).not.toBeNull();
  expect(liveModelSummaryBox).not.toBeNull();
  expect(liveToolSummaryBox).not.toBeNull();
  expect(liveModelSummaryBox?.x ?? 0)
    .toBeGreaterThan((liveSourceSummaryBox?.x ?? 0) + (liveSourceSummaryBox?.width ?? 0));
  expect(liveToolSummaryBox?.x ?? 0)
    .toBeGreaterThan((liveModelSummaryBox?.x ?? 0) + (liveModelSummaryBox?.width ?? 0));
  expect(Math.abs((liveToolSummaryBox?.y ?? 0) - (liveSourceSummaryBox?.y ?? 0))).toBeLessThan(2);
  await sourceSummary.click();
  const sourceLink = page.getByRole("link", { name: "Official source" });
  await expect(sourceLink).toHaveAttribute("href", "https://example.org/report");
  await expect(sourceLink).toHaveAttribute("rel", "noreferrer noopener");
  await expect(page.getByText("Untrusted source", { exact: true })).toBeVisible();
  await expect(page.getByRole("link", { name: "Untrusted source" })).toHaveCount(0);
  await expect(page.locator(".saved-sources li")).toHaveCount(2);
  const sourcePanelBox = await page.locator(".saved-sources ul").boundingBox();
  const sourceSummaryBox = await sourceSummary.boundingBox();
  expect(sourcePanelBox).not.toBeNull();
  expect(sourceSummaryBox).not.toBeNull();
  expect(sourcePanelBox?.x ?? 0).toBeGreaterThanOrEqual((sourceSummaryBox?.x ?? 0) - 1);
  await page.getByRole("heading", { name: "Browser smoke" }).click();
  await expect(page.locator(".saved-sources")).not.toHaveAttribute("open", "");
  await sourceSummary.click();
  await modelSummary.click();
  await expect(page.locator(".saved-sources")).not.toHaveAttribute("open", "");
  await expect(page.locator(".saved-models")).toHaveAttribute("open", "");
  await expect(page.locator(".saved-models li")).toHaveCount(2);
  await expect(page.locator(".saved-models")).toContainText("qwen-router:latest1 call");
  await expect(page.locator(".saved-models")).toContainText("qwen-worker:latest2 calls");
  await toolSummary.click();
  await expect(page.locator(".saved-tools")).toHaveAttribute("open", "");
  await expect(page.locator(".saved-models")).not.toHaveAttribute("open", "");
  await expect(page.locator(".saved-tools li")).toContainText("web_search · complete");
  await page.getByRole("heading", { name: "Browser smoke" }).click();
  await expect(page.locator(".saved-tools")).not.toHaveAttribute("open", "");
  await expect(page.locator(".run-activity")).toHaveCount(0);
  await expect(page.locator(".composer-model-picker")).toHaveCount(0);
  await expect(page.locator(".composer .compact-model-picker")).toBeVisible();
  await expect(page.locator(".model-description")).toHaveCount(0);
  const populatedDockBox = await page.locator(".composer-dock").boundingBox();
  expect(populatedDockBox).not.toBeNull();
  expect((populatedDockBox?.y ?? 0) + (populatedDockBox?.height ?? 0))
    .toBeGreaterThanOrEqual((threadViewportBox?.y ?? 0) + (threadViewportBox?.height ?? 0) - 18);
  expect(populatedDockBox?.y ?? 0).toBeGreaterThan(emptyDockBox?.y ?? 0);
  expect(requestBody).toMatchObject({ threadId: CONVERSATION_ID });
  expect(requestBody?.messages).toHaveLength(1);

  const secrets = await page.evaluate(() => ({
    local: Object.keys(localStorage),
    session: Object.keys(sessionStorage),
  }));
  expect(secrets).toEqual({ local: [], session: [] });

  const accessibility = await new AxeBuilder({ page }).analyze();
  expect(accessibility.violations).toEqual([]);
});

test("unifies compact navigation in a left drawer with a symmetric header", async ({ page }) => {
  await mockAudreyApi(page, undefined, [], browserPreferences(), {
    ...browserUser(), role: "admin", groups: ["admins", "users"],
  });
  await page.goto("./");

  for (const width of [1100, 768, 390, 320]) {
    await page.setViewportSize({ width, height: 740 });
    const menu = page.locator("#app-mobile-menu-toggle");
    const brand = page.locator(".brand-wordmark");
    const newChat = page.getByRole("button", { name: "New chat", exact: true });
    const drawer = page.getByRole("dialog", { name: "Conversations" });
    await expect(page.locator(".sidebar")).toBeHidden();
    await expect(page.locator(".brand-product")).toBeHidden();
    for (const control of [menu, brand, newChat]) await expectInViewport(page, control);
    const menuBox = (await menu.boundingBox())!;
    const brandBox = (await brand.boundingBox())!;
    const newChatBox = (await newChat.boundingBox())!;
    expect(menuBox.x + menuBox.width).toBeLessThanOrEqual(brandBox.x);
    expect(brandBox.x + brandBox.width).toBeLessThanOrEqual(newChatBox.x);
    expect(Math.abs(brandBox.x + brandBox.width / 2 - width / 2)).toBeLessThan(2);
    expect(Math.abs(menuBox.width - newChatBox.width)).toBeLessThan(1);
    expect(Math.abs(menuBox.height - newChatBox.height)).toBeLessThan(1);

    await menu.click();
    await expect(menu).toHaveAttribute("aria-expanded", "true");
    await expectInViewport(page, drawer);
    const drawerBox = (await drawer.boundingBox())!;
    expect(drawerBox.x).toBe(0);
    await expectInViewport(page, drawer.getByText("Alice - My chats", { exact: true }));
    await expect(drawer.getByText("Search titles", { exact: true })).toHaveCount(0);
    await expect(drawer.getByText(/Swipe right to/u)).toHaveCount(0);
    await expect(drawer.getByRole("searchbox", { name: "Search titles" }))
      .toHaveAttribute("placeholder", "Search conversations");
    await expect(drawer.getByRole("button", { name: "Active", exact: true })).toBeVisible();
    await expect(drawer.getByRole("button", { name: "Archived", exact: true })).toBeVisible();
    await expect(drawer.getByRole("button", { name: "Open account settings" })).toHaveCount(0);
    const footer = drawer.locator(".sidebar-menu-footer");
    const projects = footer.getByRole("button", { name: "My projects", exact: true });
    const addProject = footer.getByRole("button", { name: "New project" });
    const files = footer.getByRole("button", { name: "My Files", exact: true });
    const admin = footer.getByRole("button", { name: "Admin Panel" });
    const logout = footer.getByRole("link", { name: "Log out" });
    for (const action of [projects, addProject, files, admin, logout]) await expectInViewport(page, action);
    await expect(files.locator("svg")).toBeVisible();
    const projectBox = (await projects.boundingBox())!;
    const addProjectBox = (await addProject.boundingBox())!;
    expect(projectBox.x + projectBox.width).toBeLessThanOrEqual(addProjectBox.x + 1);
    expect(addProjectBox.width).toBeLessThan(projectBox.width);
    let previousBottom = 0;
    await page.mouse.move(0, 0);
    const styleOf = (control: Locator) => control.evaluate((element) => {
      const style = getComputedStyle(element);
      return { color: style.color, background: style.backgroundColor, font: style.fontSize, weight: style.fontWeight, radius: style.borderRadius };
    });
    const footerAppearance = await styleOf(files);
    for (const action of [projects, files, admin, logout]) {
      const box = (await action.boundingBox())!;
      expect(box.height).toBeGreaterThanOrEqual(44);
      expect(box.y).toBeGreaterThanOrEqual(previousBottom);
      previousBottom = box.y + box.height;
      expect(await styleOf(action)).toEqual(footerAppearance);
    }
    const projectSection = footer.getByRole("region", { name: "My projects" });
    const borders = await projectSection.evaluate((element) => {
      const style = getComputedStyle(element);
      return [Number.parseFloat(style.borderTopWidth), Number.parseFloat(style.borderBottomWidth)];
    });
    expect(borders.every((border) => border > 0)).toBe(true);
    const footerBox = (await footer.boundingBox())!;
    expect(drawerBox.y + drawerBox.height - footerBox.y - footerBox.height).toBeLessThan(24);
    await expect(projects).toHaveAttribute("aria-expanded", "false");
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
    await page.keyboard.press("Escape");
    await expect(page.locator(".sidebar")).toBeHidden();
    await expect(menu).toBeFocused();
  }

  const menu = page.locator("#app-mobile-menu-toggle");
  await menu.click();
  await page.getByRole("button", { name: "Dismiss conversation history" }).click({ position: { x: 310, y: 300 } });
  await expect(menu).toHaveAttribute("aria-expanded", "false");
  await menu.click();
  await page.getByRole("dialog", { name: "Conversations" })
    .getByRole("button", { name: "My Files", exact: true }).focus();
  await page.setViewportSize({ width: 1280, height: 740 });
  await expect(menu).toBeHidden();
  const desktopFiles = page.getByRole("button", { name: "Add files to My Files" });
  await expect(desktopFiles).toBeVisible();
  await expect(page.getByRole("complementary", { name: "Conversations" })
    .getByRole("button", { name: "New conversation", exact: true })).toBeFocused();
  await desktopFiles.focus();
  await page.setViewportSize({ width: 390, height: 740 });
  await expect(menu).toBeFocused();
});

test("opens mobile history on demand and keeps chat and project navigation reachable", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 740 });
  await mockAudreyApi(page, undefined, canonicalBrowserTurn());
  const secondId = "con_mobile_second";
  const conversations = [
    browserConversation("Last chat"),
    { ...browserConversation("Second chat"), id: secondId },
    ...Array.from({ length: 24 }, (_, index) => ({
      ...browserConversation(`Earlier chat ${index + 1}`), id: `con_mobile_older_${index + 1}`,
    })),
  ];
  const project = {
    id: "proj_mobile", name: "Mobile project", instructions: "Use the selected project files.",
    created_at: "2026-10-09T00:00:00Z", updated_at: "2026-10-09T00:00:00Z",
  };
  const limits = { max_name_chars: 100, max_instructions_chars: 4000, max_files: 20 };
  let creations = 0;
  await page.route("**/api/conversations**", async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname === "/api/conversations" && route.request().method() === "GET") {
      const archived = url.searchParams.get("archived") === "true";
      const search = (url.searchParams.get("q") ?? "").toLocaleLowerCase();
      return json(route, {
        items: conversations.filter((conversation) => Boolean(conversation.archived_at) === archived
          && conversation.title.toLocaleLowerCase().includes(search)),
        next_cursor: null,
      });
    }
    if (url.pathname === "/api/conversations" && route.request().method() === "POST") {
      creations += 1;
      const conversation = {
        ...browserConversation(""), id: "con_mobile_new", last_message_at: null,
        default_mode: "auto", default_model_id: "auto",
      };
      return json(route, conversation, 201);
    }
    if (url.pathname.endsWith("/messages")) {
      return json(route, { items: url.pathname.includes(CONVERSATION_ID) ? canonicalBrowserTurn() : [], next_cursor: null });
    }
    if (url.pathname.endsWith("/empty") && route.request().method() === "DELETE") {
      return route.fulfill({ status: 204 });
    }
    return route.fallback();
  });
  await page.route("**/api/projects**", async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname === "/api/projects") return json(route, {
      items: [project, ...Array.from({ length: 24 }, (_, index) => ({
        ...project, id: `proj_mobile_older_${index + 1}`, name: `Earlier project ${index + 1}`,
      }))],
      next_cursor: null,
      limits,
    });
    if (url.pathname.endsWith("/conversations") || url.pathname.endsWith("/files")) {
      return json(route, { items: [], next_cursor: null, limits });
    }
    if (url.pathname.endsWith("/knowledge/text")) return json(route, { text: "", revision: "0".repeat(64), max_text_chars: 8000 });
    return json(route, project);
  });

  await page.goto("./");
  await expect(page.getByText("Canonical mode answer.")).toBeVisible();
  const historyToggle = page.locator("#app-mobile-menu-toggle");
  const drawer = page.getByRole("dialog", { name: "Conversations" });
  await expect(page.locator(".sidebar")).toBeHidden();
  await expect(historyToggle).toHaveAttribute("aria-expanded", "false");
  await expectInViewport(page, page.getByRole("button", { name: "New chat", exact: true }));

  await historyToggle.click();
  await expect(drawer).toBeVisible();
  await expect(drawer).toHaveAttribute("aria-modal", "true");
  await expectInViewport(page, drawer);
  await expect(drawer.getByRole("button", { name: "My projects", exact: true })).toHaveAttribute("aria-expanded", "false");
  await expect(drawer.getByRole("button", { name: "Mobile project", exact: true })).toHaveCount(0);
  await expect(drawer.getByRole("searchbox")).toBeVisible();
  await expect(drawer.getByRole("region", { name: "My projects" })).toBeVisible();
  await drawer.getByRole("button", { name: /^Earlier chat 24/u }).scrollIntoViewIfNeeded();
  await expect(drawer.getByRole("button", { name: /^Earlier chat 24/u })).toBeInViewport();
  await expectInViewport(page, drawer.getByText("Alice - My chats", { exact: true }));
  await expectInViewport(page, drawer.locator(".mobile-menu-footer").getByRole("link", { name: "Log out" }));
  await expect(drawer.getByRole("button", { name: "Admin Panel" })).toHaveCount(0);
  const search = drawer.getByRole("searchbox");
  await search.fill("Second");
  await expect(drawer.getByRole("button", { name: /^Earlier chat/u })).toHaveCount(0);
  await expect(drawer).toBeVisible();
  await expect(drawer.getByRole("button", { name: /^Second chat/u })).toBeVisible();
  await drawer.getByRole("button", { name: "Archived", exact: true }).click();
  await expect(drawer.getByRole("button", { name: /^Second chat/u })).toHaveCount(0);
  await expect(drawer).toBeVisible();
  await drawer.getByRole("button", { name: "Active", exact: true }).click();
  await expect(drawer.getByRole("button", { name: /^Second chat/u })).toBeVisible();
  await search.clear();
  await expect(drawer.getByRole("button", { name: /^Earlier chat 24/u })).toBeAttached();
  await expect(drawer).toBeVisible();
  await drawer.getByRole("button", { name: /^Second chat/u }).click();
  await expect(page.locator(".conversation-thread-slot:not([hidden]) .composer-model-picker img")).toBeVisible();
  await expect(page.locator(".sidebar")).toBeHidden();

  await historyToggle.click();
  await drawer.getByRole("button", { name: "My projects", exact: true }).click();
  const projectList = drawer.locator("#sidebar-projects");
  await expect.poll(() => projectList.evaluate((element) => element.scrollHeight > element.clientHeight)).toBe(true);
  await drawer.getByRole("button", { name: "Earlier project 24", exact: true }).scrollIntoViewIfNeeded();
  await expectInViewport(page, drawer.getByRole("button", { name: "Earlier project 24", exact: true }));
  await expectInViewport(page, drawer.getByText("Alice - My chats", { exact: true }));
  await expectInViewport(page, drawer.locator(".mobile-menu-footer").getByRole("button", { name: "My Files", exact: true }));
  await expectInViewport(page, drawer.locator(".mobile-menu-footer").getByRole("link", { name: "Log out" }));
  await drawer.getByRole("button", { name: "Mobile project", exact: true }).scrollIntoViewIfNeeded();
  await drawer.getByRole("button", { name: "Mobile project", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Mobile project", exact: true })).toBeVisible();
  await expect(page.locator(".sidebar")).toBeHidden();
  for (const action of ["Upload file", "Choose from My Files"]) {
    const button = page.getByRole("button", { name: action });
    await button.scrollIntoViewIfNeeded();
    await expectInViewport(page, button);
  }

  await page.getByRole("navigation", { name: "Workspaces" }).getByRole("link", { name: "Chat" }).click();
  await historyToggle.click();
  await drawer.getByRole("button", { name: "New project" }).click();
  await expect(page.locator(".sidebar")).toBeHidden();
  const editor = page.getByRole("dialog", { name: "New project" });
  await expectInViewport(page, editor);
  await editor.getByRole("button", { name: "Close new project" }).click();
  await expect(historyToggle).toBeFocused();

  await page.getByRole("button", { name: "New chat", exact: true }).click();
  await expect(page.locator(".sidebar")).toBeHidden();
  await expect(page.locator(".conversation-thread-slot:not([hidden]) .composer-model-picker img")).toBeVisible();
  await expect(page.getByRole("textbox", { name: "Ask Audrey" })).toBeFocused();
  await page.keyboard.type("Typing directly into a new mobile chat");
  await expect(page.getByRole("textbox", { name: "Ask Audrey" })).toHaveValue("Typing directly into a new mobile chat");
  await expectInViewport(page, page.getByRole("textbox", { name: "Ask Audrey" }));
  expect(creations).toBe(1);
  await historyToggle.click();
  await page.keyboard.press("Escape");
  await expect(page.locator(".sidebar")).toBeHidden();
  await expect(historyToggle).toBeFocused();
  await historyToggle.click();
  await page.getByRole("button", { name: "Dismiss conversation history" }).click({ position: { x: 380, y: 300 } });
  await expect(page.locator(".sidebar")).toBeHidden();

  await historyToggle.click();
  await page.setViewportSize({ width: 1280, height: 740 });
  const desktopSidebar = page.getByRole("complementary", { name: "Conversations" });
  await expect(desktopSidebar).toBeVisible();
  await expect(historyToggle).toBeHidden();
  await desktopSidebar.getByRole("button", { name: "New conversation", exact: true }).focus();
  await page.setViewportSize({ width: 390, height: 740 });
  await expect(page.locator(".sidebar")).toBeHidden();
  await expect(historyToggle).toBeFocused();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test("swipes any mobile chat to archive, restore, or confirm deletion without opening it", async ({ page, context }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await mockAudreyApi(page, undefined, canonicalBrowserTurn());
  const selected = { ...browserConversation("Selected chat"), project_id: null as string | null };
  let other = { ...browserConversation("Another chat"), id: "con_mobile_other" };
  const project = {
    id: "proj_mobile_controls", name: "Reference project", instructions: "",
    created_at: "2026-10-10T00:00:00Z", updated_at: "2026-10-10T00:00:00Z",
  };
  const patches: Array<{ id: string; patch: Record<string, unknown> }> = [];
  let archiveAttempts = 0;
  let deleted = false;
  let otherMessageReads = 0;
  await page.route("**/api/conversations**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      const archived = url.searchParams.get("archived") === "true";
      return json(route, {
        items: [selected, ...(deleted ? [] : [other])]
          .filter((item) => Boolean(item.archived_at) === archived),
        next_cursor: null,
      });
    }
    if (url.pathname.endsWith("/messages")) {
      if (url.pathname.includes(other.id)) otherMessageReads += 1;
      return json(route, {
        items: url.pathname.includes(CONVERSATION_ID) ? canonicalBrowserTurn() : [], next_cursor: null,
      });
    }
    const item = url.pathname.endsWith(`/${other.id}`) ? other : selected;
    if (url.pathname === `/api/conversations/${item.id}`) {
      if (request.method() === "PATCH") {
        const patch = request.postDataJSON() as { archived?: boolean; project_id?: string | null };
        patches.push({ id: item.id, patch });
        if (item.id === other.id) {
          if (patch.archived && ++archiveAttempts === 1) {
            return json(route, { detail: "Cannot archive this conversation right now." }, 409);
          }
          other = { ...other, archived_at: patch.archived ? "2026-10-10T00:01:00Z" : null };
          return json(route, other);
        }
        selected.project_id = patch.project_id === undefined ? selected.project_id : patch.project_id;
        return json(route, selected);
      }
      if (request.method() === "DELETE" && item.id === other.id) {
        deleted = true;
        return route.fulfill({ status: 204 });
      }
      return json(route, item);
    }
    return route.fallback();
  });
  await page.route("**/api/projects**", async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname === "/api/projects") return json(route, { items: [project], next_cursor: null });
    if (url.pathname.endsWith("/conversations")) {
      return json(route, { items: selected.project_id === project.id ? [selected] : [], next_cursor: null });
    }
    if (url.pathname.endsWith("/files")) return json(route, { items: [] });
    return json(route, project);
  });

  await page.goto("./");
  await expect(page.getByText("Canonical mode answer.")).toBeVisible();
  const projectControl = page.getByRole("button", { name: "Move conversation to project", exact: true });
  await expectInViewport(page, projectControl);
  await chooseConversationProject(page, project.name);
  await expect(projectControl).toHaveAttribute("data-value", project.id);
  await chooseConversationProject(page, "No project");
  await expect(projectControl).toHaveAttribute("data-value", "");

  const menu = page.locator("#app-mobile-menu-toggle");
  const drawer = page.getByRole("dialog", { name: "Conversations" });
  await menu.click();
  const row = drawer.locator(".swipe-conversation-row").filter({ hasText: "Another chat" });
  await expect(row).toBeVisible();
  await expect(drawer.getByRole("heading", { name: "Selected chat", exact: true })).toHaveCount(0);
  await expect(drawer.getByRole("button", { name: /Delete conversation/u })).toHaveCount(0);
  await expect(drawer.getByRole("button", { name: "Open account settings" })).toHaveCount(0);
  const touch = await context.newCDPSession(page);
  await touch.send("Emulation.setTouchEmulationEnabled", { enabled: true });
  const swipe = async (dx: number, dy = 0, release = true) => {
    const box = (await row.boundingBox())!;
    const start = { x: box.x + box.width / 2, y: box.y + box.height / 2 };
    await touch.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [start] });
    for (const progress of [0.4, 1]) {
      await touch.send("Input.dispatchTouchEvent", {
        type: "touchMove", touchPoints: [{ x: start.x + dx * progress, y: start.y + dy * progress }],
      });
    }
    if (release) await touch.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
  };

  await swipe(40);
  await swipe(15, 100);
  expect(patches.filter(({ id }) => id === other.id)).toEqual([]);
  expect(otherMessageReads).toBe(0);
  await expect(drawer).toBeVisible();

  await swipe(140, 0, false);
  expect(archiveAttempts).toBe(0);
  await touch.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
  await expect(drawer.getByRole("alert")).toContainText("Cannot archive this conversation right now.");
  expect(other.archived_at).toBeNull();
  await swipe(140);
  await expect.poll(() => other.archived_at).not.toBeNull();
  await expect(row).toHaveCount(0);
  await drawer.getByRole("button", { name: "Archived", exact: true }).click();
  await expect(row).toBeVisible();
  await swipe(140);
  await expect.poll(() => other.archived_at).toBeNull();
  await expect(row).toHaveCount(0);
  await drawer.getByRole("button", { name: "Active", exact: true }).click();
  await expect(row).toBeVisible();
  await expect(page.getByText("Canonical mode answer.")).toBeVisible();
  const readsAfterBrowsingViews = otherMessageReads;

  await swipe(-140);
  expect(deleted).toBe(false);
  const cancel = row.getByRole("button", { name: /Cancel/u });
  await expect(cancel).toBeVisible();
  await cancel.click();
  await expect(row.getByRole("button", { name: "Confirm delete conversation Another chat", exact: true })).toHaveCount(0);
  expect(deleted).toBe(false);
  await swipe(-140);
  await row.getByRole("button", { name: "Confirm delete conversation Another chat", exact: true }).click();
  await expect.poll(() => deleted).toBe(true);
  await expect(row).toHaveCount(0);
  await expect(drawer).toBeVisible();
  expect(otherMessageReads).toBe(readsAfterBrowsingViews);
  await touch.detach();
  await page.keyboard.press("Escape");
  await expect(page.getByText("Canonical mode answer.")).toBeVisible();
  await expect(projectControl).toHaveAttribute("data-value", "");
});

test("keeps message options visually consistent and usable across compact and desktop widths", async ({ page }) => {
  await mockAudreyApi(page, undefined, canonicalBrowserTurn());
  await page.route("**/api/files**", (route) => json(route, browserFileListing([])));
  await page.goto("./");
  await expect(page.getByText("Canonical mode answer.")).toBeVisible();

  for (const width of [320, 390, 768, 1100, 1280]) {
    await page.setViewportSize({ width, height: 740 });
    await page.getByText("Canonical mode answer.").click();
    await page.mouse.move(0, 0);
    const rail = page.locator(".composer-control-rail");
    const controls = rail.locator(".compact-model-picker, .composer-rail-control");
    await expect(controls).toHaveCount(4);
    const appearances = await controls.evaluateAll((elements) => elements.map((element) => {
      const outer = getComputedStyle(element);
      const value = getComputedStyle(element.querySelector("strong")!);
      const label = getComputedStyle(element.querySelector(".composer-control-label")!);
      return {
        height: element.getBoundingClientRect().height,
        background: outer.backgroundColor,
        border: outer.borderColor,
        radius: outer.borderRadius,
        valueColor: value.color,
        valueFont: value.fontSize,
        valueWeight: value.fontWeight,
        labelColor: label.color,
        labelFont: label.fontSize,
      };
    }));
    const reference = appearances[0];
    for (const appearance of appearances) {
      expect(appearance.height).toBeGreaterThanOrEqual(44);
      expect(Math.abs(appearance.height - reference.height)).toBeLessThan(1);
      expect({ ...appearance, height: 0 }).toEqual({ ...reference, height: 0 });
    }
    await page.keyboard.press("Tab");
    for (let index = 0; index < 4; index += 1) {
      await expectInViewport(page, controls.nth(index));
      const control = controls.nth(index);
      await control.focus();
      await expect(control).toBeFocused();
      await expect(control).not.toHaveCSS("box-shadow", "none");
      await expect(control.locator("strong")).toHaveCSS("box-shadow", "none");
    }
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);

    await page.getByRole("button", { name: "Audrey model", exact: true }).click();
    const modelPanel = page.getByRole("dialog", { name: "Choose an Audrey model" });
    await expectInViewport(page, modelPanel);
    await page.keyboard.press("Escape");
    await expect(page.getByRole("button", { name: "Audrey model", exact: true })).toBeFocused();
    await page.getByRole("button", { name: "Move conversation to project", exact: true }).click();
    await expectInViewport(page, page.getByRole("dialog", { name: "Choose a project" }));
    await rail.locator(".attach-button").click();
    await expect(page.getByRole("dialog", { name: "Choose a project" })).toHaveCount(0);
    await expectInViewport(page, page.getByRole("region", { name: "Choose attachments" }));
    await rail.locator(".skill-button").click();
    await expect(page.getByRole("region", { name: "Choose attachments" })).toHaveCount(0);
    const skillPicker = page.getByRole("dialog", { name: "Choose how Audrey uses tools" });
    await expectInViewport(page, skillPicker);
    await skillPicker.getByRole("button", { name: /Video analysis/u }).click();
    await expect(rail.locator(".skill-button")).toContainText("Video analysis");
    await expectInViewport(page, rail.locator(".skill-button"));
    await rail.locator(".skill-button").click();
    await skillPicker.getByRole("button", { name: /Automatic/u }).click();
    await expect(skillPicker).toHaveCount(0);
  }
});

test("gives desktop chat actions and aligned composer pickers comfortable controls with one focus ring", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await mockAudreyApi(page, undefined, canonicalBrowserTurn());
  await page.goto("./");
  await expect(page.getByText("Canonical mode answer.")).toBeVisible();
  for (const button of [
    page.getByRole("button", { name: "Archive", exact: true }),
    page.getByRole("button", { name: "Delete conversation", exact: true }),
  ]) {
    await expectInViewport(page, button);
    const box = (await button.boundingBox())!;
    expect(box.height).toBeGreaterThanOrEqual(44);
  }
  const model = page.locator(".compact-model-picker");
  const project = page.locator(".composer-project-picker");
  const modelBox = (await model.boundingBox())!;
  const projectBox = (await project.boundingBox())!;
  expect(modelBox.height).toBeGreaterThanOrEqual(60);
  expect(projectBox.height).toBeGreaterThanOrEqual(60);
  expect(Math.abs(modelBox.y - projectBox.y)).toBeLessThan(1);
  expect(Math.abs(modelBox.height - projectBox.height)).toBeLessThan(1);
  for (const control of [model, project]) {
    expect(await control.locator("strong").evaluate((value) => Number.parseFloat(getComputedStyle(value).fontSize)))
      .toBeGreaterThanOrEqual(15);
    expect(await control.locator(".composer-control-label").evaluate((label) => Number.parseFloat(getComputedStyle(label).fontSize)))
      .toBeGreaterThanOrEqual(10);
  }
  await page.keyboard.press("Tab");
  for (const control of [model, project]) {
    await control.focus();
    await expect(control).toBeFocused();
    await expect(control.locator("strong")).toHaveCSS("box-shadow", "none");
    await expect(control).not.toHaveCSS("box-shadow", "none");
  }
});

test("retains the chosen chat when another chat finishes a pending archive or deletion", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await mockAudreyApi(page, undefined, canonicalBrowserTurn());
  let conversations = [
    browserConversation("Archive candidate"),
    { ...browserConversation("Kept chat"), id: "con_kept" },
    { ...browserConversation("Delete candidate"), id: "con_pending_delete" },
  ];
  let archiveStarted = false;
  let deleteStarted = false;
  let releaseArchive = () => {};
  let releaseDelete = () => {};
  const archiveGate = new Promise<void>((resolve) => { releaseArchive = resolve; });
  const deleteGate = new Promise<void>((resolve) => { releaseDelete = resolve; });
  await page.route("**/api/conversations**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      return json(route, {
        items: conversations.filter((item) => Boolean(item.archived_at) === (url.searchParams.get("archived") === "true")),
        next_cursor: null,
      });
    }
    const id = url.pathname.split("/")[3];
    if (url.pathname.endsWith("/messages")) {
      const messages = canonicalBrowserTurn().map((message) => ({
        ...message,
        id: `${message.id}_${id}`,
        content: message.role === "assistant" && id === "con_kept" ? "Kept conversation answer." : message.content,
      }));
      return json(route, { items: messages, next_cursor: null });
    }
    const conversation = conversations.find((item) => item.id === id);
    if (!conversation) return route.fallback();
    if (id === CONVERSATION_ID && request.method() === "PATCH") {
      archiveStarted = true;
      await archiveGate;
      conversations = conversations.map((item) => item.id === id ? { ...item, archived_at: "2026-10-10T00:01:00Z" } : item);
      return json(route, conversations.find((item) => item.id === id));
    }
    if (id === "con_pending_delete" && request.method() === "DELETE") {
      deleteStarted = true;
      await deleteGate;
      conversations = conversations.filter((item) => item.id !== id);
      return route.fulfill({ status: 204 });
    }
    return json(route, conversation);
  });

  await page.goto("./");
  const history = page.getByRole("navigation", { name: "Conversation history" });
  await expect(page.getByRole("heading", { name: "Archive candidate", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Archive", exact: true }).click();
  await expect.poll(() => archiveStarted).toBe(true);
  const kept = history.getByRole("button", { name: /^Kept chat/u });
  await kept.click();
  await expect(page.getByText("Kept conversation answer.")).toBeVisible();
  await page.getByRole("textbox", { name: "Ask Audrey" }).fill("Keep this draft after archive");
  releaseArchive();
  await expect(history.getByRole("button", { name: /^Archive candidate/u })).toHaveCount(0);
  await expect(kept).toHaveAttribute("aria-current", "page");
  await expect(page.getByRole("textbox", { name: "Ask Audrey" })).toHaveValue("Keep this draft after archive");

  await history.getByRole("button", { name: /^Delete candidate/u }).click();
  await expect(page.getByRole("heading", { name: "Delete candidate", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Delete conversation", exact: true }).click();
  await page.getByRole("button", { name: "Confirm delete conversation", exact: true }).click();
  await expect.poll(() => deleteStarted).toBe(true);
  await kept.click();
  await expect(page.getByText("Kept conversation answer.")).toBeVisible();
  await page.getByRole("textbox", { name: "Ask Audrey" }).fill("Keep this draft after deletion");
  releaseDelete();
  await expect(history.getByRole("button", { name: /^Delete candidate/u })).toHaveCount(0);
  await expect(kept).toHaveAttribute("aria-current", "page");
  await expect(page.getByRole("heading", { name: "Kept chat", exact: true })).toBeVisible();
  await expect(page.getByRole("textbox", { name: "Ask Audrey" })).toHaveValue("Keep this draft after deletion");
});

test("keeps mobile files and a scrolling chat accessible through the streamlined drawer", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 740 });
  await mockAudreyApi(page, undefined, scrollingBrowserHistory());
  await page.route("**/api/files**", (route) => json(route, browserFileListing(
    Array.from({ length: 20 }, (_, index) => browserFile(`file_mobile_${index}`, `mobile-report-${index}.txt`, 100)),
  )));
  await page.goto("./");
  await expect(page.locator("html")).toHaveCSS("overscroll-behavior-y", "none");
  await expect(page.locator("body")).toHaveCSS("overscroll-behavior-y", "none");
  const menu = page.getByRole("button", { name: "Menu", exact: true });
  await menu.click();
  const drawer = page.getByRole("dialog", { name: "Conversations" });
  await expect(drawer.getByRole("button", { name: "Open account settings" })).toHaveCount(0);
  await expect(drawer.getByText("Alice - My chats", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "My Files", exact: true }).click();
  const files = page.getByRole("dialog", { name: "Your files" });
  await expectInViewport(page, files);
  await files.getByText("mobile-report-19.txt", { exact: true }).scrollIntoViewIfNeeded();
  await expect(files.getByText("mobile-report-19.txt", { exact: true })).toBeInViewport();
  await files.getByRole("button", { name: "Close files" }).click();

  const viewport = page.locator(".thread-viewport");
  const dock = page.locator(".composer-dock");
  const jump = page.getByRole("button", { name: "Scroll to latest message" });
  await expect.poll(() => viewport.evaluate((element) => element.scrollHeight > element.clientHeight + 100)).toBe(true);
  const dockAtLatest = await dock.boundingBox();
  await expectInViewport(page, dock);
  await viewport.evaluate((element) => element.scrollTo({ top: 0 }));
  await expect(jump).toBeVisible();
  const dockWhileReading = await dock.boundingBox();
  expect(Math.abs(dockWhileReading!.y - dockAtLatest!.y)).toBeLessThan(2);
  await jump.click();
  await expect(jump).toBeHidden();
  await expect.poll(() => viewport.evaluate((element) => element.scrollTop + element.clientHeight >= element.scrollHeight - 2)).toBe(true);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(390);
});

test("refreshes mobile chat only after releasing a deliberate pull", async ({ page, context }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  let identityReads = 0;
  page.on("request", (request) => {
    if (new URL(request.url()).pathname === "/api/me") identityReads += 1;
  });
  await mockAudreyApi(page, undefined, []);
  await page.goto("./");
  const viewport = page.locator(".conversation-thread-slot:not([hidden]) .thread-viewport");
  await expect(viewport).toBeVisible();
  const initialReads = identityReads;
  const touch = await context.newCDPSession(page);
  await touch.send("Emulation.setTouchEmulationEnabled", { enabled: true });
  const bounds = (await viewport.boundingBox())!;
  const start = { x: bounds.x + bounds.width - 18, y: bounds.y + 24 };

  await touch.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [start] });
  await touch.send("Input.dispatchTouchEvent", {
    type: "touchMove", touchPoints: [{ x: start.x, y: start.y + 60 }],
  });
  await expect(page.locator(".pull-to-refresh")).toHaveText("Pull to refresh");
  await touch.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
  await expect(page.locator(".pull-to-refresh")).toBeHidden();
  expect(identityReads).toBe(initialReads);

  await touch.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [start] });
  await touch.send("Input.dispatchTouchEvent", {
    type: "touchMove", touchPoints: [{ x: start.x, y: start.y + 140 }],
  });
  await expect(page.locator(".pull-to-refresh")).toHaveText("Release to refresh");
  expect(identityReads).toBe(initialReads);
  await touch.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });

  await expect.poll(() => identityReads).toBe(initialReads + 1);
  await expect(page.locator(".composer-input")).toBeVisible();
  await expect(page.locator(".pull-to-refresh")).toBeHidden();
  await touch.detach();
});

test("preserves mobile scrolling and composer gestures without refreshing", async ({ page, context }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  let identityReads = 0;
  page.on("request", (request) => {
    if (new URL(request.url()).pathname === "/api/me") identityReads += 1;
  });
  await mockAudreyApi(page, undefined, scrollingBrowserHistory());
  await page.goto("./");
  const viewport = page.locator(".conversation-thread-slot:not([hidden]) .thread-viewport");
  await expect(viewport).toBeVisible();
  await expect.poll(() => viewport.evaluate((element) => element.scrollHeight > element.clientHeight + 100))
    .toBe(true);
  const initialReads = identityReads;
  const touch = await context.newCDPSession(page);
  await touch.send("Emulation.setTouchEmulationEnabled", { enabled: true });
  const bounds = (await viewport.boundingBox())!;
  const start = { x: bounds.x + bounds.width - 18, y: bounds.y + 30 };
  const drag = async (x: number, y: number, dx: number, dy: number) => {
    await touch.send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x, y }] });
    await touch.send("Input.dispatchTouchEvent", {
      type: "touchMove", touchPoints: [{ x: x + dx, y: y + dy }],
    });
    await touch.send("Input.dispatchTouchEvent", { type: "touchEnd", touchPoints: [] });
    await expect(page.locator(".pull-to-refresh")).toBeHidden();
    expect(identityReads).toBe(initialReads);
  };

  await viewport.evaluate((element) => element.scrollTo({ top: 100 }));
  await expect.poll(() => viewport.evaluate((element) => element.scrollTop)).toBeGreaterThan(0);
  await drag(start.x, start.y, 0, 140);

  await viewport.evaluate((element) => element.scrollTo({ top: 0 }));
  await expect.poll(() => viewport.evaluate((element) => element.scrollTop)).toBe(0);
  await drag(start.x, start.y, -150, 100);
  await drag(start.x, start.y + 150, 0, -120);

  await viewport.evaluate((element) => element.scrollTo({ top: 0 }));
  const input = page.locator(".composer-input");
  await input.fill("Keep this unsent message");
  const inputBounds = (await input.boundingBox())!;
  await drag(inputBounds.x + 20, inputBounds.y + 10, 0, 140);
  await expect(input).toHaveValue("Keep this unsent message");
  expect(identityReads).toBe(initialReads);
  await touch.detach();
});

test("keeps saved answer images and citations inside a mobile message", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.route("**/answer-diagram.svg", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "image/svg+xml",
      body: '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="600"></svg>',
    });
  });
  const messages = canonicalBrowserTurn().map((message) => message.role === "assistant"
    ? {
        ...message,
        content: "See [the reference](https://example.org/reference).\n\n![Wide diagram](/answer-diagram.svg)",
      }
    : message);
  await mockAudreyApi(page, undefined, messages);

  await page.goto("./");
  const menu = page.getByRole("button", { name: "Menu", exact: true });
  await menu.click();
  const mobileFiles = page.getByRole("button", { name: "My Files", exact: true });
  await expect(mobileFiles).toBeVisible();
  const mobileFilesBox = await mobileFiles.boundingBox();
  expect(mobileFilesBox).not.toBeNull();
  expect((mobileFilesBox?.x ?? -1)).toBeGreaterThanOrEqual(0);
  expect((mobileFilesBox?.x ?? 0) + (mobileFilesBox?.width ?? 0)).toBeLessThanOrEqual(390);
  await page.keyboard.press("Escape");
  await expect(menu).toHaveAttribute("aria-expanded", "false");
  const image = page.getByRole("img", { name: "Wide diagram" });
  await expect(image).toBeVisible();
  await expect.poll(() => image.evaluate((element) => (element as HTMLImageElement).naturalWidth))
    .toBe(1200);
  const message = page.locator(".message-assistant .markdown-content");
  const imageBox = await image.boundingBox();
  const messageBox = await message.boundingBox();
  expect(imageBox).not.toBeNull();
  expect(messageBox).not.toBeNull();
  expect((imageBox?.width ?? 0)).toBeLessThanOrEqual((messageBox?.width ?? 0) + 1);
  await expect(page.getByRole("link", { name: "the reference" }))
    .toHaveAttribute("href", "https://example.org/reference");

  await page.reload();
  await expect(page.getByRole("img", { name: "Wide diagram" })).toBeVisible();
  await expect(page.getByRole("link", { name: "the reference" })).toBeVisible();
});

test("hides the run summary when the saved presentation preference is off", async ({ page }) => {
  await mockAudreyApi(
    page,
    async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        body: aguiStream([
          { type: "RUN_STARTED", timestamp: 1, threadId: CONVERSATION_ID, runId: "run_quiet" },
          { type: "TEXT_MESSAGE_START", timestamp: 2, messageId: "msg_quiet" },
          { type: "STEP_STARTED", timestamp: 3, stepName: "thinking" },
          {
            type: "CUSTOM",
            timestamp: 4,
            name: "audrey.stage.progress",
            value: { stage: "thinking", delta: "Working quietly" },
          },
          { type: "STEP_FINISHED", timestamp: 5, stepName: "thinking" },
          {
            type: "TEXT_MESSAGE_CONTENT",
            timestamp: 6,
            messageId: "msg_quiet",
            delta: "Quiet preference answer.",
          },
          { type: "TEXT_MESSAGE_END", timestamp: 7, messageId: "msg_quiet" },
          {
            type: "RUN_FINISHED",
            timestamp: 8,
            threadId: CONVERSATION_ID,
            runId: "run_quiet",
            outcome: { type: "success" },
          },
        ]),
      });
    },
    [],
    browserPreferences({ show_progress: false }),
  );

  await page.goto("./");
  const composer = page.getByRole("textbox", { name: "Ask Audrey" });
  await composer.fill("Use quiet progress");
  await composer.press("Enter");

  await expect(page.getByText("Quiet preference answer.")).toBeVisible();
  await expect(page.locator(".run-activity")).toHaveCount(0);
  await expect(page.getByText("Working quietly")).toHaveCount(0);
});

async function mockDeferredConversationTitle(page: Page) {
  let created = false;
  let creates = 0;
  let answered = false;
  let titleReady = false;
  let manuallyRenamed = false;
  let createBody: unknown = null;
  let runReads = 0;
  let startedTitleGate: Promise<void> | null = null;
  let releaseStartedTitle: (() => void) | null = null;
  const prompt = "Plan a weekend hiking trip with a packing list";
  const summaryTitle = "Weekend Hiking Trip Planning";
  let conversation = {
    ...browserConversation(""),
    last_message_at: null as string | null,
    default_mode: "auto" as const,
    default_model_id: "auto",
  };

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/me/preferences") return json(route, browserPreferences());
    if (url.pathname === "/api/me") return json(route, browserUser());
    if (url.pathname === "/api/models") return json(route, { items: browserModels() });
    if (url.pathname === "/api/skills") return json(route, { enabled: true, status: "ready", items: browserSkills() });
    if (url.pathname === "/api/projects") return json(route, { items: [], next_cursor: null });
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      return json(route, { items: created ? [conversation] : [], next_cursor: null });
    }
    if (url.pathname === "/api/conversations" && request.method() === "POST") {
      creates += 1;
      if (creates > 1) {
        return json(route, { ...conversation, id: "con_title_next", title: "", last_message_at: null });
      }
      createBody = request.postDataJSON();
      created = true;
      return json(route, conversation);
    }
    if (url.pathname === "/api/conversations/con_title_next/messages") {
      return json(route, { items: [], next_cursor: null });
    }
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}/messages`) {
      return json(route, { items: answered ? [
        {
          id: "msg_title_user", run_id: "run_automatic_title", sequence: 1,
          role: "user", status: "completed", content: prompt, attachments: [],
          created_at: "2026-10-12T00:00:00Z", updated_at: "2026-10-12T00:00:00Z",
        },
        {
          id: "msg_title", run_id: "run_automatic_title", sequence: 2,
          role: "assistant", status: "completed", content: "Here is the hiking plan.",
          attachments: [], created_at: "2026-10-12T00:00:01Z", updated_at: "2026-10-12T00:00:01Z",
        },
      ] : [], next_cursor: null });
    }
    if (url.pathname === "/api/runs/run_automatic_title" && request.method() === "GET") {
      runReads += 1;
      return json(route, {
        id: "run_automatic_title", conversation_id: CONVERSATION_ID,
        status: "succeeded", title_pending: !titleReady,
      });
    }
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}`) {
      if (request.method() === "PATCH") {
        manuallyRenamed = true;
        conversation = { ...conversation, title: request.postDataJSON().title };
      }
      const snapshot = conversation;
      if (request.method() === "GET" && answered && !titleReady && startedTitleGate) {
        await startedTitleGate;
      }
      return json(route, snapshot);
    }
    if (url.pathname === "/api/agent") {
      conversation = { ...conversation, title: prompt, last_message_at: "2026-10-12T00:00:00Z" };
      answered = true;
      return route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        body: aguiStream([
          { type: "RUN_STARTED", timestamp: 1, threadId: CONVERSATION_ID, runId: "run_automatic_title" },
          { type: "TEXT_MESSAGE_START", timestamp: 2, messageId: "msg_title" },
          { type: "TEXT_MESSAGE_CONTENT", timestamp: 3, messageId: "msg_title", delta: "Here is the hiking plan." },
          { type: "TEXT_MESSAGE_END", timestamp: 4, messageId: "msg_title" },
          {
            type: "RUN_FINISHED", timestamp: 5, threadId: CONVERSATION_ID,
            runId: "run_automatic_title", outcome: { type: "success" },
          },
        ]),
      });
    }
    await route.abort("failed");
  });
  return {
    prompt, summaryTitle,
    createBody: () => createBody,
    runReads: () => runReads,
    holdStartedTitle: () => {
      startedTitleGate = new Promise<void>((resolve) => { releaseStartedTitle = resolve; });
    },
    releaseStartedTitle: () => releaseStartedTitle?.(),
    finishTitle: () => {
      titleReady = true;
      if (!manuallyRenamed) conversation = { ...conversation, title: summaryTitle };
    },
  };
}

test("summarizes a new conversation from its first prompt after its answer appears", async ({ page }) => {
  const title = await mockDeferredConversationTitle(page);
  await page.goto("./");
  await expect(page.getByRole("heading", { name: "New conversation" })).toBeVisible();
  await expect(page.locator(".composer-model-picker img")).toBeVisible();
  await page.getByRole("textbox", { name: "Ask Audrey" }).fill(title.prompt);
  await page.getByRole("textbox", { name: "Ask Audrey" }).press("Enter");

  await expect(page.getByText("Here is the hiking plan.")).toBeVisible();
  await expect(page.getByRole("heading", { name: title.prompt })).toBeVisible();
  await expect(page.getByRole("heading", { name: title.summaryTitle })).toHaveCount(0);
  await expect.poll(title.runReads).toBeGreaterThan(0);
  title.finishTitle();
  await expect(page.getByRole("heading", { name: title.summaryTitle })).toBeVisible();
  await expect(
    page.getByRole("navigation", { name: "Conversation history" }).getByText(title.summaryTitle),
  ).toBeVisible();
  expect(title.createBody()).toEqual({ model_id: "auto" });
});

test("does not replace a finished generated title with a stale run-start read", async ({ page }) => {
  const title = await mockDeferredConversationTitle(page);
  title.holdStartedTitle();
  await page.goto("./");
  await page.getByRole("textbox", { name: "Ask Audrey" }).fill(title.prompt);
  await page.getByRole("textbox", { name: "Ask Audrey" }).press("Enter");
  await expect(page.getByText("Here is the hiking plan.")).toBeVisible();
  await expect.poll(title.runReads).toBeGreaterThan(0);
  title.finishTitle();
  await expect(page.getByRole("heading", { name: title.summaryTitle })).toBeVisible();
  const staleResponse = page.waitForResponse((response) =>
    new URL(response.url()).pathname === `/api/conversations/${CONVERSATION_ID}`);
  title.releaseStartedTitle();
  await staleResponse;
  await page.evaluate(() => new Promise<void>((resolve) => {
    requestAnimationFrame(() => requestAnimationFrame(() => resolve()));
  }));
  await expect(page.getByRole("heading", { name: title.summaryTitle })).toBeVisible();
  await expect(page.getByRole("heading", { name: title.prompt })).toHaveCount(0);
});

test("recovers a pending first-turn title after a hard refresh without delaying the answer", async ({ page }) => {
  const title = await mockDeferredConversationTitle(page);
  await page.goto("./");
  await page.getByRole("textbox", { name: "Ask Audrey" }).fill(title.prompt);
  await page.getByRole("textbox", { name: "Ask Audrey" }).press("Enter");
  await expect(page.getByText("Here is the hiking plan.")).toBeVisible();
  const readsBeforeReload = title.runReads();
  await page.reload();
  await expect(page.getByText("Here is the hiking plan.")).toBeVisible();
  await expect(page.getByRole("heading", { name: title.prompt })).toBeVisible();
  await expect.poll(title.runReads).toBeGreaterThan(readsBeforeReload);
  title.finishTitle();
  await expect(page.getByRole("heading", { name: title.summaryTitle })).toBeVisible();
});

test("preserves an in-progress manual rename while the generated title finishes", async ({ page }) => {
  await page.clock.install();
  const title = await mockDeferredConversationTitle(page);
  await page.goto("./");
  await page.getByRole("textbox", { name: "Ask Audrey" }).fill(title.prompt);
  await page.getByRole("textbox", { name: "Ask Audrey" }).press("Enter");
  await expect(page.getByText("Here is the hiking plan.")).toBeVisible();
  await expect.poll(title.runReads).toBeGreaterThan(0);
  await page.getByRole("button", { name: "Rename conversation" }).click();
  const draft = page.getByRole("textbox", { name: "Conversation title" });
  await draft.fill("My own hiking title");
  const readsWhileEditing = title.runReads();
  title.finishTitle();
  await page.clock.fastForward(5000);
  expect(title.runReads()).toBe(readsWhileEditing);
  await expect(draft).toHaveValue("My own hiking title");
  await page.getByRole("button", { name: "Save", exact: true }).click();
  await expect(page.getByRole("heading", { name: "My own hiking title" })).toBeVisible();
  await expect.poll(title.runReads).toBeGreaterThan(readsWhileEditing);
  await expect(page.getByRole("heading", { name: title.summaryTitle })).toHaveCount(0);
});

test("stops generated-title checks when navigating away and resumes when returning", async ({ page }) => {
  await page.clock.install();
  const title = await mockDeferredConversationTitle(page);
  await page.goto("./");
  await page.getByRole("textbox", { name: "Ask Audrey" }).fill(title.prompt);
  await page.getByRole("textbox", { name: "Ask Audrey" }).press("Enter");
  await expect(page.getByText("Here is the hiking plan.")).toBeVisible();
  await expect.poll(title.runReads).toBeGreaterThan(0);
  await page.getByRole("button", { name: "New conversation", exact: true }).click();
  await expect(page.getByRole("heading", { name: "New conversation" })).toBeVisible();
  const readsWhileAway = title.runReads();
  await page.clock.fastForward(5000);
  expect(title.runReads()).toBe(readsWhileAway);
  title.finishTitle();
  await page.getByRole("navigation", { name: "Conversation history" }).getByText(title.prompt, { exact: true }).click();
  await expect(page.getByRole("heading", { name: title.summaryTitle })).toBeVisible();
});


test("keeps the composer docked and returns to the latest message", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 720 });
  await mockAudreyApi(page, undefined, scrollingBrowserHistory());
  await page.goto("./");

  const viewport = page.locator(".thread-viewport");
  const dock = page.locator(".composer-dock");
  const jump = page.getByRole("button", { name: "Scroll to latest message" });

  await expect.poll(() => viewport.evaluate(
    (element) => element.scrollHeight > element.clientHeight + 100,
  )).toBe(true);
  await expect(jump).toBeHidden();

  const dockAtLatest = await dock.boundingBox();
  const viewportBox = await viewport.boundingBox();
  expect(dockAtLatest).not.toBeNull();
  expect(dockAtLatest?.width ?? 0).toBeGreaterThan(810);
  expect((dockAtLatest?.x ?? 0) + (dockAtLatest?.width ?? 0)).toBeLessThanOrEqual(1280);
  expect(viewportBox).not.toBeNull();

  await viewport.evaluate((element) => element.scrollTo({ top: 0 }));
  await expect(jump).toBeVisible();
  await expect(jump.locator("svg")).toBeVisible();

  const dockWhileReading = await dock.boundingBox();
  expect(dockWhileReading).not.toBeNull();
  expect(Math.abs((dockWhileReading?.y ?? 0) - (dockAtLatest?.y ?? 0))).toBeLessThan(2);
  expect(
    (dockWhileReading?.y ?? 0) + (dockWhileReading?.height ?? 0),
  ).toBeLessThanOrEqual(
    (viewportBox?.y ?? 0) + (viewportBox?.height ?? 0) + 1,
  );

  await jump.click();
  await expect.poll(() => viewport.evaluate((element) => (
    element.scrollTop + element.clientHeight >= element.scrollHeight - 2
  ))).toBe(true);
  await expect(jump).toBeHidden();
});

test("keeps history and an active run alive while switching conversations", async ({ page }) => {
  const secondConversationId = "con_browser_second";
  const firstConversation = browserConversation("Running conversation");
  const secondConversation = {
    ...browserConversation("Second conversation"),
    id: secondConversationId,
  };
  await installNavigableAgent(page);
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/skills") return json(route, { enabled: true, status: "ready", items: browserSkills() });
    if (url.pathname === "/api/me/preferences") {
      await json(route, browserPreferences());
      return;
    }
    if (url.pathname === "/api/me") {
      await json(route, browserUser());
      return;
    }
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      await json(route, {
        items: [firstConversation, secondConversation],
        next_cursor: null,
      });
      return;
    }
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}/messages`) {
      await json(route, { items: canonicalBrowserTurn(), next_cursor: null });
      return;
    }
    if (url.pathname === `/api/conversations/${secondConversationId}/messages`) {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/models") {
      await json(route, { items: browserModels() });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./");
  await expect(page.getByText("Canonical mode answer.")).toBeVisible();

  const composer = page.getByRole("textbox", { name: "Ask Audrey" });
  await composer.fill("Keep this prompt while I visit another chat");
  await composer.press("Enter");
  await expect(page.getByText("Planning", { exact: true })).toBeVisible();
  await expect(page.getByText("Preparing the background answer")).toBeVisible();
  await expect(page.getByRole("button", { name: "Move conversation to project", exact: true })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Archive", exact: true })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Delete conversation", exact: true })).toBeDisabled();

  await page.getByRole("button", { name: /^Second conversation/u }).click();
  await expect(page.getByRole("heading", { name: "Second conversation" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Move conversation to project", exact: true })).toBeEnabled();
  await expect(page.getByText("Canonical mode answer.")).toBeHidden();
  expect(await page.evaluate(() =>
    Boolean((window as Window & { __navigationRunAborted?: boolean }).__navigationRunAborted),
  )).toBe(false);

  await page.getByRole("button", { name: /^Running conversation/u }).click();
  await expect(page.getByText("Canonical mode answer.")).toBeVisible();
  await expect(page.getByText("Keep this prompt while I visit another chat")).toBeVisible();
  await expect(page.getByText("Preparing the background answer")).toBeVisible();

  await page.evaluate(() => {
    (window as Window & { __finishNavigationRun?: () => void }).__finishNavigationRun?.();
  });
  await expect(page.getByText("Background response survived navigation.")).toBeVisible();
  await expect(page.getByRole("button", { name: "Move conversation to project", exact: true })).toBeEnabled();
  await expect(page.locator(".run-activity")).toHaveCount(0);

  await page.getByRole("button", { name: /^Second conversation/u }).click();
  await page.getByRole("button", { name: /^Running conversation/u }).click();
  await expect(page.getByText("Canonical mode answer.")).toBeVisible();
  await expect(page.getByText("Keep this prompt while I visit another chat")).toBeVisible();
  await expect(page.getByText("Background response survived navigation.")).toBeVisible();
});

test("searches, renames, archives, restores, and deletes a conversation", async ({ page }) => {
  let deleted = false;
  let conversation = browserConversation("Lifecycle conversation");
  const searchQueries: string[] = [];

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/me/preferences") {
      await json(route, browserPreferences());
      return;
    }
    if (url.pathname === "/api/me") {
      await json(route, browserUser());
      return;
    }
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      const archived = url.searchParams.get("archived") === "true";
      const search = url.searchParams.get("q") ?? "";
      searchQueries.push(search);
      const matches = !deleted
        && Boolean(conversation.archived_at) === archived
        && conversation.title.toLocaleLowerCase().includes(search.toLocaleLowerCase());
      await json(route, { items: matches ? [conversation] : [], next_cursor: null });
      return;
    }
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}/messages`) {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}` && request.method() === "PATCH") {
      const patch = request.postDataJSON() as { title?: string; archived?: boolean };
      conversation = {
        ...conversation,
        ...(patch.title === undefined ? {} : { title: patch.title }),
        ...(patch.archived === undefined
          ? {}
          : { archived_at: patch.archived ? "2026-09-05T00:00:00Z" : null }),
      };
      await json(route, conversation);
      return;
    }
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}` && request.method() === "DELETE") {
      deleted = true;
      await route.fulfill({ status: 204, body: "" });
      return;
    }
    if (url.pathname === "/api/models") {
      await json(route, { items: browserModels() });
      return;
    }
    if (url.pathname === "/api/skills") {
      await json(route, { enabled: true, status: "ready", items: browserSkills() });
      return;
    }
    if (url.pathname === "/api/projects") {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./");
  await expect(page.getByRole("heading", { name: "Lifecycle conversation" })).toBeVisible();

  await page.getByRole("searchbox", { name: "Search titles" }).fill("life");
  await expect.poll(() => searchQueries.at(-1)).toBe("life");

  await page.getByRole("button", { name: "Rename conversation" }).click();
  await page.getByRole("textbox", { name: "Conversation title" }).fill("Lifecycle renamed");
  await page.getByRole("button", { name: "Save" }).click();
  await expect(page.getByRole("heading", { name: "Lifecycle renamed" })).toBeVisible();

  await page.getByRole("button", { name: "Archive", exact: true }).click();
  await expect(page.getByText("No matching conversation titles.")).toBeVisible();

  await page.getByRole("button", { name: "Archived" }).click();
  await expect(page.getByRole("heading", { name: "Lifecycle renamed" })).toBeVisible();
  await expect(page.getByRole("textbox", { name: "Ask Audrey" })).toHaveCount(0);
  await expect(page.getByText("This conversation is archived. Restore it to continue.")).toBeVisible();

  await page.getByRole("button", { name: "Restore" }).click();
  await expect(page.getByText("No matching conversation titles.")).toBeVisible();

  await page.getByRole("button", { name: "Active" }).click();
  await expect(page.getByRole("heading", { name: "Lifecycle renamed" })).toBeVisible();
  const sidebarRow = page.locator(".conversation-row").filter({ hasText: "Lifecycle renamed" });
  const trash = sidebarRow.getByRole("button", { name: "Delete conversation Lifecycle renamed" });
  await sidebarRow.hover();
  await expect(trash).toHaveCSS("opacity", "1");
  await trash.click();
  const confirmTrash = sidebarRow.getByRole("button", { name: "Confirm delete conversation Lifecycle renamed" });
  await expect(confirmTrash).toHaveText("✓");
  await confirmTrash.click();
  await expect(page.getByText("No matching conversation titles.")).toBeVisible();
});

test("loads older conversation pages without replacing the current page", async ({ page }) => {
  const older = { ...browserConversation("Older conversation"), id: "con_older" };
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/me/preferences") {
      await json(route, browserPreferences());
      return;
    }
    if (url.pathname === "/api/me") {
      await json(route, browserUser());
      return;
    }
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      const cursor = url.searchParams.get("cursor");
      await json(route, cursor
        ? { items: [older], next_cursor: null }
        : {
            items: [browserConversation("Newest conversation")],
            next_cursor: "older-page",
          });
      return;
    }
    if (url.pathname.endsWith("/messages")) {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/skills") {
      return json(route, { enabled: true, status: "ready", items: browserSkills() });
    }
    if (url.pathname === "/api/models") {
      await json(route, { items: browserModels() });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./");
  const history = page.getByRole("navigation", { name: "Conversation history" });
  await expect(history.getByText("Newest conversation", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Load older" }).click();
  await expect(history.getByText("Older conversation", { exact: true })).toBeVisible();
  await expect(history.getByText("Newest conversation", { exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Load older" })).toHaveCount(0);
});

test("keeps canonical messages when changing model", async ({ page }) => {
  let completed = false;
  let conversation = browserConversation("Mode persistence");
  const agentModels: string[] = [];

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/me/preferences") {
      await json(route, browserPreferences());
      return;
    }
    if (url.pathname === "/api/me") {
      await json(route, browserTester());
      return;
    }
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      await json(route, { items: [conversation], next_cursor: null });
      return;
    }
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}/messages`) {
      await json(route, {
        items: completed ? canonicalBrowserTurn() : [],
        next_cursor: null,
      });
      return;
    }
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}` && request.method() === "PATCH") {
      const patch = request.postDataJSON() as { model_id?: string };
      conversation = {
        ...conversation,
        default_mode: patch.model_id
          ? browserModelMode(patch.model_id)
          : conversation.default_mode,
        default_model_id: patch.model_id ?? conversation.default_model_id,
      };
      await json(route, conversation);
      return;
    }
    if (url.pathname === "/api/agent") {
      completed = true;
      agentModels.push(url.searchParams.get("model") ?? "");
      await route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        body: aguiStream(canonicalBrowserEvents()),
      });
      return;
    }
    if (url.pathname === "/api/models") {
      await json(route, { items: browserModels() });
      return;
    }
    if (url.pathname === "/api/projects") {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/skills") {
      await json(route, { enabled: true, status: "ready", items: browserSkills() });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./");
  const composer = page.getByRole("textbox", { name: "Ask Audrey" });
  await expect(page.locator(".composer-model-picker img")).toBeVisible();
  await composer.fill("First mode turn");
  await composer.press("Enter");
  await expect(page.getByText("Canonical mode answer.")).toBeVisible();

  await expect(page.locator(".composer-model-picker")).toHaveCount(0);
  await expect(page.locator(".composer .compact-model-picker")).toBeVisible();
  await expect.poll(() => page.locator(".compact-model-picker").evaluate(
    (button) => button.getBoundingClientRect().width,
  )).toBeGreaterThan(150);
  await chooseAudreyModel(page, "Deep");
  await expect(page.getByRole("button", { name: "Audrey model", exact: true })).toHaveAttribute("data-value", "deep");
  await expect(page.getByText("A reasoning panel for complex problems and careful analysis.")).toHaveCount(0);
  await expect(page.getByText("Canonical mode answer.")).toBeVisible();
  await page.getByRole("button", { name: "Audrey model", exact: true }).click();
  const directOptions = page.getByRole("dialog", { name: "Choose an Audrey model" })
    .getByRole("group", { name: "Direct models" });
  const directModel = directOptions.getByRole("button", { name: "qwen3.8:latest", exact: true });
  await directModel.click();
  await expect(page.getByRole("button", { name: "Audrey model", exact: true })).toHaveAttribute(
    "data-value", "direct/qwen3.8:latest",
  );
  await expect(page.getByRole("button", { name: "Add files", exact: true })).toBeDisabled();
  await page.getByRole("button", { name: "Audrey model", exact: true }).click();
  await expect(directModel).toHaveAttribute("aria-pressed", "true");
  await expect(directModel).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("button", { name: "Audrey model", exact: true })).toBeFocused();
  await page.getByRole("textbox", { name: "Ask Audrey" }).fill("Use direct Qwen");
  await page.getByRole("textbox", { name: "Ask Audrey" }).press("Enter");
  await expect.poll(() => agentModels).toEqual(["fast", "direct/qwen3.8:latest"]);
});

test("sets and retains the current user's profile name", async ({ page }) => {
  let profile = { ...browserUser(), display_name: "" };
  const profilePatches: unknown[] = [];

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/projects") return json(route, { items: [], next_cursor: null });
    if (url.pathname === "/api/skills") return json(route, { enabled: true, status: "ready", items: browserSkills() });
    if (url.pathname === "/api/me" && request.method() === "PATCH") {
      const payload = request.postDataJSON() as { display_name: string };
      profilePatches.push(payload);
      profile = { ...profile, display_name: payload.display_name.trim() };
      await json(route, profile);
      return;
    }
    if (url.pathname === "/api/me/preferences") {
      await json(route, browserPreferences());
      return;
    }
    if (url.pathname === "/api/me") {
      await json(route, profile);
      return;
    }
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      await json(route, { items: [browserConversation("Profile conversation")], next_cursor: null });
      return;
    }
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}/messages`) {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/models") {
      await json(route, { items: browserModels() });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./");
  const profileButton = page.getByRole("button", { name: "Open account settings" });
  await expect(profileButton).toHaveText("alice");
  await profileButton.click();
  await page.getByRole("textbox", { name: "Profile name" }).fill("Alice Builder");
  await page.getByRole("button", { name: "Save profile" }).click();

  await page.getByRole("button", { name: "Close settings" }).click();
  await expect(profileButton).toBeFocused();
  await expect(profileButton).toHaveText("Alice");
  await expect(page.getByRole("complementary", { name: "Conversations" })).not.toContainText("Alice Builder", { useInnerText: true });
  expect(profilePatches).toEqual([{ display_name: "Alice Builder" }]);

  await profileButton.click();
  await expect(page).toHaveURL("/settings");
  await page.reload();
  await page.getByRole("button", { name: "Close settings" }).click();
  await expect(page.getByRole("button", { name: "Open account settings" })).toHaveText("Alice");
  await expect(page.getByRole("heading", { name: "Profile conversation" })).toBeVisible();
  const accessibility = await new AxeBuilder({ page }).analyze();
  expect(accessibility.violations).toEqual([]);
});

test("saves and reloads native Audrey preferences", async ({ page }) => {
  let preferences = browserPreferences();
  const updates: unknown[] = [];

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/projects") return json(route, { items: [], next_cursor: null });
    if (url.pathname === "/api/skills") return json(route, { enabled: true, status: "ready", items: browserSkills() });
    if (url.pathname === "/api/me/preferences" && request.method() === "PUT") {
      const payload = request.postDataJSON() as Record<string, unknown>;
      updates.push(payload);
      preferences = browserPreferences(payload);
      await json(route, preferences);
      return;
    }
    if (url.pathname === "/api/me/preferences") {
      await json(route, preferences);
      return;
    }
    if (url.pathname === "/api/me") {
      await json(route, browserUser());
      return;
    }
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      await json(route, { items: [browserConversation("Preferences conversation")], next_cursor: null });
      return;
    }
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}/messages`) {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/models") {
      await json(route, { items: browserModels() });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./");
  await page.getByRole("button", { name: "Open account settings" }).click();
  const dialog = page.getByRole("dialog", { name: "Settings" });
  await dialog.getByRole("textbox", { name: "Timezone" }).fill("America/Denver");
  await dialog.getByRole("textbox", { name: "Persona and style" }).fill(
    "Be direct and explain uncommon terms.",
  );
  await dialog.getByRole("combobox", { name: "Response detail" }).selectOption("detailed");
  await dialog.getByRole("combobox", { name: "Tone" }).selectOption("professional");
  await dialog.getByRole("checkbox", {
    name: "Show the live stage and source summary above the composer",
  }).uncheck();
  await dialog.getByRole("button", { name: "Save preferences" }).click();

  await expect.poll(() => updates.length).toBe(1);
  expect(updates[0]).toEqual({
    timezone: "America/Denver",
    persona: "Be direct and explain uncommon terms.",
    detail: "detailed",
    tone: "professional",
    show_progress: false,
  });

  await page.reload();
  await expect(page).toHaveURL("/settings");
  const reloaded = page.getByRole("dialog", { name: "Settings" });
  await expect(reloaded.getByRole("textbox", { name: "Timezone" })).toHaveValue(
    "America/Denver",
  );
  await expect(reloaded.getByRole("textbox", { name: "Persona and style" })).toHaveValue(
    "Be direct and explain uncommon terms.",
  );
  await expect(reloaded.getByRole("combobox", { name: "Response detail" })).toHaveValue(
    "detailed",
  );
  await expect(reloaded.getByRole("combobox", { name: "Tone" })).toHaveValue(
    "professional",
  );
  await expect(reloaded.getByRole("checkbox", {
    name: "Show the live stage and source summary above the composer",
  })).not.toBeChecked();
});

test("manages saved memories through the production browser bundle", async ({ page }) => {
  let memory = {
    key: "preferred_name",
    value: "Call the user Alice.",
    tags: "profile",
    created_at: "2026-09-01T00:00:00Z",
    updated_at: "2026-09-01T00:00:00Z",
  };
  let deleted = false;
  const corrections: unknown[] = [];
  const creations: unknown[] = [];

  await page.route("**/api/me/memories**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/me/memories" && request.method() === "GET") {
      await json(route, { items: deleted ? [] : [memory], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/me/memories" && request.method() === "POST") {
      const payload = request.postDataJSON() as {
        key: string; value: string; tags: string;
      };
      creations.push(payload);
      await json(route, {
        ...payload,
        created_at: "2026-09-01T00:02:00Z",
        updated_at: "2026-09-01T00:02:00Z",
      });
      return;
    }
    if (url.pathname === "/api/me/memories/preferred_name" && request.method() === "PUT") {
      const payload = request.postDataJSON() as { value: string; tags: string };
      corrections.push(payload);
      memory = { ...memory, ...payload, updated_at: "2026-09-01T00:01:00Z" };
      await json(route, memory);
      return;
    }
    if (url.pathname === "/api/me/memories/preferred_name" && request.method() === "DELETE") {
      deleted = true;
      await json(route, { key: memory.key, deleted: true });
      return;
    }
    await route.abort("failed");
  });
  await page.route("**/api/**", async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname.startsWith("/api/me/memories")) {
      await route.fallback();
      return;
    }
    if (url.pathname === "/api/me") {
      await json(route, browserUser());
      return;
    }
    if (url.pathname === "/api/me/preferences") {
      await json(route, browserPreferences());
      return;
    }
    if (url.pathname === "/api/conversations") {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/models") {
      await json(route, { items: browserModels() });
      return;
    }
    if (url.pathname === "/api/skills") {
      await json(route, { enabled: true, status: "ready", items: browserSkills() });
      return;
    }
    if (url.pathname === "/api/projects") {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./");
  await page.getByRole("button", { name: "Open account settings" }).click();
  const dialog = page.getByRole("dialog", { name: "Settings" });
  await dialog.getByRole("button", { name: "Manage saved memories" }).click();
  await expect(dialog.getByText("Call the user Alice.")).toBeVisible();

  await dialog.getByRole("button", { name: "Edit memory preferred_name" }).click();
  await dialog.getByRole("textbox", { name: "Memory text" }).fill("Call the user Alex.");
  await dialog.getByRole("textbox", { name: "Memory tags" }).fill("profile, corrected");
  await dialog.getByRole("button", { name: "Save correction" }).click();
  await expect(dialog.getByText("Call the user Alex.")).toBeVisible();
  expect(corrections).toEqual([{ value: "Call the user Alex.", tags: "profile, corrected" }]);

  await dialog.getByRole("button", { name: "Delete memory preferred_name" }).click();
  expect(deleted).toBe(false);
  await dialog.getByRole("button", { name: "Confirm delete memory preferred_name" }).click();
  await expect(dialog.getByText("No saved memories.")).toBeVisible();
  expect(deleted).toBe(true);

  await dialog.getByRole("button", { name: "Add memory" }).click();
  await dialog.getByRole("textbox", { name: "New memory key" }).fill("response_style");
  await dialog.getByRole("textbox", { name: "New memory text" }).fill("Prefer concise replies.");
  await dialog.getByRole("textbox", { name: "New memory tags" }).fill("profile");
  await dialog.getByRole("button", { name: "Save memory" }).click();
  await expect(dialog.getByText("Prefer concise replies.")).toBeVisible();
  expect(creations).toEqual([{
    key: "response_style", value: "Prefer concise replies.", tags: "profile",
  }]);
  const accessibility = await new AxeBuilder({ page }).analyze();
  expect(accessibility.violations).toEqual([]);
});

test("manages personal tokens through the production browser bundle", async ({ page }) => {
  const requests: unknown[] = [];
  let tokens = [{
    id: "pat_browser_existing",
    name: "Existing client",
    scopes: ["account:read"],
    created_at: "2026-09-08T00:00:00Z",
    expires_at: "2099-10-08T00:00:00Z",
    last_used_at: null,
    revoked_at: null,
  }];

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/tokens" && request.method() === "POST") {
      const payload = request.postDataJSON() as {
        name: string;
        scopes: string[];
        expires_in_days: number;
      };
      requests.push(payload);
      const created = {
        id: "pat_browser_created",
        name: payload.name,
        scopes: payload.scopes,
        created_at: "2026-09-08T00:00:00Z",
        expires_at: "2099-10-08T00:00:00Z",
        last_used_at: null,
        revoked_at: null,
      };
      tokens = [created, ...tokens];
      await route.fulfill({
        status: 201,
        contentType: "application/json",
        body: JSON.stringify({
          ...created,
          token: "aud_pat_browser_created.one-time-secret",
        }),
      });
      return;
    }
    if (url.pathname === "/api/tokens" && request.method() === "GET") {
      await json(route, { items: tokens });
      return;
    }
    if (url.pathname === "/api/tokens/pat_browser_created" && request.method() === "DELETE") {
      tokens = tokens.filter(({ id }) => id !== "pat_browser_created");
      await json(route, { id: "pat_browser_created", revoked: true });
      return;
    }
    if (url.pathname === "/api/me/preferences") {
      await json(route, browserPreferences());
      return;
    }
    if (url.pathname === "/api/me") {
      await json(route, browserUser());
      return;
    }
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      await json(route, { items: [browserConversation("Token conversation")], next_cursor: null });
      return;
    }
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}/messages`) {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/skills") {
      return json(route, { enabled: true, status: "ready", items: browserSkills() });
    }
    if (url.pathname === "/api/models") {
      await json(route, { items: browserModels() });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./");
  await page.getByRole("button", { name: "Open account settings" }).click();
  const dialog = page.getByRole("dialog", { name: "Settings" });
  await dialog.getByRole("button", { name: "Manage personal tokens" }).click();
  await expect(dialog.getByText("Existing client")).toBeVisible();

  await dialog.getByRole("textbox", { name: "Token name" }).fill("Browser CLI");
  await dialog.getByRole("spinbutton", { name: "Token lifetime in days" }).fill("30");
  await dialog.getByRole("button", { name: "Create token" }).click();

  await expect(dialog.getByRole("textbox", { name: "New personal token" })).toHaveValue(
    "aud_pat_browser_created.one-time-secret",
  );
  await expect(dialog.getByRole("button", { name: "Close settings" })).toBeDisabled();
  expect(requests).toEqual([{
    name: "Browser CLI",
    scopes: ["compat:full"],
    expires_in_days: 30,
  }]);
  expect(await page.evaluate(() => ({
    local: localStorage.length,
    session: sessionStorage.length,
  }))).toEqual({ local: 0, session: 0 });

  await dialog.getByRole("button", { name: "I saved it" }).click();
  await expect(dialog.getByRole("button", { name: "Close settings" })).toBeEnabled();
  await dialog.getByRole("button", { name: "Revoke Browser CLI" }).click();
  await dialog.getByRole("button", { name: "Confirm revoke Browser CLI" }).click();
  await expect(dialog.getByText("Browser CLI")).toHaveCount(0);
  await expect(dialog.getByText("Existing client")).toBeVisible();

  const accessibility = await new AxeBuilder({ page }).analyze();
  expect(accessibility.violations).toEqual([]);
});

test("exports archived chat and durably deletes Audrey data", async ({ page }) => {
  const userDataAuthorization: Array<string | undefined> = [];
  const purgeRequests: Array<{
    body: unknown;
    idempotencyKey: string | undefined;
  }> = [];
  let purgeStatusReads = 0;
  const exportMessage = {
    message_id: "msg_browser_export",
    conversation_id: "con_browser_export",
    conversation_title: "Browser export",
    conversation_created_at: "2026-09-09T00:00:00Z",
    conversation_updated_at: "2026-09-09T00:01:00Z",
    role: "assistant",
    content: "Portable archived answer.",
    created_at: "2026-09-09T00:01:00Z",
    archived_at: "2026-09-09T00:02:00Z",
    partial: false,
    virtual_model: "audrey_fast",
    concrete_model: "browser-model",
    prompt_tokens: 10,
    completion_tokens: 20,
  };
  const purgeReceipt = (status: "pending" | "completed") => ({
    schema_version: 1,
    purge_id: "purge_browser_data",
    cutoff_at: "2026-09-09T00:03:00Z",
    requested_at: "2026-09-09T00:03:00Z",
    status,
    completed_at: status === "completed" ? "2026-09-09T00:03:02Z" : "",
    files: {
      pending: status === "completed" ? 0 : 1,
      attempts: 1,
      with_error: 0,
      completed: status === "completed" ? 1 : 0,
    },
    paths: {
      pending: status === "completed" ? 0 : 1,
      attempts: 1,
      with_error: 0,
      completed: status === "completed" ? 1 : 0,
    },
    local_delivery: { completed: true, attempts: 1, with_error: false },
    sidecar: {
      acknowledged: true,
      completed: status === "completed",
      status,
      attempts: 1,
      with_error: false,
    },
  });

  await page.route("**/api/me/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    userDataAuthorization.push(request.headers().authorization);
    if (url.pathname === "/api/me/chat-history/export") {
      await json(route, {
        schema_version: 1,
        items: [exportMessage],
        next_cursor: null,
      });
      return;
    }
    if (url.pathname === "/api/me/data-purge" && request.method() === "POST") {
      purgeRequests.push({
        body: request.postDataJSON(),
        idempotencyKey: request.headers()["idempotency-key"],
      });
      await route.fulfill({
        status: 202,
        contentType: "application/json",
        body: JSON.stringify(purgeReceipt("pending")),
      });
      return;
    }
    if (url.pathname === "/api/me/data-purge/purge_browser_data") {
      purgeStatusReads += 1;
      await json(route, purgeReceipt("completed"));
      return;
    }
    if (url.pathname === "/api/models") {
      await json(route, { items: browserModels() });
      return;
    }
    await route.abort("failed");
  });
  await page.route("**/api/**", async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname === "/api/me/chat-history/export"
      || url.pathname.startsWith("/api/me/data-purge")) {
      await route.fallback();
      return;
    }
    if (url.pathname === "/api/me/preferences") {
      await json(route, browserPreferences());
      return;
    }
    if (url.pathname === "/api/me") {
      await json(route, browserUser());
      return;
    }
    if (url.pathname === "/api/conversations" && route.request().method() === "GET") {
      await json(route, { items: [browserConversation("Data controls conversation")], next_cursor: null });
      return;
    }
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}/messages`) {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/models") {
      await json(route, { items: browserModels() });
      return;
    }
    if (url.pathname === "/api/skills") {
      await json(route, { enabled: true, status: "ready", items: browserSkills() });
      return;
    }
    if (url.pathname === "/api/projects") {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./");
  await page.getByRole("button", { name: "Open account settings" }).click();
  const dialog = page.getByRole("dialog", { name: "Settings" });
  const downloadPromise = page.waitForEvent("download");
  await dialog.getByRole("button", { name: "Download chat history" }).click();
  const download = await downloadPromise;
  expect(download.suggestedFilename()).toMatch(
    /^audrey-chat-history-\d{4}-\d{2}-\d{2}\.json$/u,
  );
  const stream = await download.createReadStream();
  if (!stream) throw new Error("Chat export download stream was unavailable.");
  const chunks: Buffer[] = [];
  for await (const chunk of stream) chunks.push(Buffer.from(chunk));
  const artifact = JSON.parse(Buffer.concat(chunks).toString("utf8")) as {
    schema_version: number;
    items: Array<{ message_id: string; content: string }>;
  };
  expect(artifact.schema_version).toBe(1);
  expect(artifact.items).toEqual([expect.objectContaining({
    message_id: "msg_browser_export",
    content: "Portable archived answer.",
  })]);
  await expect(dialog.getByText("Downloaded 1 archived message.")).toBeVisible();

  await dialog.getByRole("button", { name: "Delete Audrey data" }).click();
  const deleteButton = dialog.getByRole("button", { name: "Delete all Audrey data" });
  await expect(deleteButton).toBeDisabled();
  await dialog.getByRole("textbox", { name: "Deletion confirmation" }).fill(
    "DELETE ALL MY AUDREY DATA",
  );
  await expect(deleteButton).toBeEnabled();
  await deleteButton.click();

  await expect(dialog.getByRole("heading", { name: "Deletion is in progress" })).toBeVisible();
  await expect(dialog.getByRole("heading", { name: "Deletion complete" })).toBeVisible();
  expect(purgeStatusReads).toBeGreaterThanOrEqual(1);
  expect(purgeRequests).toEqual([{
    body: { confirmation: "DELETE ALL MY AUDREY DATA" },
    idempotencyKey: expect.stringMatching(/^native-ui-/u),
  }]);
  expect(userDataAuthorization.every((value) => value === undefined)).toBe(true);
  expect(await page.evaluate(() => ({
    local: localStorage.length,
    session: sessionStorage.length,
  }))).toEqual({ local: 0, session: 0 });

  const accessibility = await new AxeBuilder({ page }).analyze();
  expect(accessibility.violations).toEqual([]);
});



// The composer moves from the welcome view to the thread after the first send.
async function sendArrowLayout(send: Locator) {
  return send.evaluate((button) => {
    const form = button.closest("form")!.getBoundingClientRect();
    const { width, height, right, top } = button.getBoundingClientRect();
    return { width, height, right: form.right - right, top: top - form.top };
  });
}

test("queues a Private follow-up before the first run sends any progress", async ({ page }) => {
  const requests: Array<{ model: string | null; content: string }> = [];
  let release: () => void = () => undefined;
  const waiting = new Promise<void>((resolve) => { release = resolve; });
  await mockAudreyApi(page, async (route) => {
    const request = route.request();
    const model = new URL(request.url()).searchParams.get("model");
    const { messages } = request.postDataJSON() as { messages: Array<{ content: string }> };
    const turn = requests.push({ model, content: messages[0].content });
    if (turn === 1) await waiting;
    const runId = `run_private_${turn}`;
    const messageId = `msg_private_${turn}`;
    await route.fulfill({
      status: 200, contentType: "text/event-stream", body: aguiStream([
        { type: "RUN_STARTED", threadId: CONVERSATION_ID, runId },
        { type: "TEXT_MESSAGE_START", messageId, role: "assistant" },
        { type: "TEXT_MESSAGE_CONTENT", messageId, delta: `Private answer ${turn}.` },
        { type: "TEXT_MESSAGE_END", messageId },
        { type: "RUN_FINISHED", threadId: CONVERSATION_ID, runId, outcome: { type: "success" } },
      ]),
    });
  });
  await page.route("**/api/models", (route) => json(route, {
    items: browserModels().map((model) => model.id === "local" ? {
      ...model, id: "private", label: "Private", capabilities: [...model.capabilities, "private"],
    } : model),
  }));
  await page.route(/\/api\/conversations\?/u, (route) => json(route, {
    items: [{
      ...browserConversation("Private chat"), default_mode: "local", default_model_id: "private", private_required: true,
    }], next_cursor: null,
  }));
  await page.route("**/tax-review", (route) => json(route, { case: null }));
  await page.goto("./");
  await expect(page.getByRole("note", { name: "Private processing" })).toBeVisible();
  const composer = page.getByRole("textbox", { name: "Ask Audrey" });
  const queue = page.getByRole("region", { name: "Message queue" });
  const send = page.getByRole("button", { name: "Send message" });
  await composer.fill("First question");
  const idleBounds = await sendArrowLayout(send);
  await send.click();
  await composer.fill("Follow-up");
  await expect(send.locator("svg")).toBeVisible();
  await expect(send).toHaveText("");
  expect(await sendArrowLayout(send)).toEqual(idleBounds);
  await send.click();
  await expect(queue).toContainText("Follow-up");
  expect(requests).toEqual([{ model: "private", content: "First question" }]);
  release();
  await expect(page.getByText("Private answer 2.")).toBeVisible();
  await expect(queue).toBeHidden();
  expect(requests[1]).toEqual({ model: "private", content: "Follow-up" });
});

test("keeps a two-message queue in its chat and sends edited follow-ups in order", async ({ page }) => {
  const agent = await installNavigableAgent(page);
  await mockAudreyApi(page);
  await page.route(/\/api\/conversations\?/u, (route) => json(route, {
    items: [browserConversation("Running conversation"), { ...browserConversation("Other chat"), id: "con_other" }],
    next_cursor: null,
  }));
  await page.route("**/api/conversations/con_other/messages?*", (route) => json(route, { items: [], next_cursor: null }));
  await page.goto("./");

  const composer = page.getByRole("textbox", { name: "Ask Audrey" });
  const send = page.getByRole("button", { name: "Send message" });
  const queue = page.getByRole("region", { name: "Message queue" });
  await composer.fill("Plan a weekend trip.");
  await composer.press("Enter");
  await expect(page.getByText("Preparing the background answer")).toBeVisible();
  await expect(send).toBeDisabled();
  await composer.fill("Include a hike.");
  await composer.press("Enter");
  await expect(composer).toHaveValue("");
  await composer.fill("Suggest a campsite.");
  await send.click();
  await expect(queue).toContainText("Suggest a campsite.");
  await expect(composer).toHaveValue("");

  await composer.fill("Keep this draft.");
  await expect(send).toBeDisabled();
  await composer.press("Enter");
  await expect(composer).toHaveValue("Keep this draft.");
  await expect(queue.getByRole("button", { name: /^Edit queued message /u })).toHaveCount(2);
  await queue.getByRole("button", { name: "Edit queued message 1" }).click();
  const editor = queue.getByRole("textbox", { name: "Queued message 1" });
  await expect(editor).toHaveValue("Include a hike.");
  await editor.fill("Include an easy hike.");
  await queue.getByRole("button", { name: "Save", exact: true }).click();
  await expect(queue).toContainText("Include an easy hike.");
  await agent.expectSent("Plan a weekend trip.");

  await page.getByRole("button", { name: /^Other chat/u }).click();
  await expect(page.getByRole("heading", { name: "Other chat" })).toBeVisible();
  await expect(queue).toBeHidden();
  await expect(composer).toHaveValue("");
  await page.getByRole("button", { name: /^Running conversation/u }).click();
  await expect(queue).toContainText("Include an easy hike.");
  await expect(composer).toHaveValue("Keep this draft.");
  await agent.finish();
  await agent.expectSent("Plan a weekend trip.", "Include an easy hike.");
  await expect(queue).toContainText("Suggest a campsite.");
  await queue.getByRole("button", { name: "Edit queued message 1" }).click();
  await expect(editor).toHaveValue("Suggest a campsite.");
  await editor.fill("Suggest a hotel.");
  await queue.getByRole("button", { name: "Cancel", exact: true }).click();
  await expect(queue).toContainText("Suggest a campsite.");
  await agent.finish();
  await agent.expectSent("Plan a weekend trip.", "Include an easy hike.", "Suggest a campsite.");
  await agent.finish();
  await expect(page.getByText("Reply to turn 3.")).toBeVisible();
  await expect(page.getByText("Background response survived navigation.")).toBeVisible();
  await expect(page.getByText("Reply to turn 2.")).toBeVisible();
  await expect(page.getByRole("button", { name: "Send message" })).toBeEnabled();
  await expect(queue).toBeHidden();
  await expect(composer).toHaveValue("Keep this draft.");
  await agent.expectSent("Plan a weekend trip.", "Include an easy hike.", "Suggest a campsite.");
});

test("pauses the message queue on Stop and resumes only the remaining follow-up on mobile", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const agent = await installNavigableAgent(page);
  await mockAudreyApi(page);
  let cancelled = false;
  await page.route("**/api/runs/run_navigation_1/cancel", (route) => {
    cancelled = route.request().method() === "POST";
    return json(route, { id: "run_navigation_1", conversation_id: CONVERSATION_ID, status: "cancelled" });
  });
  await page.goto("./");
  const composer = page.getByRole("textbox", { name: "Ask Audrey" });
  const queue = page.getByRole("region", { name: "Message queue" });
  const send = page.getByRole("button", { name: "Send message" });
  await composer.fill("Begin planning.");
  const idleBounds = await sendArrowLayout(send);
  await composer.press("Enter");
  await expect(page.getByText("Preparing the background answer")).toBeVisible();
  await expect(send.locator("svg")).toBeVisible();
  expect(await sendArrowLayout(send)).toEqual(idleBounds);
  for (const text of ["Keep this follow-up.", "Remove this follow-up."]) {
    await composer.fill(text);
    await send.click();
    await expect(queue).toContainText(text);
  }

  const stop = page.getByRole("button", { name: "Stop", exact: true });
  const remove = queue.getByRole("button", { name: "Remove queued message 2" });
  await expectInViewport(page, stop);
  await expectInViewport(page, send);
  expect((await stop.boundingBox())!.x).toBeLessThan((await send.boundingBox())!.x);
  await expectInViewport(page, remove);
  await queue.getByRole("button", { name: "Edit queued message 2" }).click();
  const editor = queue.getByRole("textbox", { name: "Queued message 2" });
  await editor.fill("Long text ".repeat(60));
  await expectInViewport(page, editor);
  await expectInViewport(page, queue.getByRole("button", { name: "Save", exact: true }));
  await editor.press("Escape");
  await expect(queue).toContainText("Remove this follow-up.");
  await stop.click();
  await expect(page.getByText("Stopped", { exact: true })).toBeVisible();
  await expect.poll(() => cancelled).toBe(true);
  await remove.click();
  await expect(queue).not.toContainText("Remove this follow-up.");
  await expect(queue).toContainText("Keep this follow-up.");
  await agent.expectSent("Begin planning.");
  await page.getByRole("button", { name: "Resume queue" }).click();
  await agent.expectSent("Begin planning.", "Keep this follow-up.");
  await agent.finish();
  await expect(page.getByText("Reply to turn 2.")).toBeVisible();
  await expect(stop).toBeDisabled();
  await expect(page.getByRole("button", { name: "Send message" })).toBeVisible();
  await expect(queue).toBeHidden();
  await agent.expectSent("Begin planning.", "Keep this follow-up.");
});

test("holds the message queue mid-edit and retries only the failed text without reattaching files", async ({ page }) => {
  const agent = await installNavigableAgent(page);
  await mockAudreyApi(page);
  const file = browserFile("file_notes", "notes.txt", 28);
  await page.route("**/api/files**", (route) => json(route, browserFileListing([file])));
  await page.goto("./");
  await page.getByRole("button", { name: "Add files", exact: true }).click();
  await page.getByRole("region", { name: "Choose attachments" }).getByRole("button", { name: /notes\.txt/ }).click();
  const composer = page.getByRole("textbox", { name: "Ask Audrey" });
  await composer.fill("Summarize my notes.");
  await page.getByRole("button", { name: "Send message" }).click();
  await expect(page.getByText("Preparing the background answer")).toBeVisible();
  await composer.fill("Draft");
  await composer.press("Enter");
  await composer.fill("Next");
  await composer.press("Enter");
  await page.getByRole("button", { name: "Edit queued message 1" }).click();
  const editor = page.getByRole("textbox", { name: "Queued message 1" });
  await editor.fill("  ");
  await expect(page.getByRole("button", { name: "Save", exact: true })).toBeDisabled();
  await agent.finish();
  await expect(page.getByText("Background response survived navigation.")).toBeVisible();
  await agent.expectSent("Summarize my notes.");
  await editor.fill("Rewrite");
  await editor.press("Shift+Enter");
  await editor.pressSequentially("as bullets");
  await editor.press("Enter");
  await agent.expectSent("Summarize my notes.", "Rewrite\nas bullets");
  await agent.fail();
  await expect(page.getByRole("button", { name: "Resume queue" })).toBeEnabled();
  await agent.expectSent("Summarize my notes.", "Rewrite\nas bullets");
  await page.getByRole("button", { name: "Retry last question" }).click();
  await agent.expectSent("Summarize my notes.", "Rewrite\nas bullets", "Rewrite\nas bullets");
  await agent.finish();
  await agent.expectSent("Summarize my notes.", "Rewrite\nas bullets", "Rewrite\nas bullets", "Next");
  const requests = await page.evaluate(() => (window as NavigableAgentWindow).__navigationRequests);
  expect(requests[0]).toHaveProperty("attachmentIds", ["file_notes"]);
  for (const request of requests.slice(1)) expect(request).not.toHaveProperty("attachmentIds");
  await agent.finish();
  await expect(page.getByText("Reply to turn 4.")).toBeVisible();
});

test("cancels an active browser run without leaving an error state", async ({ page }) => {
  await installHangingAgent(page);
  await mockAudreyApi(page);
  await page.goto("./");

  const composer = page.getByRole("textbox", { name: "Ask Audrey" });
  await composer.fill("Keep this run open");
  await composer.press("Enter");
  await page.getByRole("button", { name: "Stop" }).click();

  await expect(page.getByText("Stopped")).toBeVisible();
  await expect.poll(
    () => page.evaluate(() => Boolean((window as Window & { __cancelObserved?: boolean }).__cancelObserved)),
  ).toBe(true);
  await expect.poll(
    () => page.evaluate(() => Boolean((window as Window & { __runCancelObserved?: boolean }).__runCancelObserved)),
  ).toBe(true);
  await expect(page.getByRole("alert")).toHaveCount(0);
});

test("keeps the server-owned run alive when the browser reloads", async ({ page }) => {
  let recovering = false;
  await installHangingAgent(page);
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/skills") return json(route, { enabled: true, status: "ready", items: browserSkills() });
    if (url.pathname === "/api/me/preferences") return json(route, browserPreferences());
    if (url.pathname === "/api/me") return json(route, browserTester());
    if (url.pathname === "/api/models") return json(route, { items: browserModels() });
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      return json(route, { items: [browserConversation("Reload without cancellation")], next_cursor: null });
    }
    if (url.pathname === "/api/conversations/" + CONVERSATION_ID + "/messages") {
      return json(route, { items: recovering ? [
        {
          id: "msg_reload_owner_user", run_id: "run_hanging", sequence: 1,
          role: "user", status: "completed", content: "Keep working through reload.",
          created_at: "2026-09-05T00:00:00Z", updated_at: "2026-09-05T00:00:00Z",
          attachments: [],
        },
        {
          id: "msg_reload_owner_assistant", run_id: "run_hanging", sequence: 2,
          role: "assistant", status: "in_progress", content: "",
          created_at: "2026-09-05T00:00:01Z", updated_at: "2026-09-05T00:00:01Z",
          attachments: [],
        },
      ] : [], next_cursor: null });
    }
    if (url.pathname === "/api/runs/run_hanging" && request.method() === "GET") {
      return json(route, {
        id: "run_hanging",
        conversation_id: CONVERSATION_ID,
        status: "running",
      });
    }
    await route.abort("failed");
  });

  await page.goto("./");
  const composer = page.getByRole("textbox", { name: "Ask Audrey" });
  await composer.fill("Keep working through reload.");
  await composer.press("Enter");
  await expect(page.getByRole("button", { name: "Stop" })).toBeVisible();

  recovering = true;
  await page.reload();

  const recoveredStatus = page.getByRole("status", { name: "Audrey is answering" });
  await expect(recoveredStatus.locator(".recovered-run-orb")).toBeVisible();
  await expect(recoveredStatus).toContainText("Audrey is thinking");
  await expect(recoveredStatus.getByRole("button", { name: "Stop run" })).toBeVisible();
  await expect(page.getByRole("button", { name: /Stop/u })).toHaveCount(1);
  const recoveredBox = await recoveredStatus.boundingBox();
  const recoveredOrbBox = await recoveredStatus.locator(".recovered-run-orb").boundingBox();
  expect(recoveredBox).not.toBeNull();
  expect(recoveredOrbBox).not.toBeNull();
  expect(recoveredOrbBox?.width ?? 0).toBeGreaterThanOrEqual(60);
  expect(Math.abs(
    (recoveredOrbBox?.x ?? 0) + (recoveredOrbBox?.width ?? 0) / 2
      - ((recoveredBox?.x ?? 0) + (recoveredBox?.width ?? 0) / 2),
  )).toBeLessThan(2);
  expect((recoveredOrbBox?.y ?? 0) - (recoveredBox?.y ?? 0)).toBeGreaterThan(20);
  expect(await page.evaluate(() => sessionStorage.getItem("__testRunCancelObserved"))).toBeNull();
});

for (const viewport of [
  { name: "desktop", width: 1280, height: 720 },
  { name: "mobile", width: 390, height: 844 },
  { name: "short mobile", width: 320, height: 640 },
]) {
  for (const populated of [false, true]) {
    test(`overlays composer pickers without shifting ${viewport.name} ${populated ? "history" : "empty chat"}`, async ({ page }) => {
      await page.setViewportSize({ width: viewport.width, height: viewport.height });
      await mockAudreyApi(page, undefined, populated ? scrollingBrowserHistory() : []);
      await page.route("**/api/files**", (route) => json(route, browserFileListing(
        Array.from({ length: 20 }, (_, index) => browserFile(`file_${index}`, `report-${index}.txt`, 100)),
      )));
      await page.goto("./");
      const jump = page.getByRole("button", { name: "Scroll to latest message" });
      await expect(jump).toBeHidden();
      if (!populated) await expect(page.locator(".composer-model-picker img")).toBeVisible();

      const composerGeometry = () => page.locator(".composer").evaluate((composer) => {
        const dock = composer.closest(".composer-dock")!.getBoundingClientRect();
        const form = composer.getBoundingClientRect();
        const input = composer.querySelector(".composer-input-row")!.getBoundingClientRect();
        return { dock: { x: dock.x, y: dock.y, width: dock.width, height: dock.height },
          form: { x: form.x, y: form.y, width: form.width, height: form.height },
          input: { x: input.x, y: input.y, width: input.width, height: input.height } };
      });
      const baseline = await composerGeometry();
      let panelWidth: number | undefined;
      const assertPanelGeometry = async (
        panel: Locator,
        trigger: Locator,
        alignment: "left" | "center" | "right",
      ) => {
        await expectInViewport(page, panel);
        const box = (await panel.boundingBox())!;
        const triggerBox = (await trigger.boundingBox())!;
        const thread = await trigger.evaluate((button) => {
          const box = button.closest(".thread-viewport")!.getBoundingClientRect();
          return { left: box.left, right: box.right, top: box.top };
        });
        const leftLimit = Math.max(8, thread.left + 8);
        const rightLimit = Math.min(viewport.width - 8, thread.right - 8);
        const anchoredLeft = alignment === "left" ? triggerBox.x
          : alignment === "right" ? triggerBox.x + triggerBox.width - box.width
            : triggerBox.x + (triggerBox.width - box.width) / 2;
        const expectedLeft = Math.max(leftLimit, Math.min(anchoredLeft, rightLimit - box.width));
        const expectedBottom = Math.min(triggerBox.y - 8, viewport.height - 8);
        expect(Math.abs(box.y + box.height - expectedBottom)).toBeLessThan(2);
        expect(Math.abs(box.x - expectedLeft)).toBeLessThan(2);
        expect(box.x).toBeGreaterThanOrEqual(leftLimit - 1);
        expect(box.x + box.width).toBeLessThanOrEqual(rightLimit + 1);
        expect(box.y).toBeGreaterThanOrEqual(thread.top + 7);
        expect(box.width).toBeLessThanOrEqual(baseline.form.width);
        panelWidth ??= box.width;
        expect(Math.abs(box.width - panelWidth)).toBeLessThan(2);
        expect(box.height).toBeGreaterThanOrEqual(64);
        await expect.poll(composerGeometry).toEqual(baseline);
        await expect(page.locator(".composer-picker")).toHaveCount(1);
        if (!populated) {
          await expect(page.locator(".composer-model-picker img")).toBeVisible();
          await expect(jump).toBeHidden();
        }
      };

      const modelButton = page.getByRole("button", { name: "Audrey model", exact: true });
      const projectButton = page.getByRole("button", { name: "Move conversation to project", exact: true });
      const attachButton = page.getByRole("button", { name: /^(?:Add files|Close file picker)$/u });
      const toolsButton = page.getByRole("button", { name: "Tools and skills: Automatic" });
      const modelPanel = page.getByRole("dialog", { name: "Choose an Audrey model" });
      const projectPanel = page.getByRole("dialog", { name: "Choose a project" });
      const attachmentPanel = page.getByRole("region", { name: "Choose attachments" });
      const toolsPanel = page.getByRole("dialog", { name: "Choose how Audrey uses tools" });

      await modelButton.click();
      await assertPanelGeometry(modelPanel, modelButton, "left");
      await expect(modelPanel.getByRole("button", { name: "Fast", exact: true })).toBeFocused();
      await page.keyboard.press("Escape");
      await expect(modelPanel).toHaveCount(0);
      await expect(modelButton).toBeFocused();

      await projectButton.click();
      await assertPanelGeometry(projectPanel, projectButton, "center");
      await expect(projectPanel.getByRole("button", { name: "No project", exact: true })).toHaveAttribute("aria-pressed", "true");
      await attachButton.click();
      await expect(projectPanel).toHaveCount(0);
      await assertPanelGeometry(attachmentPanel, attachButton, "center");
      await expect.poll(() => attachmentPanel.evaluate(
        (panel) => panel.scrollHeight > panel.clientHeight,
      )).toBe(true);

      await toolsButton.click();
      await expect(attachmentPanel).toHaveCount(0);
      await assertPanelGeometry(toolsPanel, toolsButton, "right");
      await expect(toolsPanel.getByRole("button", { name: /Automatic/u })).toBeFocused();
      await page.keyboard.press("Escape");
      await expect(toolsPanel).toHaveCount(0);
      await expect(toolsButton).toBeFocused();

      await projectButton.click();
      await page.keyboard.press("Escape");
      await expect(projectPanel).toHaveCount(0);
      await expect(projectButton).toBeFocused();
      await modelButton.click();
      await toolsButton.click();
      await expect(modelPanel).toHaveCount(0);
      await page.mouse.click(2, 2);
      await expect(toolsPanel).toHaveCount(0);

      await attachButton.click();
      await attachmentPanel.getByRole("button", { name: /report-19\.txt/u }).click();
      await expect(page.getByRole("button", { name: "Remove attachment report-19.txt" })).toBeVisible();
      await page.keyboard.press("Escape");
      await expect(attachButton).toBeFocused();
      await expect(page.locator(".sidebar"))[viewport.name === "desktop" ? "toBeVisible" : "toBeHidden"]();
    });
  }
}

test("explains and dismisses the mutually exclusive file and tools pickers", async ({ page }) => {
  await mockAudreyApi(page);
  await page.route("**/api/files**", (route) => json(route, browserFileListing([])));
  await page.goto("./");

  const attachButton = page.getByRole("button", { name: "Add files", exact: true });
  const toolsButton = page.getByRole("button", { name: "Tools and skills: Automatic" });
  const picker = page.getByRole("region", { name: "Choose attachments" });
  const skillPicker = page.getByRole("dialog", { name: "Choose how Audrey uses tools" });
  await attachButton.click();
  await expect(picker).toBeVisible();
  await expect(picker).toContainText("Upload a new file or choose ready files from My Files.");
  await toolsButton.click();
  await expect(picker).toHaveCount(0);
  await expect(skillPicker).toBeVisible();
  await expect(skillPicker).toContainText(
    "Audrey chooses the available tools when they are useful.",
  );
  await expect(skillPicker).toContainText(
    "Analyze uploaded videos and documents from your own evidence.",
  );
  await attachButton.click();
  await expect(skillPicker).toHaveCount(0);
  await expect(picker).toBeVisible();
  await picker.getByRole("button", { name: "Hide attachment picker" }).click();
  await expect(picker).toHaveCount(0);
  await expect(attachButton).toHaveAttribute("aria-expanded", "false");

  await attachButton.click();
  await expect(picker).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(picker).toHaveCount(0);
  await expect(attachButton).toBeFocused();

  await toolsButton.click();
  await expect(skillPicker).toBeVisible();
  await page.getByRole("heading", { name: "Browser smoke" }).click();
  await expect(skillPicker).toHaveCount(0);
  await expect(toolsButton).toHaveAttribute("aria-expanded", "false");
});

test("stacks the composer controls without narrow-screen overflow", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await mockAudreyApi(page);
  await page.goto("./");

  const composerBox = await page.locator(".composer").boundingBox();
  const controlBoxes = await page.locator(".composer-control-rail > *").evaluateAll(
    (controls) => controls.map((control) => {
      const box = control.getBoundingClientRect();
      return { x: box.x, y: box.y, width: box.width, right: box.right, bottom: box.bottom };
    }),
  );
  expect(composerBox).not.toBeNull();
  expect(controlBoxes).toHaveLength(4);
  for (const [index, box] of controlBoxes.entries()) {
    for (const other of controlBoxes.slice(index + 1)) {
      const overlapsHorizontally = box.x < other.right - 1 && other.x < box.right - 1;
      const overlapsVertically = box.y < other.bottom - 1 && other.y < box.bottom - 1;
      expect(overlapsHorizontally && overlapsVertically).toBe(false);
    }
  }
  for (const box of controlBoxes) {
    expect(box.x).toBeGreaterThanOrEqual((composerBox?.x ?? 0) - 1);
    expect(box.right).toBeLessThanOrEqual(
      (composerBox?.x ?? 0) + (composerBox?.width ?? 0) + 1,
    );
  }
});

test("uploads an image and a document in chat, then sends both with the question", async ({ page }) => {
  const files: Array<Record<string, unknown>> = [];
  let uploads = 0;
  let requestBody: Record<string, unknown> | null = null;
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/skills") return json(route, { enabled: true, status: "ready", items: browserSkills() });
    if (url.pathname === "/api/me/preferences") return json(route, browserPreferences());
    if (url.pathname === "/api/me") return json(route, browserUser());
    if (url.pathname === "/api/models") return json(route, { items: browserModels() });
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      return json(route, { items: [browserConversation("Direct upload")], next_cursor: null });
    }
    if (url.pathname === "/api/conversations/" + CONVERSATION_ID + "/messages") {
      return json(route, { items: [], next_cursor: null });
    }
    if (url.pathname === "/api/files" && request.method() === "GET") {
      const listing = browserFileListing([]);
      return json(route, {
        ...listing,
        items: files,
        limits: { ...listing.limits, allowed_extensions: [".png", ".txt"] },
      });
    }
    if (url.pathname === "/api/files" && request.method() === "POST") {
      uploads += 1;
      const image = uploads === 1;
      const id = image ? "file_chat_image" : "file_chat_notes";
      const filename = image ? "diagram.png" : "notes.txt";
      const row = {
        ...browserFile(id, filename, 12),
        kind: image ? "image" : "text",
        mime: image ? "image/png" : "text/plain",
      };
      files.push(row);
      return json(route, row);
    }
    if (url.pathname === "/api/files/file_chat_image" || url.pathname === "/api/files/file_chat_notes") {
      return json(route, files.find((file) => file.id === url.pathname.slice("/api/files/".length)));
    }
    if (url.pathname === "/api/files/file_chat_image/image") {
      return route.fulfill({
        status: 200,
        contentType: "image/svg+xml",
        body: '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360"><rect width="640" height="360" fill="#3499fa"/></svg>',
      });
    }
    if (url.pathname === "/api/agent") {
      requestBody = request.postDataJSON() as Record<string, unknown>;
      await route.fulfill({ status: 200, contentType: "text/event-stream", body: aguiStream(canonicalBrowserEvents()) });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./");
  await page.getByRole("button", { name: "Add files", exact: true }).click();
  const input = page.getByLabel("Choose a file from your device");
  await input.setInputFiles({ name: "diagram.png", mimeType: "image/png", buffer: Buffer.from("image") });
  await expect(page.getByRole("button", { name: "Remove attachment diagram.png" })).toBeVisible();
  await page.getByRole("button", { name: "Add files", exact: true }).click();
  await input.setInputFiles({ name: "notes.txt", mimeType: "text/plain", buffer: Buffer.from("notes") });
  await expect(page.getByRole("button", { name: "Remove attachment notes.txt" })).toBeVisible();

  const composer = page.getByRole("textbox", { name: "Ask Audrey" });
  await composer.fill("What do these show?");
  await composer.press("Enter");
  await expect(page.getByText("Canonical mode answer.")).toBeVisible();
  expect(requestBody).toMatchObject({
    threadId: CONVERSATION_ID,
    attachmentIds: ["file_chat_image", "file_chat_notes"],
  });
  const sentMessage = page.locator(".message-user").last();
  await expect(sentMessage.getByRole("img", { name: "diagram.png" })).toBeVisible();
  await expect(sentMessage.getByLabel("Attached file notes.txt")).toBeVisible();
  const sentAction = (requestBody?.messages as Array<Record<string, unknown>>)[0];
  expect(sentAction).not.toHaveProperty("attachments");
});

test("keeps a video question drafted until the chat upload is ready", async ({ page }) => {
  let videoStatus = "pending";
  let agentRequests = 0;
  let requestBody: Record<string, unknown> | null = null;
  const video = { ...browserFile("file_chat_video", "clip.mp4", 12), kind: "video", mime: "video/mp4" };
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/skills") return json(route, { enabled: true, status: "ready", items: browserSkills() });
    if (url.pathname === "/api/me/preferences") return json(route, browserPreferences());
    if (url.pathname === "/api/me") return json(route, browserUser());
    if (url.pathname === "/api/models") return json(route, { items: browserModels() });
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      return json(route, { items: [browserConversation("Video upload")], next_cursor: null });
    }
    if (url.pathname === "/api/conversations/" + CONVERSATION_ID + "/messages") {
      return json(route, { items: [], next_cursor: null });
    }
    if (url.pathname === "/api/files" && request.method() === "GET") {
      const listing = browserFileListing([]);
      return json(route, { ...listing, limits: { ...listing.limits, allowed_extensions: [".mp4"] } });
    }
    if (url.pathname === "/api/files" && request.method() === "POST") {
      return json(route, { ...video, status: "pending" });
    }
    if (url.pathname === "/api/files/file_chat_video") {
      return json(route, { ...video, status: videoStatus });
    }
    if (url.pathname === "/api/agent") {
      agentRequests += 1;
      requestBody = request.postDataJSON() as Record<string, unknown>;
      await route.fulfill({ status: 200, contentType: "text/event-stream", body: aguiStream(canonicalBrowserEvents()) });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./");
  await page.getByRole("button", { name: "Add files", exact: true }).click();
  await page.getByLabel("Choose a file from your device")
    .setInputFiles({ name: "clip.mp4", mimeType: "video/mp4", buffer: Buffer.from("video") });
  await expect(page.getByText(/clip.mp4 is processing/)).toBeVisible();
  const composer = page.getByRole("textbox", { name: "Ask Audrey" });
  await composer.fill("Summarize this clip.");
  await composer.press("Enter");
  await expect(composer).toHaveValue("Summarize this clip.");
  expect(agentRequests).toBe(0);
  videoStatus = "ready";
  await expect(page.getByText(/clip.mp4 is processing/)).toHaveCount(0, { timeout: 10000 });
  await composer.press("Enter");
  await expect(page.getByText("Canonical mode answer.")).toBeVisible();
  expect(agentRequests).toBe(1);
  expect(requestBody).toMatchObject({ attachmentIds: ["file_chat_video"] });
});

test("attaches an owner file through the minimized AG-UI request", async ({ page }) => {
  let requestBody: Record<string, unknown> | null = null;
  const existingMessages = [
    {
      id: "msg_attached_user",
      run_id: "run_attached",
      sequence: 1,
      role: "user",
      status: "completed",
      content: "Review my notes.",
      created_at: "2026-09-07T00:00:00Z",
      updated_at: "2026-09-07T00:00:00Z",
      attachments: [
        {
          id: "file_existing",
          filename: "field-notes.txt",
          mime: "text/plain",
          kind: "text",
          bytes: 42,
        },
        {
          id: "file_saved_image",
          filename: "saved-diagram.png",
          mime: "image/png",
          kind: "image",
          bytes: 100,
        },
      ],
    },
    {
      id: "msg_attached_assistant",
      run_id: "run_attached",
      sequence: 2,
      role: "assistant",
      status: "completed",
      content: "I reviewed them.",
      created_at: "2026-09-07T00:00:01Z",
      updated_at: "2026-09-07T00:00:01Z",
      attachments: [],
    },
  ];
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/skills") return json(route, { enabled: true, status: "ready", items: browserSkills() });
    if (url.pathname === "/api/me/preferences") {
      await json(route, browserPreferences());
      return;
    }
    if (url.pathname === "/api/me") {
      await json(route, browserUser());
      return;
    }
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      await json(route, { items: [browserConversation("Attached notes")], next_cursor: null });
      return;
    }
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}/messages`) {
      await json(route, { items: existingMessages, next_cursor: null });
      return;
    }
    if (url.pathname === "/api/files" && request.method() === "GET") {
      await json(route, {
        ...browserFileListing([browserFile("file_existing", "field-notes.txt", 42)], 1),
        items: [
          browserFile("file_existing", "field-notes.txt", 42),
          { ...browserFile("file_image_one", "portrait-one.png", 100), kind: "image", mime: "image/png" },
          { ...browserFile("file_image_two", "portrait-two.png", 100), kind: "image", mime: "image/png" },
        ],
      });
      return;
    }
    if (url.pathname === "/api/files/file_saved_image/image") {
      return route.fulfill({
        status: 200,
        contentType: "image/svg+xml",
        body: '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="450"><rect width="800" height="450" fill="#10223b"/></svg>',
      });
    }
    if (url.pathname === "/api/agent") {
      requestBody = request.postDataJSON() as Record<string, unknown>;
      await route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        body: aguiStream(canonicalBrowserEvents()),
      });
      return;
    }
    if (url.pathname === "/api/models") {
      await json(route, { items: browserModels() });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./");
  const savedQuestion = page.locator(".message-user").first();
  await expect(savedQuestion.getByLabel("Attached file field-notes.txt")).toBeVisible();
  await expect(savedQuestion.getByRole("img", { name: "saved-diagram.png" })).toBeVisible();
  await page.getByRole("button", { name: "Add files", exact: true }).click();
  const picker = page.getByRole("region", { name: "Choose attachments" });
  await picker.getByRole("button", { name: /field-notes\.txt/ }).click();
  await picker.getByRole("button", { name: /portrait-one\.png/ }).click();
  await expect(picker).toContainText("1/1 images");
  await expect(picker.getByRole("button", { name: /portrait-two\.png/ })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Remove attachment field-notes.txt" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Remove attachment portrait-one.png" })).toBeVisible();

  const composer = page.getByRole("textbox", { name: "Ask Audrey" });
  await composer.fill("Use the attached notes again.");
  await composer.press("Enter");

  await expect(page.getByText("Canonical mode answer.")).toBeVisible();
  expect(requestBody).toMatchObject({
    threadId: CONVERSATION_ID,
    attachmentIds: ["file_existing", "file_image_one"],
  });
  expect(requestBody?.messages).toHaveLength(1);
  await expect(page.getByRole("button", { name: "Remove attachment field-notes.txt" })).toHaveCount(0);
});

test("manages owner-bound files without a browser bearer token", async ({ page }) => {
  let files = [browserFile("file_existing", "field-notes.txt", 42)];
  const authorizationHeaders: Array<string | undefined> = [];
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/skills") {
      await json(route, { enabled: true, status: "ready", items: browserSkills() });
      return;
    }
    authorizationHeaders.push(request.headers().authorization);
    if (url.pathname === "/api/me/preferences") {
      await json(route, browserPreferences());
      return;
    }
    if (url.pathname === "/api/me") {
      await json(route, browserUser());
      return;
    }
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      await json(route, { items: [browserConversation("Browser smoke")], next_cursor: null });
      return;
    }
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}/messages`) {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/files" && request.method() === "GET") {
      await json(route, browserFileListing(files));
      return;
    }
    if (url.pathname === "/api/files" && request.method() === "POST") {
      files = [...files, browserFile("file_uploaded", "new-notes.txt", 12)];
      await json(route, {
        id: "file_uploaded",
        filename: "new-notes.txt",
        mime: "text/plain",
        bytes: 12,
        kind: "text",
        chunks: 1,
        status: "ready",
      });
      return;
    }
    if (url.pathname === "/api/files/file_uploaded" && request.method() === "DELETE") {
      files = files.filter(({ id }) => id !== "file_uploaded");
      await json(route, { id: "file_uploaded", deleted: true, pending_cleanup: false });
      return;
    }
    if (url.pathname === "/api/models") {
      await json(route, { items: browserModels() });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./");
  await page.getByRole("button", { name: "Add files to My Files", exact: true }).click();
  const chooserOpened = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: "Quick add files", exact: true }).click();
  await (await chooserOpened).setFiles({
    name: "new-notes.txt",
    mimeType: "text/plain",
    buffer: Buffer.from("native bytes"),
  });
  const dialog = page.getByRole("dialog", { name: "Your files" });
  await expect(dialog).toBeVisible();
  await expect(dialog.getByText("field-notes.txt")).toBeVisible();
  await expect(dialog.locator(".file-list").getByText("new-notes.txt", { exact: true })).toBeVisible();

  await dialog.getByRole("button", { name: "Delete new-notes.txt" }).click();
  const confirmDelete = dialog.getByRole("button", { name: "Confirm delete new-notes.txt" });
  await expect(confirmDelete).toHaveText("✓");
  await confirmDelete.click();
  await expect(dialog.locator(".file-list").getByText("new-notes.txt")).toHaveCount(0);
  expect(authorizationHeaders.every((value) => value === undefined)).toBe(true);
});

test("browses files by name, source link, kind, status, and sort order", async ({ page }) => {
  const files = [
    { ...browserFile("file_alpha", "Alpha.txt", 10), uploaded_at: "2026-09-01T00:00:00Z" },
    { ...browserFile("file_photo", "photo.png", 20), uploaded_at: "2026-09-03T00:00:00Z", kind: "image" as const, mime: "image/png" },
    { ...browserFile("file_clip", "clip.mp4", 30), uploaded_at: "2026-09-04T00:00:00Z", kind: "video" as const, mime: "video/mp4", status: "fetching", source_url: "https://www.youtube.com/watch?v=clip42" },
    { ...browserFile("file_broken", "Broken.pdf", 40), uploaded_at: "2026-09-02T00:00:00Z", status: "failed" },
  ];

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/skills") {
      await json(route, { enabled: true, status: "ready", items: browserSkills() });
      return;
    }
    if (url.pathname === "/api/me/preferences") {
      await json(route, browserPreferences());
      return;
    }
    if (url.pathname === "/api/me") {
      await json(route, browserUser());
      return;
    }
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      await json(route, { items: [browserConversation("Browse files")], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/conversations/" + CONVERSATION_ID + "/messages") {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/files" && request.method() === "GET") {
      await json(route, {
        ...browserFileListing([]),
        server_time: "2026-09-04T00:02:03Z",
        items: files,
      });
      return;
    }
    if (url.pathname === "/api/models") {
      await json(route, { items: browserModels() });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./");
  await openFilesFromTopbar(page);
  const dialog = page.getByRole("dialog", { name: "Your files" });
  const names = dialog.getByRole("button", { name: /^Preview / });
  const search = dialog.getByRole("searchbox", { name: "Search files" });
  const videoFolder = dialog.getByRole("button", { name: "Videos (1)" });
  const status = dialog.getByRole("combobox", { name: "Status" });
  const sort = dialog.getByRole("combobox", { name: "Sort by" });

  await expect(names).toHaveText(["clip.mp4", "photo.png", "Broken.pdf", "Alpha.txt"]);
  await expect(dialog.getByText("Downloading · 2m 03s elapsed")).toBeVisible();
  await dialog.locator(".file-upload-limits summary").click();
  await expect(dialog.locator(".file-upload-hint")).toContainText("Up to 2.0 GB per file.");
  await expect(dialog.locator(".file-upload-hint")).toContainText("Supported: .txt.");
  const linkForm = dialog.locator(".file-url-form");
  const deviceZone = dialog.getByRole("region", { name: "Drop files to upload" });
  const addFiles = dialog.getByRole("button", { name: "Add files", exact: true });
  const videoLink = dialog.getByLabel("Paste a video link");
  await expect(addFiles).toBeVisible();
  await expect(videoLink).toBeVisible();
  const addBounds = (await addFiles.boundingBox())!;
  const videoBounds = (await videoLink.boundingBox())!;
  expect(addBounds.x + addBounds.width).toBeLessThan(videoBounds.x);
  expect(Math.abs(addBounds.y - videoBounds.y)).toBeLessThan(1);
  await dialog.getByLabel("Paste a video link").fill(
    "https://www.youtube.com/watch?v=clip42&list=" + "long-video-playlist".repeat(12),
  );
  expect(await dialog.evaluate((element) => element.scrollWidth <= element.clientWidth)).toBe(true);
  await dialog.locator(".file-upload-limits summary").click();
  const photoRow = dialog.locator(".file-list li").filter({ hasText: "photo.png" });
  await expect(photoRow.locator(".file-row-meta")).toContainText("Image · 20 B · 1 chunk");
  await expect(photoRow.locator("time")).toHaveAttribute("title", "2026-09-03T00:00:00Z");
  await sort.selectOption("name-asc");
  await expect(names).toHaveText(["Alpha.txt", "Broken.pdf", "clip.mp4", "photo.png"]);
  await search.fill("PHOTO");
  await expect(names).toHaveText(["photo.png"]);
  await expect(dialog.locator(".file-browser-result")).toContainText("Showing 1 of 4 files");

  await videoFolder.click();
  await expect(dialog.getByText("No files match these filters.")).toBeVisible();
  await dialog.getByRole("button", { name: "Clear filters" }).click();
  await expect(names).toHaveText(["clip.mp4", "photo.png", "Broken.pdf", "Alpha.txt"]);
  await expect(sort).toHaveValue("newest");

  await status.selectOption("active");
  await search.fill("clip42");
  await expect(names).toHaveText(["clip.mp4"]);
  await status.selectOption("failed");
  await expect(dialog.getByText("No files match these filters.")).toBeVisible();
  await search.clear();
  await expect(names).toHaveText(["Broken.pdf"]);

  await page.setViewportSize({ width: 390, height: 667 });
  const phoneLinkBounds = (await linkForm.boundingBox())!;
  const phoneDeviceBounds = (await deviceZone.boundingBox())!;
  expect(phoneDeviceBounds.y + phoneDeviceBounds.height).toBeLessThanOrEqual(phoneLinkBounds.y + 1);
  expect(Math.abs(phoneLinkBounds.width - phoneDeviceBounds.width)).toBeLessThan(1);
  await expect(addFiles).toBeInViewport();
  await expect(videoLink).toBeInViewport();
  expect(await dialog.evaluate((element) => element.scrollWidth <= element.clientWidth)).toBe(true);
  await dialog.getByText("Broken.pdf").scrollIntoViewIfNeeded();
  const visibleOnPhone = await dialog.getByText("Broken.pdf").evaluate((element) => {
    const bounds = element.getBoundingClientRect();
    return bounds.top >= 0 && bounds.bottom <= window.innerHeight;
  });
  expect(visibleOnPhone).toBe(true);
});

test("uploads dropped and picked batches while isolating per-file failures", async ({ page }) => {
  let files: ReturnType<typeof browserFile>[] = [];
  const postedNames: string[] = [];
  const authorizationHeaders: Array<string | undefined> = [];

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/skills") {
      await json(route, { enabled: true, status: "ready", items: browserSkills() });
      return;
    }
    authorizationHeaders.push(request.headers().authorization);
    if (url.pathname === "/api/me/preferences") {
      await json(route, browserPreferences());
      return;
    }
    if (url.pathname === "/api/me") {
      await json(route, browserUser());
      return;
    }
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      await json(route, { items: [browserConversation("Batch files")], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/conversations/" + CONVERSATION_ID + "/messages") {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/files" && request.method() === "GET") {
      await json(route, browserFileListing(files));
      return;
    }
    if (url.pathname === "/api/files" && request.method() === "POST") {
      const name = /filename="([^"]+)"/.exec(request.postData() ?? "")?.[1] ?? "";
      postedNames.push(name);
      if (name === "second.txt") {
        await route.fulfill({
          status: 413,
          contentType: "application/json",
          body: JSON.stringify({ detail: "quota exceeded" }),
        });
        return;
      }
      files = [...files, browserFile("file_" + postedNames.length, name, 5)];
      await json(route, {
        id: "file_" + postedNames.length,
        filename: name,
        mime: "text/plain",
        bytes: 5,
        kind: "text",
        chunks: 1,
        status: "ready",
      });
      return;
    }
    if (url.pathname === "/api/models") {
      await json(route, { items: browserModels() });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./");
  await openFilesFromTopbar(page);
  const dialog = page.getByRole("dialog", { name: "Your files" });
  const addFiles = dialog.getByRole("button", { name: "Add files", exact: true });
  await expect(addFiles).toBeEnabled();
  await page.evaluate(() => {
    const zone = document.querySelector(".file-drop-zone");
    if (!zone) throw new Error("Missing file drop zone");
    const transfer = new DataTransfer();
    transfer.items.add(new File(["first"], "first.txt", { type: "text/plain" }));
    transfer.items.add(new File(["bad"], "blocked.exe", { type: "application/octet-stream" }));
    zone.dispatchEvent(new DragEvent("drop", { bubbles: true, cancelable: true, dataTransfer: transfer }));
  });

  await expect(dialog.getByRole("list", { name: "Upload results" })).toContainText("first.txt: uploaded");
  await expect(dialog.getByRole("list", { name: "Upload results" })).toContainText("blocked.exe: skipped");
  await expect(dialog.getByText("first.txt", { exact: true })).toBeVisible();

  const chooserOpened = page.waitForEvent("filechooser");
  await addFiles.click();
  await (await chooserOpened).setFiles([
    { name: "second.txt", mimeType: "text/plain", buffer: Buffer.from("second") },
    { name: "third.txt", mimeType: "text/plain", buffer: Buffer.from("third") },
  ]);
  await expect(dialog.getByRole("list", { name: "Upload results" })).toContainText("second.txt: failed — quota exceeded");
  await expect(dialog.getByRole("list", { name: "Upload results" })).toContainText("third.txt: uploaded");
  await expect(dialog.locator(".file-list").getByText("second.txt", { exact: true })).toHaveCount(0);
  await expect(dialog.getByText("third.txt", { exact: true })).toBeVisible();
  expect(postedNames).toEqual(["first.txt", "second.txt", "third.txt"]);
  expect(authorizationHeaders.every((value) => value === undefined)).toBe(true);
});

test("inspects owner documents and images inside Files", async ({ page }) => {
  const documentFile = browserFile("file_document", "notes.txt", 17);
  const imageFile = { ...browserFile("file_image", "drawing.png", 42), kind: "image", mime: "image/png" };
  const previewCalls: string[] = [];
  const authorizationHeaders: Array<string | undefined> = [];
  const pixel = Buffer.from(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScL/nwAAAABJRU5ErkJggg==",
    "base64",
  );

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    authorizationHeaders.push(request.headers().authorization);
    if (url.pathname === "/api/skills") return json(route, { enabled: true, status: "ready", items: browserSkills() });
    if (url.pathname === "/api/me/preferences") {
      await json(route, browserPreferences());
      return;
    }
    if (url.pathname === "/api/me") {
      await json(route, browserUser());
      return;
    }
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      await json(route, { items: [browserConversation("File previews")], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/conversations/" + CONVERSATION_ID + "/messages") {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/files" && request.method() === "GET") {
      await json(route, { ...browserFileListing([]), items: [documentFile, imageFile] });
      return;
    }
    if (url.pathname === "/api/files/file_document/text") {
      previewCalls.push(url.pathname + url.search);
      const offset = Number(url.searchParams.get("offset") ?? 0);
      await json(route, {
        id: "file_document",
        text: offset === 0 ? "First " : "page.",
        offset,
        next_offset: offset === 0 ? 6 : null,
        total_chars: 11,
      });
      return;
    }
    if (url.pathname === "/api/files/file_image/image") {
      previewCalls.push(url.pathname);
      await route.fulfill({ status: 200, contentType: "image/png", body: pixel });
      return;
    }
    if (url.pathname === "/api/models") {
      await json(route, { items: browserModels() });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./");
  await openFilesFromTopbar(page);
  const dialog = page.getByRole("dialog", { name: "Your files" });
  await dialog.getByRole("button", { name: "View document text for notes.txt" }).click();
  await dialog.getByRole("button", { name: "Transcript", exact: true }).click();
  await expect(dialog.locator(".file-artifact-text")).toHaveText("First ");
  await dialog.getByRole("button", { name: "Load more" }).click();
  await expect(dialog.locator(".file-artifact-text")).toHaveText("First page.");
  await dialog.getByRole("button", { name: "← All files" }).click();
  await dialog.getByRole("button", { name: "View image for drawing.png" }).click();
  const image = dialog.getByRole("img", { name: "Preview of drawing.png" });
  await expect(image).toBeVisible();
  await expect.poll(() => image.evaluate((element) => (element as HTMLImageElement).naturalWidth))
    .toBeGreaterThan(0);
  expect(previewCalls).toEqual([
    "/api/files/file_document/text?offset=0",
    "/api/files/file_document/text?offset=6",
    "/api/files/file_image/image",
  ]);
  expect(authorizationHeaders.every((value) => value === undefined)).toBe(true);
});

test("reads paged video text inside Files without a browser bearer token", async ({ page }) => {
  const video = {
    ...browserFile("file_video", "walkthrough.mp4", 1024),
    kind: "video",
    mime: "video/mp4",
    summary: "Brief listing summary.",
  };
  const artifactCalls: string[] = [];
  const authorizationHeaders: Array<string | undefined> = [];

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    authorizationHeaders.push(request.headers().authorization);
    if (url.pathname === "/api/skills") return json(route, { enabled: true, status: "ready", items: browserSkills() });
    if (url.pathname === "/api/me/preferences") {
      await json(route, browserPreferences());
      return;
    }
    if (url.pathname === "/api/me") {
      await json(route, browserUser());
      return;
    }
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      await json(route, { items: [browserConversation("Video text")], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/conversations/" + CONVERSATION_ID + "/messages") {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/files" && request.method() === "GET") {
      await json(route, { ...browserFileListing([]), items: [video] });
      return;
    }
    if (url.pathname.startsWith("/api/files/file_video/artifacts/")) {
      artifactCalls.push(url.pathname + url.search);
      const kind = url.pathname.split("/").at(-1);
      const offset = Number(url.searchParams.get("offset") ?? 0);
      const text = kind === "summary" ? "Full stored summary." :
        kind === "transcript" ? (offset === 0 ? "[00:01] Hello\n" : "[00:02] World") : "";
      await json(route, {
        id: "file_video",
        artifact: kind,
        text,
        offset,
        next_offset: kind === "transcript" && offset === 0 ? 14 : null,
        total_chars: kind === "summary" ? 20 : kind === "transcript" ? 27 : 0,
      });
      return;
    }
    if (url.pathname === "/api/models") {
      await json(route, { items: browserModels() });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./");
  await openFilesFromTopbar(page);
  const dialog = page.getByRole("dialog", { name: "Your files" });
  await dialog.getByRole("button", { name: "View video text for walkthrough.mp4" }).click();
  await expect(dialog.locator(".file-artifact-text")).toHaveText("Full stored summary.");
  await dialog.getByRole("button", { name: "Transcript", exact: true }).click();
  await expect(dialog.locator(".file-artifact-text")).toHaveText("[00:01] Hello\n");
  await dialog.getByRole("button", { name: "Load more" }).click();
  await expect(dialog.locator(".file-artifact-text")).toHaveText("[00:01] Hello\n[00:02] World");
  await dialog.getByRole("button", { name: "Visual notes" }).click();
  await expect(dialog.getByText("No visual notes are available for this video.")).toBeVisible();
  await dialog.getByRole("button", { name: "← All files" }).click();
  await expect(dialog.getByText("walkthrough.mp4")).toBeVisible();
  expect(artifactCalls).toEqual([
    "/api/files/file_video/artifacts/summary?offset=0",
    "/api/files/file_video/artifacts/transcript?offset=0",
    "/api/files/file_video/artifacts/transcript?offset=14",
    "/api/files/file_video/artifacts/visual?offset=0",
  ]);
  expect(authorizationHeaders.every((value) => value === undefined)).toBe(true);
});

test("queues a video link through native files and follows its summary", async ({ page }) => {
  const sourceUrl = "https://www.youtube.com/watch?v=video123";
  let video: Record<string, unknown> | null = null;
  let submitted: Record<string, unknown> | null = null;
  const authorizationHeaders: Array<string | undefined> = [];

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/skills") {
      await json(route, { enabled: true, status: "ready", items: browserSkills() });
      return;
    }
    authorizationHeaders.push(request.headers().authorization);
    if (url.pathname === "/api/me/preferences") {
      await json(route, browserPreferences());
      return;
    }
    if (url.pathname === "/api/me") {
      await json(route, browserUser());
      return;
    }
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      await json(route, { items: [browserConversation("Video")], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/conversations/" + CONVERSATION_ID + "/messages") {
      await json(route, { items: [], next_cursor: null });
      return;
    }
    if (url.pathname === "/api/files" && request.method() === "GET") {
      await json(route, { ...browserFileListing([]), items: video ? [video] : [] });
      return;
    }
    if (url.pathname === "/api/files/from-url" && request.method() === "POST") {
      submitted = request.postDataJSON() as Record<string, unknown>;
      video = {
        ...browserFile("file_video", "video123", 0),
        kind: "video",
        mime: "",
        status: "fetching",
        source_url: sourceUrl,
        fetch_downloaded_bytes: 10 * 1024 * 1024,
        fetch_total_bytes: 20 * 1024 * 1024,
      };
      await json(route, {
        id: "file_video",
        filename: "video123",
        mime: "",
        bytes: 0,
        kind: "video",
        chunks: 0,
        status: "fetch_pending",
      });
      return;
    }
    if (url.pathname === "/api/files/file_video/artifacts/summary") {
      const text = "A short overview of the Audrey launch video.";
      await json(route, {
        id: "file_video",
        artifact: "summary",
        text,
        offset: 0,
        next_offset: null,
        total_chars: text.length,
      });
      return;
    }
    if (url.pathname === "/api/models") {
      await json(route, { items: browserModels() });
      return;
    }
    await route.abort("failed");
  });

  await page.goto("./");
  await openFilesFromTopbar(page);
  const dialog = page.getByRole("dialog", { name: "Your files" });
  await dialog.getByLabel("Paste a video link").fill("  " + sourceUrl + "  ");
  await dialog.getByRole("button", { name: "Add video" }).click();

  await expect(dialog.getByText("Video added. Follow download and processing progress in the list below.")).toBeVisible();
  await expect(dialog.getByText(/Downloading 50%/)).toBeVisible();
  await expect(dialog.getByRole("link", { name: "Source" })).toHaveAttribute("href", sourceUrl);
  expect(submitted).toEqual({ url: sourceUrl });

  video = {
    ...video,
    filename: "Audrey launch.mp4",
    mime: "video/mp4",
    bytes: 20 * 1024 * 1024,
    status: "ready",
    summary: "A short overview of the Audrey launch video.",
    transcript_source: "auto_captions",
  };
  await page.evaluate(() => document.dispatchEvent(new Event("visibilitychange")));
  await expect(dialog.getByText("Audrey launch.mp4")).toBeVisible();
  await expect(dialog.locator(".file-list li").filter({ hasText: "Audrey launch.mp4" }))
    .toContainText("auto-captions");
  await dialog.getByRole("button", { name: "View video text for Audrey launch.mp4" }).click();
  await expect(dialog.locator(".file-artifact-text"))
    .toHaveText("A short overview of the Audrey launch video.");
  expect(authorizationHeaders.every((value) => value === undefined)).toBe(true);
});

test("keeps file tool summaries on each answer with progress hidden and after reload", async ({ page }) => {
  const messages: Array<Record<string, unknown>> = [];
  let turn = 0;
  await mockAudreyApi(page, async (route) => {
    turn += 1;
    const runId = `run_file_${turn}`;
    const messageId = `msg_file_${turn}`;
    const answer = `Video answer ${turn}.`;
    const tools = Array.from({ length: turn === 1 ? 3 : 1 }, (_, index) => ({
      id: `tool_file_${turn}_${index}`,
      name: "get_file_text",
      status: "succeeded",
      arguments: { file_id: "file_video", artifact: "transcript" },
      result: { status: "succeeded", sourceCount: 1 },
      error_code: "",
    }));
    const sources = [
      { id: "video_transcript", title: "Retirement video — transcript", url: "" },
      { id: "video_visual", title: "Retirement video — visual notes", url: "" },
    ];
    const models = [{ model: "qwen3.8:latest", calls: 1 }];
    messages.push({
      id: `msg_file_user_${turn}`, run_id: runId, sequence: messages.length + 1,
      role: "user", status: "completed", content: `Video question ${turn}`,
      created_at: "2026-10-07T00:00:00Z", updated_at: "2026-10-07T00:00:00Z",
    }, {
      id: messageId, run_id: runId, sequence: messages.length + 2,
      role: "assistant", status: "completed", content: answer,
      created_at: "2026-10-07T00:00:01Z", updated_at: "2026-10-07T00:00:01Z",
      sources, models, tool_calls: tools,
    });
    await route.fulfill({
      status: 200,
      contentType: "text/event-stream",
      body: aguiStream([
        { type: "RUN_STARTED", threadId: CONVERSATION_ID, runId },
        { type: "TEXT_MESSAGE_START", messageId, role: "assistant" },
        { type: "CUSTOM", name: "audrey.model.used", value: { model: models[0].model } },
        ...sources.map((source) => ({
          type: "CUSTOM", name: "audrey.source.observed",
          value: { sourceId: source.id, title: source.title, url: source.url },
        })),
        ...tools.flatMap((tool) => [
          { type: "TOOL_CALL_START", toolCallId: tool.id, toolCallName: tool.name, parentMessageId: messageId },
          { type: "TOOL_CALL_ARGS", toolCallId: tool.id, delta: JSON.stringify(tool.arguments) },
          { type: "TOOL_CALL_END", toolCallId: tool.id },
          { type: "TOOL_CALL_RESULT", messageId: `result_${tool.id}`, toolCallId: tool.id, content: JSON.stringify(tool.result) },
        ]),
        { type: "TEXT_MESSAGE_CONTENT", messageId, delta: answer },
        { type: "TEXT_MESSAGE_END", messageId },
        { type: "RUN_FINISHED", threadId: CONVERSATION_ID, runId, outcome: { type: "success" } },
      ]),
    });
  }, messages, browserPreferences({ show_progress: false }));
  await page.goto("./");
  const composer = page.getByRole("textbox", { name: "Ask Audrey" });
  await composer.fill("Video question 1");
  await composer.press("Enter");
  const firstAnswer = page.locator(".message-assistant").filter({ hasText: "Video answer 1." });
  await expect(firstAnswer.locator(".saved-tools summary")).toHaveText("3 tool calls");
  await expect(firstAnswer.locator(".saved-models summary")).toHaveText("1 model");
  await expect(firstAnswer.locator(".saved-sources summary")).toHaveText("2 sources found");
  await expect(page.locator(".run-activity")).toHaveCount(0);
  await firstAnswer.locator(".saved-tools summary").click();
  await expect(firstAnswer.locator(".saved-tools")).toContainText("get_file_text × 3 · complete");
  await page.locator(".thread-header").click();
  await expect(firstAnswer.locator(".saved-tools")).not.toHaveAttribute("open", "");
  await composer.fill("Video question 2");
  await composer.press("Enter");
  const secondAnswer = page.locator(".message-assistant").filter({ hasText: "Video answer 2." });
  await expect(secondAnswer.locator(".saved-tools summary")).toHaveText("1 tool call");
  await expect(firstAnswer.locator(".saved-tools summary")).toHaveText("3 tool calls");
  expect(turn).toBe(2);
  await page.reload();
  await expect(firstAnswer.locator(".saved-tools summary")).toHaveText("3 tool calls");
  await expect(secondAnswer.locator(".saved-tools summary")).toHaveText("1 tool call");
  await firstAnswer.locator(".saved-tools summary").click();
  await expect(firstAnswer.locator(".saved-tools")).toContainText("get_file_text × 3 · complete");
  await expect(page.locator(".tool-activity")).toHaveCount(0);
  expect(turn).toBe(2);
});

test("shows observed sources with the saved assistant answer after reload", async ({ page }) => {
  const messages = canonicalBrowserTurn().map((message) => message.role === "assistant"
    ? { ...message, sources: [
      { id: "report", title: "Official report", url: "https://user:secret@example.org/report?token=private#section" },
      { id: "note", title: "Knowledge note", url: "javascript:alert(1)" },
    ] }
    : message);
  await mockAudreyApi(page, undefined, messages);
  await page.goto("./");
  const answer = page.locator(".message-assistant");
  await expect(answer.getByText("Canonical mode answer.")).toBeVisible();
  await answer.locator(".saved-sources summary").click();
  await expect(answer.getByText("Observed during this run; the answer may cite a different set.")).toBeVisible();
  await expect(answer.getByRole("link", { name: "Official report" }))
    .toHaveAttribute("href", "https://example.org/report");
  await expect(answer.getByText("Knowledge note")).toBeVisible();
  await expect(answer.getByRole("link")).toHaveCount(1);
  await page.locator(".thread-header").click();
  await expect(answer.locator(".saved-sources")).not.toHaveAttribute("open", "");
});

test("summarizes saved tool activity without restoring transcript cards", async ({ page }) => {
  const messages = canonicalBrowserTurn().map((message) => message.role === "assistant"
    ? { ...message, models: [
      { model: "qwen-router:latest", calls: 1 },
      { model: "qwen-writer:latest", calls: 2 },
    ], tool_calls: [
      {
        id: "tool_search", name: "web_search", status: "succeeded",
        arguments: { query: "annual report" },
        result: { status: "succeeded", elapsedMs: 14, contentBytes: 120, sourceCount: 1 },
        error_code: "",
      },
      {
        id: "tool_search_again", name: "web_search", status: "succeeded",
        arguments: { query: "quarterly report" },
        result: { status: "succeeded", elapsedMs: 10, contentBytes: 90, sourceCount: 1 },
        error_code: "",
      },
      {
        id: "tool_memory", name: "memory_store", status: "failed",
        arguments: { key: "preference", value: "[redacted]" },
        result: { error: "tool_failed", status: "failed" },
        error_code: "tool_failed",
      },
      {
        id: "tool_fetch", name: "web_fetch", status: "incomplete",
        arguments: { url: "https://example.org/report" },
        result: null,
        error_code: "",
      },
    ] }
    : message);
  await mockAudreyApi(page, undefined, messages);
  await page.goto("./");
  const answer = page.locator(".message-assistant");
  await expect(answer.getByText("Canonical mode answer.")).toBeVisible();
  await expect(answer.locator(".tool-activity")).toHaveCount(0);
  const savedModelSummary = answer.locator(".saved-models summary");
  const savedToolSummary = answer.locator(".saved-tools summary");
  await expect(savedModelSummary).toHaveText("2 models");
  await expect(savedToolSummary).toHaveText("4 tool calls");
  const savedModelSummaryBox = await savedModelSummary.boundingBox();
  const savedToolSummaryBox = await savedToolSummary.boundingBox();
  expect(savedModelSummaryBox).not.toBeNull();
  expect(savedToolSummaryBox).not.toBeNull();
  expect(savedToolSummaryBox?.x ?? 0)
    .toBeGreaterThan((savedModelSummaryBox?.x ?? 0) + (savedModelSummaryBox?.width ?? 0));
  await savedModelSummary.click();
  await expect(answer.locator(".saved-models")).toHaveAttribute("open", "");
  await expect(answer.locator(".saved-models")).toContainText("qwen-router:latest1 call");
  await expect(answer.locator(".saved-models")).toContainText("qwen-writer:latest2 calls");
  await expect(answer.getByText("web_search", { exact: true })).toBeHidden();
  await savedToolSummary.click();
  await expect(answer.locator(".saved-tools")).toHaveAttribute("open", "");
  await expect(answer.locator(".saved-models")).not.toHaveAttribute("open", "");
  await expect(answer.locator(".saved-tools li")).toHaveCount(3);
  await expect(answer.locator(".saved-tools")).toContainText("web_search × 2 · complete");
  await expect(answer.locator(".saved-tools")).toContainText("memory_store · failed");
  await expect(answer.locator(".saved-tools")).toContainText("web_fetch · incomplete");
  await page.locator(".thread-header").click();
  await expect(answer.locator(".saved-tools")).not.toHaveAttribute("open", "");
  await expect(answer).not.toContainText("annual report");
  await expect(answer).not.toContainText("quarterly report");
  await expect(answer).not.toContainText("private-memory-value");
  await expect(answer).not.toContainText("https://example.org/report");
});

test("copies complete answers and individual code blocks", async ({ page, context }) => {
  const savedContent = "Saved explanation.\n\n\x60\x60\x60python\nprint(\"saved\")\n\x60\x60\x60";
  const liveContent = "Live explanation.\n\n\x60\x60\x60javascript\nconsole.log(\"live\");\n\x60\x60\x60";
  const messages = canonicalBrowserTurn().map((message) => message.role === "assistant"
    ? { ...message, content: savedContent }
    : message);
  await context.grantPermissions(["clipboard-read", "clipboard-write"], {
    origin: "http://127.0.0.1:4173",
  });
  await mockAudreyApi(page, async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "text/event-stream",
      body: aguiStream([
        { type: "RUN_STARTED", timestamp: 1, threadId: CONVERSATION_ID, runId: "run_copy" },
        { type: "TEXT_MESSAGE_START", timestamp: 2, messageId: "msg_copy" },
        { type: "TEXT_MESSAGE_CONTENT", timestamp: 3, messageId: "msg_copy", delta: liveContent },
        { type: "TEXT_MESSAGE_END", timestamp: 4, messageId: "msg_copy" },
        {
          type: "RUN_FINISHED",
          timestamp: 5,
          threadId: CONVERSATION_ID,
          runId: "run_copy",
          outcome: { type: "success" },
        },
      ]),
    });
  }, messages);

  await page.goto("./");
  const savedAnswer = page.locator(".message-assistant").first();
  await savedAnswer.getByRole("button", { name: "Copy answer" }).click();
  await expect(savedAnswer.getByRole("button", { name: "Answer copied" })).toBeVisible();
  await expect.poll(() => page.evaluate(() => navigator.clipboard.readText()))
    .toContain("Saved explanation.");

  await savedAnswer.getByRole("button", { name: "Copy python code" }).click();
  await expect(savedAnswer.getByRole("button", { name: "python code copied" })).toBeVisible();
  await expect.poll(() => page.evaluate(() => navigator.clipboard.readText()))
    .toBe('print("saved")');

  const composer = page.getByRole("textbox", { name: "Ask Audrey" });
  await composer.fill("Show another code example");
  await composer.press("Enter");
  const liveAnswer = page.locator(".message-assistant").last();
  await expect(liveAnswer.getByText("Live explanation.")).toBeVisible();
  await liveAnswer.getByRole("button", { name: "Copy answer" }).click();
  await expect.poll(() => page.evaluate(() => navigator.clipboard.readText()))
    .toContain("Live explanation.");
  await liveAnswer.getByRole("button", { name: "Copy javascript code" }).click();
  await expect.poll(() => page.evaluate(() => navigator.clipboard.readText()))
    .toBe('console.log("live");');
});

test("retries a failed attached question as a fresh owner-bound turn", async ({ page }) => {
  const requests: Array<Record<string, unknown>> = [];
  const file = browserFile("file_retry_notes", "retry-notes.txt", 28);
  let fileStatus = "ready";
  let fileReads = 0;
  await mockAudreyApi(page, async (route) => {
    requests.push(route.request().postDataJSON() as Record<string, unknown>);
    const events = requests.length === 1
      ? [
        { type: "RUN_STARTED", timestamp: 1, threadId: CONVERSATION_ID, runId: "run_failed" },
        { type: "RUN_ERROR", timestamp: 2, code: "provider_error", message: "Run failed." },
      ]
      : canonicalBrowserEvents();
    await route.fulfill({
      status: 200,
      contentType: "text/event-stream",
      body: aguiStream(events),
    });
  });
  await page.route("**/api/files**", async (route) => {
    const url = new URL(route.request().url());
    if (url.pathname === "/api/files") return json(route, browserFileListing([file]));
    if (url.pathname === "/api/files/file_retry_notes") {
      fileReads += 1;
      return json(route, { ...file, status: fileStatus });
    }
    await route.abort("failed");
  });

  await page.goto("./");
  await page.getByRole("button", { name: "Add files", exact: true }).click();
  await page.getByRole("region", { name: "Choose attachments" })
    .getByRole("button", { name: /retry-notes\.txt/ }).click();
  const composer = page.getByRole("textbox", { name: "Ask Audrey" });
  await composer.fill("Summarize these notes.");
  await composer.press("Enter");

  const retry = page.getByRole("button", { name: "Retry last question" });
  await expect(retry).toBeVisible();
  await expect(page.getByText("Run failed", { exact: true })).toBeVisible();
  fileStatus = "failed";
  await retry.click();
  await expect(page.getByText(/Could not retry/)).toBeVisible();
  expect(requests).toHaveLength(1);
  fileStatus = "ready";
  await retry.click();
  await expect(page.getByText("Canonical mode answer.")).toBeVisible();
  expect(requests).toHaveLength(2);
  expect(fileReads).toBe(2);
  for (const body of requests) {
    expect(body).toMatchObject({
      threadId: CONVERSATION_ID,
      attachmentIds: ["file_retry_notes"],
    });
    expect(body.messages).toHaveLength(1);
    expect(body.messages).toEqual([
      expect.objectContaining({ role: "user", content: "Summarize these notes." }),
    ]);
  }
  await expect(retry).toHaveCount(0);
});

test("remounts a recovered answer as soon as the durable run finishes", async ({ page }) => {
  const agent = await installNavigableAgent(page);
  let status: "running" | "succeeded" = "running";
  const userMessage = {
    id: "msg_recovered_user", run_id: "run_recovered", sequence: 1,
    role: "user", status: "completed", content: "Finish after reload.",
    created_at: "2026-09-05T00:00:00Z", updated_at: "2026-09-05T00:00:00Z",
    attachments: [],
  };
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/skills") return json(route, { enabled: true, status: "ready", items: browserSkills() });
    if (url.pathname === "/api/me/preferences") return json(route, browserPreferences());
    if (url.pathname === "/api/me") return json(route, browserTester());
    if (url.pathname === "/api/models") return json(route, { items: browserModels() });
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      return json(route, { items: [browserConversation("Recovered answer")], next_cursor: null });
    }
    if (url.pathname === "/api/conversations/" + CONVERSATION_ID + "/messages") {
      return json(route, { items: [userMessage, {
        id: "msg_recovered_assistant", run_id: "run_recovered", sequence: 2,
        role: "assistant", status: status === "running" ? "in_progress" : "completed",
        content: status === "running" ? "" : "The recovered answer is now visible.",
        created_at: "2026-09-05T00:00:01Z", updated_at: "2026-09-05T00:00:01Z",
        attachments: [],
      }], next_cursor: null });
    }
    if (url.pathname === "/api/runs/run_recovered" && request.method() === "GET") {
      return json(route, {
        id: "run_recovered",
        conversation_id: CONVERSATION_ID,
        status,
      });
    }
    if (url.pathname === "/api/conversations/" + CONVERSATION_ID) {
      return json(route, browserConversation("Recovered answer"));
    }
    await route.abort("failed");
  });

  await page.goto("./");
  const recoveredStatus = page.getByRole("status", { name: "Audrey is answering" });
  await expect(recoveredStatus.locator(".recovered-run-orb")).toBeVisible();

  const composer = page.getByRole("textbox", { name: "Ask Audrey" });
  await composer.fill("Queue while recovering.");
  await composer.press("Enter");
  await expect(page.getByRole("region", { name: "Message queue" })).toContainText("Queue while recovering.");
  await composer.fill("Keep my draft.");
  await agent.expectSent();
  status = "succeeded";
  await page.evaluate(() => document.dispatchEvent(new Event("visibilitychange")));

  await expect(page.getByText("The recovered answer is now visible.")).toBeVisible();
  await expect(recoveredStatus).toHaveCount(0);
  await agent.expectSent("Queue while recovering.");
  await expect(composer).toHaveValue("Keep my draft.");
  await agent.finish();
  await expect(page.getByText("Background response survived navigation.")).toBeVisible();
  await expect(page.getByText("The recovered answer is now visible.")).toBeVisible();
  await expect(composer).toHaveValue("Keep my draft.");
  await expect(page.getByRole("button", { name: "Send message" })).toBeEnabled();
});

test("recovers a reloaded active attached run and retries after stopping it", async ({ page }) => {
  const file = browserFile("file_reload", "uploaded-notes.txt", 32);
  const userMessage = {
    id: "msg_reload_user", run_id: "run_reload", sequence: 3,
    role: "user", status: "completed", content: "Summarize the upload.",
    created_at: "2026-09-05T00:00:00Z", updated_at: "2026-09-05T00:00:00Z",
    attachments: [{ id: file.id, filename: file.filename, mime: file.mime, kind: file.kind, bytes: file.bytes }],
  };
  let status: "running" | "cancelled" = "running";
  let posts = 0;
  let attachmentIds: unknown = null;
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/me/preferences") return json(route, browserPreferences());
    if (url.pathname === "/api/me") return json(route, browserTester());
    if (url.pathname === "/api/models") return json(route, { items: browserModels() });
    if (url.pathname === "/api/skills") return json(route, { enabled: true, status: "ready", items: browserSkills() });
    if (url.pathname === "/api/conversations") {
      return json(route, { items: [browserConversation("Reloaded file chat")], next_cursor: null });
    }
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}/messages`) {
      if (!url.searchParams.has("cursor")) {
        return json(route, { items: canonicalBrowserTurn(), next_cursor: "latest" });
      }
      return json(route, { items: [userMessage, {
        id: "msg_reload_assistant", run_id: "run_reload", sequence: 4,
        role: "assistant", status: status === "running" ? "in_progress" : "incomplete",
        content: "", created_at: "2026-09-05T00:00:01Z", updated_at: "2026-09-05T00:00:01Z",
        attachments: [],
      }], next_cursor: null });
    }
    if (url.pathname === "/api/runs/run_reload" && request.method() === "GET") {
      return json(route, { id: "run_reload", conversation_id: CONVERSATION_ID, status });
    }
    if (url.pathname === "/api/runs/run_reload/cancel" && request.method() === "POST") {
      status = "cancelled";
      return json(route, { id: "run_reload", conversation_id: CONVERSATION_ID, status });
    }
    if (url.pathname === "/api/files/file_reload") return json(route, file);
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}`) {
      return json(route, browserConversation("Reloaded file chat"));
    }
    if (url.pathname === "/api/agent") {
      posts += 1;
      attachmentIds = (request.postDataJSON() as Record<string, unknown>).attachmentIds;
      return route.fulfill({
        status: 200, contentType: "text/event-stream", body: aguiStream([
          { type: "RUN_STARTED", threadId: CONVERSATION_ID, runId: "run_retry" },
          { type: "TEXT_MESSAGE_START", messageId: "msg_retry", role: "assistant" },
          { type: "TEXT_MESSAGE_CONTENT", messageId: "msg_retry", delta: "Retried file answer." },
          { type: "TEXT_MESSAGE_END", messageId: "msg_retry" },
          { type: "RUN_FINISHED", threadId: CONVERSATION_ID, runId: "run_retry", outcome: { type: "success" } },
        ]),
      });
    }
    await route.abort("failed");
  });
  await page.goto("./");
  const recoveredStatus = page.getByRole("status", { name: "Audrey is answering" });
  await expect(recoveredStatus).toBeVisible();
  await expect(recoveredStatus.locator(".recovered-run-orb")).toBeVisible();
  await expect(page.getByText("Audrey is still answering the previous question.")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Send message" })).toBeDisabled();
  await expect(page.getByRole("button", { name: "Retry last question" })).toHaveCount(0);
  await page.getByRole("button", { name: "Stop run" }).click();
  const retry = page.getByRole("button", { name: "Retry last question" });
  await expect(retry).toBeVisible();
  await retry.click();
  await expect(page.getByText("Retried file answer.")).toBeVisible();
  await expect(retry).toHaveCount(0);
  expect(posts).toBe(1);
  expect(attachmentIds).toEqual(["file_reload"]);
  await expect(page.getByText(/HTTP 409/)).toHaveCount(0);
});

test("keeps the workspace tabs centered and clickable beside the admin controls", async ({ page }) => {
  await mockAudreyApi(page, undefined, [], undefined, {
    ...browserTester(), display_name: "Alexandrietta Example", role: "admin", groups: ["users", "admins"],
  });
  await page.goto("./");
  const nav = page.getByRole("navigation", { name: "Workspaces" });
  const projects = nav.getByRole("link", { name: "Projects" });
  const tools = page.getByRole("group", { name: "Session controls" });
  for (const width of [1101, 1280, 1441]) {
    await page.setViewportSize({ width, height: 720 });
    await expect(tools.getByRole("button", { name: "Admin Panel" })).toBeVisible();
    const bounds = (await nav.boundingBox())!;
    expect(Math.abs(bounds.x + bounds.width / 2 - width / 2)).toBeLessThan(1);
    expect((await tools.boundingBox())!.x).toBeGreaterThanOrEqual(bounds.x + bounds.width);
    await projects.click({ trial: true });
    await nav.getByRole("button", { name: "Open Search" }).click({ trial: true });
  }
  await projects.click();
  await expect(page.getByRole("button", { name: "New project", exact: true })).toBeVisible();
});

test("matches the Project conversation action to New agent on desktop and mobile", async ({ page }) => {
  await mockAudreyApi(page);
  const project = { id: "proj_style", name: "Design sample", instructions: "",
    created_at: "2026-10-02T12:00:00Z", updated_at: "2026-10-02T12:00:00Z" };
  await page.route("**/api/projects**", (route) => {
    const path = new URL(route.request().url()).pathname;
    if (path === "/api/projects") return json(route, { items: [project], next_cursor: null });
    if (path.endsWith("/knowledge/text")) return json(route, { text: "", revision: "0".repeat(64), max_text_chars: 8000 });
    if (path.endsWith(project.id)) return json(route, project);
    return json(route, { items: [], next_cursor: null });
  });
  await page.route("**/api/agents?**", (route) => json(route, { items: [] }));
  await page.goto("./");
  const projectsLink = page.getByRole("navigation", { name: "Workspaces" }).getByRole("link", { name: "Projects" });
  await expect(projectsLink).toHaveAttribute("href", "/projects");
  await projectsLink.click();
  await page.getByRole("button", { name: project.name, exact: true }).click();
  await page.getByRole("tab", { name: "Agents" }).click();
  const typography = (element: Element) => {
    const { color, fontSize, fontWeight, letterSpacing, textTransform } = getComputedStyle(element);
    return { color, fontSize, fontWeight, letterSpacing, textTransform };
  };
  const agent = page.getByRole("button", { name: "New agent in Project" });
  const expected = await agent.evaluate(typography);
  const fill = await agent.evaluate((button) => getComputedStyle(button).backgroundImage);
  await page.getByRole("tab", { name: "Chats" }).click();
  const action = page.getByRole("button", { name: "New conversation in project" });
  for (const [width, text] of [[1366, "New conversation"], [390, "New chat"]] as const) {
    await page.setViewportSize({ width, height: 768 });
    const label = action.getByText(text, { exact: true });
    await expect(label).toBeVisible();
    await expect(action).toBeEnabled();
    await expect(action).toHaveCSS("opacity", "1");
    await expect(action).toHaveCSS("background-image", fill);
    expect(await label.evaluate(typography)).toEqual(expected);
    await page.getByRole("tabpanel", { name: "Chats" }).focus();
    await page.keyboard.press("Tab");
    await expect(action).toBeFocused();
    await expect(action).toHaveCSS("outline-style", "solid");
    await action.blur();
    await action.hover();
    await expect(action).not.toHaveCSS("box-shadow", "none");
  }
});

test("creates and manages a personal project without losing conversations or files", async ({ page }) => {
  const limits = {
    max_name_chars: 100,
    max_instructions_chars: 4000,
    max_files: 20,
  };
  const readyFiles = [
    browserFile("file_project_one", "operations.md", 128),
    browserFile("file_project_two", "support.md", 256),
  ];
  const projects: Array<Record<string, unknown>> = [];
  const conversations: Array<Record<string, unknown>> = [
    { ...browserConversation("Ordinary conversation"), project_id: null },
  ];
  const projectFiles = new Map<string, Array<Record<string, unknown>>>();
  let projectConversationSequence = 0;
  let releaseDelete = () => {};
  const deleteGate = new Promise<void>((resolve) => { releaseDelete = resolve; });
  let deleteRequests = 0;

  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    const method = request.method();
    if (url.pathname === "/api/me/preferences") return json(route, browserPreferences());
    if (url.pathname === "/api/me") return json(route, browserTester());
    if (url.pathname === "/api/models") return json(route, { items: browserModels() });
    if (url.pathname === "/api/skills") {
      return json(route, { enabled: true, status: "ready", items: [] });
    }
    if (url.pathname === "/api/files" && method === "GET") {
      return json(route, browserFileListing(readyFiles));
    }
    if (url.pathname === "/api/projects" && method === "GET") {
      return json(route, { items: projects, next_cursor: null, limits });
    }
    if (url.pathname === "/api/projects" && method === "POST") {
      const payload = request.postDataJSON() as { name: string; instructions: string };
      const project = {
        id: "proj_browser",
        name: payload.name,
        instructions: payload.instructions,
        created_at: "2026-10-02T12:00:00Z",
        updated_at: "2026-10-02T12:00:00Z",
      };
      projects.unshift(project);
      projectFiles.set(String(project.id), []);
      return json(route, project, 201);
    }
    if (/^\/api\/projects\/[^/]+\/knowledge\/text$/u.test(url.pathname)) {
      return json(route, { text: "", revision: "0".repeat(64), max_text_chars: 8000 });
    }
    const projectMatch = url.pathname.match(/^\/api\/projects\/([^/]+)$/u);
    if (projectMatch) {
      const projectId = decodeURIComponent(projectMatch[1]);
      const project = projects.find(({ id }) => id === projectId);
      if (!project) return json(route, { detail: "Project not found." }, 404);
      if (method === "PATCH") {
        Object.assign(project, request.postDataJSON(), { updated_at: "2026-10-02T12:01:00Z" });
        return json(route, project);
      }
      if (method === "DELETE") {
        deleteRequests += 1;
        await deleteGate;
        projects.splice(projects.indexOf(project), 1);
        for (const conversation of conversations) {
          if (conversation.project_id === projectId) conversation.project_id = null;
        }
        projectFiles.delete(projectId);
        return route.fulfill({ status: 204 });
      }
      return json(route, project);
    }
    const projectConversationMatch = url.pathname.match(
      /^\/api\/projects\/([^/]+)\/conversations$/u,
    );
    if (projectConversationMatch) {
      const projectId = decodeURIComponent(projectConversationMatch[1]);
      if (method === "POST") {
        projectConversationSequence += 1;
        const conversation = {
          ...browserConversation("New conversation"),
          id: `con_project_${projectConversationSequence}`,
          project_id: projectId,
          last_message_at: `2026-10-02T12:0${projectConversationSequence}:00Z`,
        };
        conversations.unshift(conversation);
        return json(route, conversation, 201);
      }
      return json(route, {
        items: conversations.filter(({ project_id }) => project_id === projectId),
        next_cursor: null,
      });
    }
    const projectFilesMatch = url.pathname.match(/^\/api\/projects\/([^/]+)\/files$/u);
    if (projectFilesMatch) {
      const projectId = decodeURIComponent(projectFilesMatch[1]);
      const selected = projectFiles.get(projectId) ?? [];
      if (method === "POST") {
        const payload = request.postDataJSON() as { file_id: string };
        const file = readyFiles.find(({ id }) => id === payload.file_id)!;
        const relation = { ...file, added_at: "2026-10-02T12:02:00Z" };
        selected.push(relation);
        projectFiles.set(projectId, selected);
        return json(route, relation, 201);
      }
      return json(route, { items: selected, limits });
    }
    const projectFileMatch = url.pathname.match(
      /^\/api\/projects\/([^/]+)\/files\/([^/]+)$/u,
    );
    if (projectFileMatch && method === "DELETE") {
      const projectId = decodeURIComponent(projectFileMatch[1]);
      const fileId = decodeURIComponent(projectFileMatch[2]);
      projectFiles.set(
        projectId,
        (projectFiles.get(projectId) ?? []).filter(({ id }) => id !== fileId),
      );
      return route.fulfill({ status: 204 });
    }
    if (url.pathname === "/api/conversations" && method === "GET") {
      return json(route, { items: conversations, next_cursor: null });
    }
    const messagesMatch = url.pathname.match(/^\/api\/conversations\/([^/]+)\/messages$/u);
    if (messagesMatch) return json(route, { items: [], next_cursor: null });
    const conversationMatch = url.pathname.match(/^\/api\/conversations\/([^/]+)$/u);
    if (conversationMatch) {
      const conversationId = decodeURIComponent(conversationMatch[1]);
      const conversation = conversations.find(({ id }) => id === conversationId);
      if (!conversation) return json(route, { detail: "Conversation not found." }, 404);
      if (method === "PATCH") {
        Object.assign(conversation, request.postDataJSON());
        return json(route, conversation);
      }
      if (method === "DELETE") {
        conversations.splice(conversations.indexOf(conversation), 1);
        return route.fulfill({ status: 204 });
      }
      return json(route, conversation);
    }
    await route.abort("failed");
  });

  await page.goto("./");
  await expect(page.getByRole("heading", { name: "Ordinary conversation" })).toBeVisible();

  await page.getByRole("button", { name: "New project" }).click();
  const editor = page.getByRole("dialog", { name: "New project" });
  await editor.getByRole("textbox", { name: "Project name" }).fill("Client launch");
  await editor.getByRole("textbox", { name: /Project instructions/u }).fill("Prefer concise updates.");
  await editor.getByRole("button", { name: "Create project" }).click();
  await expect(page.getByRole("heading", { name: "Client launch" })).toBeVisible();

  await page.getByRole("button", { name: "Edit project" }).click();
  await page.getByRole("textbox", { name: "Project name" }).fill("Renamed launch");
  await page.getByRole("textbox", { name: "Project instructions" }).fill("Use selected project documents.");
  await page.getByRole("button", { name: "Save project" }).click();
  await expect(page.getByRole("heading", { name: "Renamed launch" })).toBeVisible();
  await expect(page.getByText("Use selected project documents.")).toBeVisible();

  await page.getByRole("button", { name: "Choose from My Files" }).click();
  const picker = page.getByRole("dialog", { name: "Choose project files" });
  await picker.getByRole("button", { name: /operations\.md/u }).click();
  await picker.getByRole("button", { name: /support\.md/u }).click();
  await expect(picker.getByText("2 selected", { exact: true })).toBeVisible();
  await picker.getByRole("button", { name: "Done" }).click();
  await expect(page.getByText("operations.md")).toBeVisible();
  await expect(page.getByText("support.md")).toBeVisible();

  await page.getByRole("region", { name: "Project conversations" }).getByRole("button", { name: "New conversation in project" }).click();
  await expect(page.getByRole("navigation", { name: "Project breadcrumb" })).toContainText("Renamed launch");
  await expect(page.getByRole("textbox", { name: "Ask Audrey" })).toBeFocused();
  await page.getByRole("navigation", { name: "Project breadcrumb" }).getByRole("button", { name: "Renamed launch" }).click();
  await page.getByRole("region", { name: "Project conversations" }).getByRole("button", { name: "New conversation in project" }).click();
  // The previous thread stays mounted with the same breadcrumb until the new draft opens.
  await expect(page).toHaveURL(/\/chat\/con_project_2$/u);
  await expect(page.getByRole("textbox", { name: "Ask Audrey" })).toBeFocused();
  await page.getByRole("navigation", { name: "Project breadcrumb" }).getByRole("button", { name: "Renamed launch" }).click();
  await expect(page.getByRole("region", { name: "Project conversations" })
    .getByRole("listitem").filter({ hasText: "New conversation" })).toHaveCount(2);

  await page.getByRole("navigation", { name: "Workspaces" }).getByRole("link", { name: "Chat" }).click();
  const ordinaryHistory = page.getByRole("navigation", { name: "Conversation history" });
  await ordinaryHistory.getByRole("button", { name: /^Ordinary conversation/u }).click();
  await expect(page.getByRole("textbox", { name: "Ask Audrey" })).not.toBeFocused();
  await chooseConversationProject(page, "Renamed launch");
  await expect(page.getByRole("navigation", { name: "Project breadcrumb" })).toContainText("Renamed launch");
  await chooseConversationProject(page, "No project");
  await expect(page.getByRole("navigation", { name: "Project breadcrumb" })).toHaveCount(0);

  const projectSidebar = page.getByRole("region", { name: "Projects" });
  await projectSidebar.getByRole("button", { name: "Renamed launch", exact: true }).click();
  const projectActions = page.locator(".project-home-header .project-management-actions");
  const deleteProject = projectActions.getByRole("button", { name: "Delete project", exact: true });
  await expect(deleteProject).toHaveAccessibleDescription(/conversations and files will be kept/iu);
  await deleteProject.click();
  const confirmDelete = projectActions.getByRole("button", { name: "Confirm delete project", exact: true });
  await expect(confirmDelete).toHaveText("✓");
  expect(deleteRequests).toBe(0);
  await confirmDelete.click();
  await expect.poll(() => deleteRequests).toBe(1);
  await expect(projectActions.getByRole("button", { name: "Edit project", exact: true })).toBeDisabled();
  await expect(projectActions.getByRole("button").filter({ hasText: "Deleting…" })).toBeDisabled();
  releaseDelete();
  await expect(page.getByRole("heading", { name: "Your projects" })).toBeVisible();
  await page.getByRole("navigation", { name: "Workspaces" }).getByRole("link", { name: "Chat" }).click();
  await expect(projectSidebar.getByRole("button", { name: "Renamed launch", exact: true })).toHaveCount(0);
  expect(conversations.every(({ project_id }) => project_id === null)).toBe(true);
  expect(readyFiles).toHaveLength(2);
});

test("discards abandoned empty conversations from history", async ({ page }) => {
  let messagesReady = Promise.resolve();
  let releaseMessages: () => void = () => undefined;
  let next = 0;
  const drafts: Array<ReturnType<typeof browserConversation>> = [];
  const discarded: string[] = [];
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/me/preferences") return json(route, browserPreferences());
    if (url.pathname === "/api/me") return json(route, browserTester());
    if (url.pathname === "/api/models") return json(route, { items: browserModels() });
    if (url.pathname === "/api/skills") return json(route, { enabled: true, status: "ready", items: browserSkills() });
    if (url.pathname === "/api/projects") return json(route, { items: [], next_cursor: null });
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      return json(route, { items: drafts, next_cursor: null });
    }
    if (url.pathname === "/api/conversations" && request.method() === "POST") {
      next += 1;
      const draft = { ...browserConversation(""), id: `con_draft_${next}`, last_message_at: null };
      drafts.unshift(draft);
      return json(route, draft);
    }
    if (url.pathname.endsWith("/messages")) {
      await messagesReady;
      return json(route, { items: [], next_cursor: null });
    }
    if (url.pathname.endsWith("/empty") && request.method() === "DELETE") {
      const id = url.pathname.split("/").at(-2)!;
      discarded.push(id);
      const index = drafts.findIndex((draft) => draft.id === id);
      if (index !== -1) drafts.splice(index, 1);
      return route.fulfill({ status: 204 });
    }
    await route.abort("failed");
  });
  await page.goto("./");
  await expect(page.getByRole("heading", { name: "New conversation" })).toBeVisible();
  const composer = page.getByRole("textbox", { name: "Ask Audrey" });
  await expect(composer).toBeVisible();
  await expect(composer).not.toBeFocused();
  messagesReady = new Promise<void>((resolve) => { releaseMessages = resolve; });
  await page.getByRole("button", { name: "New conversation" }).click();
  await expect.poll(() => discarded.length).toBe(1);
  await expect(page.getByRole("status", { name: "Loading conversation" })).toBeVisible();
  releaseMessages();
  await expect(composer).toBeFocused();
  await page.keyboard.type("Typing without clicking the message field");
  await expect(composer).toHaveValue("Typing without clicking the message field");
  await page.getByRole("button", { name: "New conversation" }).click();
  await expect.poll(() => discarded.length).toBe(2);
  await expect(composer).toBeFocused();
  await expect(composer).toHaveValue("");
  expect(drafts).toHaveLength(1);
  await expect(page.getByRole("navigation", { name: "Conversation history" }).locator(".conversation-row")).toHaveCount(0);
});

test("surfaces an expired session during a run", async ({ page }) => {
  await mockAudreyApi(page, (route) =>
    route.fulfill({
      status: 401,
      contentType: "application/json",
      body: JSON.stringify({ detail: "Session expired." }),
    }),
  );
  await page.goto("./");

  const composer = page.getByRole("textbox", { name: "Ask Audrey" });
  await composer.fill("Attempt after expiry");
  await composer.press("Enter");

  await expect(page.getByRole("alert")).toBeVisible();
  await expect(page.getByRole("alert")).toHaveCount(1);
  await expect(page.getByText("Connection failed")).toBeVisible();
});

async function mockAudreyApi(
  page: Page | BrowserContext,
  agentHandler?: (route: Route) => Promise<void> | void,
  messages: ReadonlyArray<Record<string, unknown>> = [],
  preferences = browserPreferences(),
  user = browserTester(),
  models = browserModels(),
) {
  let conversation: Record<string, unknown> = browserConversation("Browser smoke");
  await page.route("**/api/**", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.pathname === "/api/me/preferences") {
      await json(route, preferences);
      return;
    }
    if (url.pathname === "/api/me") {
      await json(route, user);
      return;
    }
    if (url.pathname === "/api/conversations" && request.method() === "GET") {
      await json(route, {
        items: [conversation],
        next_cursor: null,
      });
      return;
    }
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}/messages`) {
      await json(route, { items: messages, next_cursor: null });
      return;
    }
    if (url.pathname === `/api/conversations/${CONVERSATION_ID}` && request.method() === "PATCH") {
      const patch = request.postDataJSON() as Record<string, unknown>;
      const requestedModel = typeof patch.model_id === "string" ? patch.model_id : null;
      conversation = {
        ...conversation,
        ...patch,
        default_model_id: requestedModel ?? conversation.default_model_id,
        default_mode: requestedModel
          ? browserModelMode(requestedModel)
          : conversation.default_mode,
      };
      await json(route, conversation);
      return;
    }

    if (url.pathname === "/api/agent" && agentHandler) {
      await agentHandler(route);
      return;
    }
    if (url.pathname === "/api/models") {
      await json(route, { items: models });
      return;
    }
    if (url.pathname === "/api/projects" && request.method() === "GET") {
      await json(route, {
        items: [],
        next_cursor: null,
        limits: {
          max_name_chars: 100,
          max_instructions_chars: 4000,
          max_files: 20,
        },
      });
      return;
    }
    if (url.pathname === "/api/skills") {
      await json(route, { enabled: true, status: "ready", items: browserSkills() });
      return;
    }
    await route.abort("failed");
  });
}

async function openFilesFromTopbar(page: Page) {
  const trigger = page.getByRole("button", { name: "Add files to My Files" });
  await trigger.click();
  await trigger.click();
}

async function chooseAudreyModel(page: Page, label: string) {
  await page.getByRole("button", { name: "Audrey model", exact: true }).click();
  await page.getByRole("dialog", { name: "Choose an Audrey model" })
    .getByRole("button", { name: label, exact: true }).click();
}

async function chooseConversationProject(page: Page, name: string) {
  await page.getByRole("button", { name: "Move conversation to project", exact: true }).click();
  await page.getByRole("dialog", { name: "Choose a project" })
    .getByRole("button", { name, exact: true }).click();
}

async function expectInViewport(page: Page, locator: Locator) {
  await expect(locator).toBeVisible();
  const bounds = await locator.boundingBox();
  const viewport = page.viewportSize();
  expect(bounds).not.toBeNull();
  expect(viewport).not.toBeNull();
  expect(bounds!.x).toBeGreaterThanOrEqual(-1);
  expect(bounds!.y).toBeGreaterThanOrEqual(-1);
  expect(bounds!.x + bounds!.width).toBeLessThanOrEqual(viewport!.width + 1);
  expect(bounds!.y + bounds!.height).toBeLessThanOrEqual(viewport!.height + 1);
}

async function json(route: Route, payload: unknown, status = 200) {
  await route.fulfill({
    status,
    contentType: "application/json",
    body: JSON.stringify(payload),
  });
}

function browserUser() {
  return {
    id: "usr_browser_test",
    email: "alice@example.com",
    display_name: "Alice",
    role: "user",
    status: "active",
    groups: ["users"],
    auth_provider: "cloudflare_access",
  };
}

function browserTester() {
  return {
    ...browserUser(),
    groups: ["testers", "users"],
  };
}

function browserSkills() {
  return [
    {
      id: "video-analysis",
      name: "Video analysis",
      description: "Analyze uploaded videos and documents from your own evidence.",
      version: 1,
      supported_modes: ["auto", "fast", "deep"],
      availability: "available",
    },
  ];
}

function browserModels() {
  const workflows = [
    {
      id: "auto",
      label: "Auto",
      blurb: "Audrey chooses a workflow",
      description: "Chooses the best Audrey workflow for each request.",
      presentation: "auto",
    },
    {
      id: "fast",
      label: "Fast",
      blurb: "Quick everyday answers",
      description: "Quick, direct answers for everyday questions and tasks.",
      presentation: "fast",
    },
    {
      id: "deep",
      label: "Deep",
      blurb: "Multi-model analysis",
      description: "A reasoning panel for complex problems and careful analysis.",
      presentation: "deep",
    },
    {
      id: "research",
      label: "Research",
      blurb: "Web research with sources",
      description: "Grounded web research with verification and cited sources.",
      presentation: "research",
    },
    {
      id: "local",
      label: "Local only",
      blurb: "Analysis with local models",
      description: "Keeps model generation local while using Audrey's tools.",
      presentation: "local",
    },
    {
      id: "cloud",
      label: "Cloud",
      blurb: "Analysis with cloud models",
      description: "Uses cloud models for stronger general-purpose reasoning.",
      presentation: "cloud",
    },
    {
      id: "video",
      label: "Video",
      blurb: "Video analysis",
      description: "Analyzes video content, scenes, transcripts, and questions.",
      presentation: "video",
    },
  ].map((model) => ({
    ...model,
    kind: "workflow",
    mode: model.id,
    capabilities: ["text", "files", "tools"],
    enabled: true,
    audience: "users",
    visibility: "public",
    roles: ["users"],
    portrait_url: "",
  }));
  return [
    ...workflows,
    {
      id: "direct/qwen3.8:latest",
      label: "Qwen 3.8",
      description: "Direct local Qwen, without Audrey routing or tools.",
      blurb: "Writing runnable code",
      strengths: "Strong local structured answers in Audrey's benchmarks.",
      scorecard: {
        location: "local",
        primary_benchmark: "other",
        scores: {
          reasoning: { score: 9.2, samples: 16, as_of: "2026-12-06" },
          writing: { score: 0, samples: 20, as_of: "2026-12-06" },
          coding: { score: 10, samples: 6, as_of: "2026-12-06" },
          mathematics: { score: 9.5, samples: 10, as_of: "2026-12-16" },
        },
        speed: { first_text_seconds: 1.2, total_seconds: 2.3, tokens_per_second: 120.5, as_of: "2026-12-06" },
      },
      kind: "direct",
      mode: "direct",
      presentation: "local",
      capabilities: ["text", "thinking"],
      enabled: true,
      audience: "testers",
      visibility: "public",
      roles: ["testers"],
      portrait_url: "",
    },
  ];
}

function browserModelMode(modelId: string): string {
  return modelId.startsWith("direct/") ? "direct" : modelId;
}

function browserPreferences(overrides: Record<string, unknown> = {}) {
  return {
    timezone: "UTC",
    persona: "",
    detail: "balanced",
    tone: "natural",
    show_progress: true,
    created_at: "2026-09-04T00:00:00Z",
    updated_at: "2026-09-04T00:00:00Z",
    ...overrides,
  };
}

function browserConversation(title: string) {
  return {
    id: CONVERSATION_ID,
    title,
    default_mode: "fast" as const,
    default_model_id: "fast",
    created_at: "2026-09-04T00:00:00Z",
    updated_at: "2026-09-04T00:00:00Z",
    last_message_at: "2026-09-04T00:00:00Z" as string | null,
    archived_at: null as string | null,
  };
}

function browserFile(id: string, filename: string, bytes: number) {
  return {
    id,
    filename,
    mime: "text/plain",
    bytes,
    uploaded_at: "2026-09-07T00:00:00Z",
    kind: "text" as const,
    chunks: 1,
    status: "ready",
    failure_reason: "",
    duration_s: 0,
    summary: "",
    source_freed_at: "",
    leased_at: "",
    source_url: "",
    transcript_source: "",
    fetch_downloaded_bytes: 0,
    fetch_total_bytes: 0,
  };
}

function browserFileListing(files: ReturnType<typeof browserFile>[], maxImages = 4) {
  return {
    items: files,
    total_bytes: files.reduce((total, file) => total + file.bytes, 0),
    server_time: "2026-09-07T00:00:00Z",
    limits: {
      max_upload_bytes: 50 * 1024 * 1024,
      max_user_bytes: 1024 * 1024 * 1024,
      allowed_extensions: [".txt"],
      chunked_max_bytes: 2 * 1024 * 1024 * 1024,
      part_size: 8 * 1024 * 1024,
      fetch_hosts: ["www.youtube.com", "youtu.be"],
      max_images_per_turn: maxImages,
    },
  };
}

function canonicalBrowserTurn() {
  return [
    {
      id: "msg_mode_user",
      run_id: "run_mode",
      sequence: 1,
      role: "user",
      status: "completed",
      content: "First mode turn",
      created_at: "2026-09-05T00:00:00Z",
      updated_at: "2026-09-05T00:00:00Z",
    },
    {
      id: "msg_mode_assistant",
      run_id: "run_mode",
      sequence: 2,
      role: "assistant",
      status: "completed",
      content: "Canonical mode answer.",
      created_at: "2026-09-05T00:00:01Z",
      updated_at: "2026-09-05T00:00:01Z",
    },
  ];
}

function scrollingBrowserHistory() {
  return Array.from({ length: 18 }, (_, index) => ({
    id: `msg_scroll_${index + 1}`,
    run_id: `run_scroll_${Math.floor(index / 2) + 1}`,
    sequence: index + 1,
    role: index % 2 === 0 ? "user" : "assistant",
    status: "completed",
    content: `${index % 2 === 0 ? "Question" : "Answer"} ${index + 1}: ${
      "A deliberately long conversation entry that makes the message viewport overflow. ".repeat(3)
    }`,
    created_at: "2026-09-05T00:00:00Z",
    updated_at: "2026-09-05T00:00:00Z",
  }));
}

function canonicalBrowserEvents(): ReadonlyArray<Record<string, unknown>> {
  return [
    { type: "RUN_STARTED", timestamp: 1, threadId: CONVERSATION_ID, runId: "run_mode" },
    { type: "TEXT_MESSAGE_START", timestamp: 2, messageId: "msg_mode_assistant" },
    {
      type: "TEXT_MESSAGE_CONTENT",
      timestamp: 3,
      messageId: "msg_mode_assistant",
      delta: "Canonical mode answer.",
    },
    { type: "TEXT_MESSAGE_END", timestamp: 4, messageId: "msg_mode_assistant" },
    {
      type: "RUN_FINISHED",
      timestamp: 5,
      threadId: CONVERSATION_ID,
      runId: "run_mode",
      outcome: { type: "success" },
    },
  ];
}

function aguiStream(events: ReadonlyArray<Record<string, unknown>>): string {
  return events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join("");
}

async function installHangingAgent(page: Page) {
  await page.addInitScript(() => {
    const originalFetch = window.fetch.bind(window);
    window.fetch = (input, init) => {
      const url = new URL(typeof input === "string" ? input : input instanceof URL ? input.href : input.url, location.href);
      if (url.pathname === "/api/runs/run_hanging/cancel") {
        (window as Window & { __runCancelObserved?: boolean }).__runCancelObserved = true;
        sessionStorage.setItem("__testRunCancelObserved", "true");
        return Promise.resolve(new Response(JSON.stringify({
          id: "run_hanging",
          conversation_id: "con_browser_test",
          status: "cancelled",
        }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }));
      }
      if (url.pathname !== "/api/agent") return originalFetch(input, init);

      const encoder = new TextEncoder();
      let streamController: ReadableStreamDefaultController<Uint8Array>;
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          streamController = controller;
          controller.enqueue(encoder.encode(
            `data: ${JSON.stringify({
              type: "RUN_STARTED",
              timestamp: Date.now(),
              threadId: "con_browser_test",
              runId: "run_hanging",
            })}\n\n`,
          ));
        },
      });
      init?.signal?.addEventListener("abort", () => {
        (window as Window & { __cancelObserved?: boolean }).__cancelObserved = true;
        streamController.error(new DOMException("Fetch is aborted", "AbortError"));
      }, { once: true });
      return Promise.resolve(new Response(stream, {
        status: 200,
        headers: {
          "Content-Type": "text/event-stream",
          "X-Audrey-Run-ID": "run_hanging",
        },
      }));
    };
  });
}

type NavigableAgentWindow = typeof window & {
  __navigationRequests: unknown[];
  __failNavigationRun: () => void;
  __finishNavigationRun: () => void;
  __navigationRunAborted: boolean;
};

async function installNavigableAgent(page: Page) {
  await page.addInitScript(() => {
    const originalFetch = window.fetch.bind(window);
    const controls = window as NavigableAgentWindow;
    controls.__navigationRequests = [];
    window.fetch = (input, init) => {
      const url = new URL(
        typeof input === "string"
          ? input
          : input instanceof URL
            ? input.href
            : input.url,
        location.href,
      );
      if (url.pathname !== "/api/agent") return originalFetch(input, init);

      const turn = controls.__navigationRequests.push(JSON.parse(String(init?.body)));
      const runId = `run_navigation_${turn}`;
      const messageId = `msg_navigation_assistant_${turn}`;
      const encoder = new TextEncoder();
      const stream = new ReadableStream<Uint8Array>({
        start(controller) {
          const emit = (event: Record<string, unknown>) => {
            controller.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`));
          };
          emit({
            type: "RUN_STARTED",
            timestamp: 1,
            threadId: "con_browser_test",
            runId,
          });
          emit({
            type: "TEXT_MESSAGE_START",
            timestamp: 2,
            messageId,
          });
          emit({ type: "STEP_STARTED", timestamp: 3, stepName: "planning" });
          emit({
            type: "CUSTOM",
            timestamp: 4,
            name: "audrey.stage.progress",
            value: {
              stage: "planning",
              delta: "Preparing the background answer",
            },
          });
          controls.__navigationRunAborted = false;
          controls.__failNavigationRun = () => {
            emit({ type: "RUN_ERROR", timestamp: 5, code: "provider_error", message: "Run failed." });
            controller.close();
          };
          controls.__finishNavigationRun = () => {
            emit({ type: "STEP_FINISHED", timestamp: 5, stepName: "planning" });
            emit({
              type: "TEXT_MESSAGE_CONTENT",
              timestamp: 6,
              messageId,
              delta: turn === 1 ? "Background response survived navigation." : `Reply to turn ${turn}.`,
            });
            emit({
              type: "TEXT_MESSAGE_END",
              timestamp: 7,
              messageId,
            });
            emit({
              type: "RUN_FINISHED",
              timestamp: 8,
              threadId: "con_browser_test",
              runId,
              outcome: { type: "success" },
            });
            controller.close();
          };
          init?.signal?.addEventListener("abort", () => {
            controls.__navigationRunAborted = true;
            controller.error(new DOMException("Fetch is aborted", "AbortError"));
          }, { once: true });
        },
      });
      return Promise.resolve(new Response(stream, {
        status: 200,
        headers: { "Content-Type": "text/event-stream", "X-Audrey-Run-ID": runId },
      }));
    };
  });
  return {
    finish: () => page.evaluate(() => (window as NavigableAgentWindow).__finishNavigationRun()),
    fail: () => page.evaluate(() => (window as NavigableAgentWindow).__failNavigationRun()),
    expectSent: async (...prompts: string[]) => {
      await expect.poll(() => page.evaluate(() => (window as NavigableAgentWindow).__navigationRequests))
        .toMatchObject(prompts.map((content) => ({
          threadId: CONVERSATION_ID, messages: [{ role: "user", content }],
        })));
    },
  };
}
