// Run the loopback demo server first. Requires Playwright and its Chromium browser.
const assert = require("node:assert/strict");
const path = require("node:path");
const { chromium } = require("playwright");

async function record() {
  const browser = await chromium.launch();
  const viewport = { width: 1280, height: 820 };
  const context = await browser.newContext({
    viewport,
    recordVideo: { dir: path.join(__dirname, "../.argos-interview/video-raw"), size: viewport },
  });
  const page = await context.newPage();
  const video = page.video();
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  const status = page.getByRole("status");
  const visibleProducts = page.locator("#products li:visible");
  const show = async (name, milliseconds) => {
    const summary = page.locator("summary").filter({ hasText: name });
    await summary.click();
    await page.waitForTimeout(milliseconds);
    await summary.click();
  };
  try {
    await page.goto("http://127.0.0.1:8766/");
    await page.getByRole("heading", { name: "Uma ação no catálogo" }).waitFor();
    assert.equal(await visibleProducts.count(), 3);
    await page.waitForTimeout(5500);
    await page.getByRole("button", { name: "Executar demonstração" }).click();
    await page.getByText("Verificação concluída: só as duas canecas estão visíveis.").waitFor();
    assert.equal(await visibleProducts.count(), 2);
    await page.waitForTimeout(4500);
    await show("AXTree do exemplo", 6500);
    await show("Proposta preparada", 8000);
    await show("Envelope da bridge Python", 9000);
    await page.getByRole("button", { name: "Simular alvo removido" }).click();
    await page.getByText("Ação interrompida: alvo indisponível ou proposta incompatível.").waitFor();
    assert.equal(await visibleProducts.count(), 3);
    assert.equal(await page.locator("#filter-mugs").count(), 0);
    assert.match(await status.textContent(), /Ação interrompida/);
    assert.deepEqual(errors, []);
    await page.waitForTimeout(11500);
    await context.close();
    await video.saveAs(path.join(__dirname, "argos-catalogo.webm"));
  } finally {
    await browser.close();
  }
}

record().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
