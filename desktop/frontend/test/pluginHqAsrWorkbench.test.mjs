import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import test from "node:test";
import { setImmediate } from "node:timers/promises";
import { fileURLToPath } from "node:url";
import { runInNewContext } from "node:vm";
import { crc32, inflateRawSync } from "node:zlib";

const root = fileURLToPath(new URL("../../../", import.meta.url));
const plugin = join(root, "desktop/examples/plugins/hq-asr-workbench");
const entries = ["nonoka-plugin.json", "ui/index.html"];
const read = (name) => readFileSync(join(plugin, name));
const html = read("ui/index.html").toString("utf8");

test("高精度转写工作台只贡献一个 API v1 工具，权限与需要的七项能力完全一致", () => {
  const manifest = JSON.parse(read("nonoka-plugin.json"));
  assert.equal(manifest.id, "dev.nonoka.hq-asr-workbench");
  assert.equal(manifest.name, "高精度转写工作台");
  assert.equal(manifest.version, "1.0.0");
  assert.equal(manifest.apiVersion, 1);
  assert.ok(Array.isArray(manifest.permissions));
  assert.deepEqual([...manifest.permissions].sort(), [
    "document.read", "document.write", "engine.artifacts", "engine.run",
    "media.list", "state.persist", "subtitle.export",
  ]);
  const tools = manifest.contributes.tools;
  assert.ok(Array.isArray(tools));
  assert.equal(tools.length, 1);
  const [tool] = tools;
  assert.match(tool.id, /^[a-z0-9](?:[a-z0-9._-]{0,126}[a-z0-9])?$/);
  assert.equal(tool.title, manifest.name);
  assert.equal(tool.page, "ui/index.html");
  assert.equal(typeof tool.icon, "string");
  assert.ok(Number.isInteger(tool.order));
});

test("宿主可以在裸 head 注入 CSP，页面没有外部脚本、样式、地址或网络调用", () => {
  assert.match(html, /^<!doctype html>\s*<html\b[^>]*>\s*<head>/);
  assert.equal(html.match(/<head\b/gi)?.length, 1);
  assert.doesNotMatch(html, /(?:https?|wss?|ftp):\/\/|<link\b|<script\b[^>]*\bsrc\s*=/i);
  assert.doesNotMatch(html, /\b(?:src|srcset|href|poster|action)\s*=|@import\b|\burl\s*\(/i);
  assert.doesNotMatch(html, /\b(?:fetch|XMLHttpRequest|WebSocket|EventSource|sendBeacon|import)\s*\(/);
  assert.match(html, /<style>[\s\S]+?<\/style>/);
  assert.equal(html.match(/<script\b/gi)?.length, 1);
  assert.match(html, /<script>[\s\S]+?<\/script>/);
});

// 直接执行包里的页面逻辑。只提供用到的 DOM 操作，消息按宿主实际的 postMessage 形状回送。
function element(tag) {
  const classes = new Set();
  return {
    tag, classes, children: [], style: {}, value: "", textContent: "",
    classList: { toggle: (name, on) => on ? classes.add(name) : classes.delete(name) },
    setAttribute(name, value) { this[name] = value; },
    removeAttribute(name) { delete this[name]; },
    append(...items) {
      for (const item of items) item.parentElement = this;
      this.children.push(...items);
    },
    replaceChildren(...items) { this.children = []; this.append(...items); },
    querySelectorAll(name) {
      return this.children.flatMap((item) => item.tag === name ? [item] : item.querySelectorAll(name));
    },
  };
}

function openPage() {
  const elements = new Map();
  for (const [, tag, id] of html.matchAll(/<(\w+)\b[^>]*\bid="([^"]+)"/g)) {
    elements.set(id, { ...element(tag), id });
  }
  const get = (id) => elements.get(id);
  for (const [, id, body] of html.matchAll(/<select id="([^"]+)"[^>]*>([\s\S]*?)<\/select>/g)) {
    const options = Array.from(body.matchAll(/<option value="([^"]+)"([^>]*)>([^<]+)<\/option>/g),
      ([, value, attrs, textContent]) => ({ value, textContent, selected: attrs.includes("selected") }));
    get(id).options = options;
    get(id).value = (options.find((option) => option.selected) || options[0]).value;
  }
  const document = { documentElement: element("html"), getElementById: get, createElement: element };
  const sent = [];
  let receive;
  const window = {
    parent: {},
    nonoka: { post(method, params, id) { sent.push({ method, params: structuredClone(params), id }); } },
    addEventListener(type, listener) { if (type === "message") receive = listener; },
  };
  // 只通过测试送入回复，不让 RPC 超时定时器拖住进程。
  const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
  runInNewContext(script, { window, document, setTimeout() {}, clearTimeout() {} }, { filename: "ui/index.html" });

  function send(message, source = window.parent) {
    receive({ source, data: { source: "nonoka-host", apiVersion: 1, ...message } });
  }
  function take(method) {
    const index = sent.findIndex((request) => request.method === method);
    assert.notEqual(index, -1, "页面没有发送 " + method);
    return sent.splice(index, 1)[0];
  }
  function reply(request, result, error) {
    assert.ok(request.id, request.method + " 缺少请求 ID");
    send({ method: "rpc.result", id: request.id, result, error });
  }
  return { get, page: document.documentElement, send, take, reply, sent };
}

test("host.getInfo 主动询问主题，host.info 持续更新色板和原生控件配色", () => {
  const { take, page, send } = openPage();
  assert.deepEqual(take("host.getInfo").params, {});
  const info = { method: "host.info", result: { theme: "light" } };
  send(info);
  assert.ok(page.classes.has("light"));
  assert.equal(page.style.colorScheme, "light");
  const dark = { ...info, result: { theme: "dark" } };
  send(dark, {});
  send({ ...dark, source: "unrelated" });
  send({ ...dark, apiVersion: 2 });
  assert.ok(page.classes.has("light"));
  send(dark);
  assert.ok(!page.classes.has("light"));
  assert.equal(page.style.colorScheme, "dark");
});

test("RPC 按 ID 匹配乱序响应，恢复上次设置并从任务快照和事件读取产物", async () => {
  const { get, send, take, reply, sent } = openPage();
  take("host.getInfo");
  const listing = take("media.list");
  const prefs = take("state.get");
  assert.notEqual(prefs.id, listing.id);
  assert.equal(prefs.params.key, "preferences");
  send({ method: "rpc.result", id: "unknown", result: [] });
  reply(prefs, JSON.stringify({
    target: "final-srt", language: "ko", reference: "video", difficulty: "intermediate", skipSeparation: true,
  }));
  reply(listing, [{ id: "video-1", title: "示例", width: 1280, height: 720, duration: 42, available: true }]);
  await setImmediate();
  const previous = take("state.get");
  assert.equal(previous.params.key, "last-task");
  reply(previous, null);
  await setImmediate();
  assert.equal(get("selected").textContent, "示例");
  assert.equal(get("run").disabled, false);
  const starting = get("run").onclick();
  const request = take("engine.startTask");
  assert.deepEqual(request.params, {
    mediaId: "video-1", target: "final-srt", language: "ko", skipSeparation: true,
    correction: { media: "video", difficulty: "intermediate" },
  });
  reply(request, { task_id: "job-1", state: "queued" });
  await starting;
  const status = take("engine.status");
  const events = take("engine.events");
  assert.deepEqual(status.params, { taskId: "job-1" });
  assert.deepEqual(events.params, { taskId: "job-1", after: 0 });
  const saved = take("state.set");
  assert.equal(JSON.parse(saved.params.value).taskId, "job-1");
  reply(saved, null);
  reply(events, { next_cursor: 1, events: [{ cursor: 1, payload: { message: "成品就绪" } }] });
  reply(status, { state: "completed", last_cursor: 1 });
  await setImmediate();
  assert.match(get("log").textContent, /成品就绪/);
  assert.equal(get("state").textContent, "已完成");
  const files = take("engine.artifacts");
  assert.deepEqual(files.params, { taskId: "job-1" });
  reply(files, [{ name: "final_srt", bytes: 50, readable: true }]);
  await setImmediate();
  const preview = get("files").querySelectorAll("button").find((b) => b.textContent === "预览");
  const reading = preview.onclick();
  const readFile = take("engine.readArtifact");
  assert.deepEqual(readFile.params, { taskId: "job-1", name: "final_srt" });
  reply(readFile, "示例字幕");
  await reading;
  assert.equal(get("preview").textContent, "示例字幕");
  const refreshing = get("refresh").onclick();
  reply(take("media.list"), null, "媒体服务不可用");
  await refreshing;
  assert.match(get("list-error").textContent, /媒体服务不可用/);
  assert.deepEqual(sent, []);
});

// 本插件是固定两项的普通 deflate ZIP。分别沿中央目录和本地记录行走，二者须逐项相符，
// 首项前、两项之间、中央目录和结束标记之间都不能藏有未列出的文件。
function checkPackage(zip) {
  const end = zip.length - 22;
  assert.equal(zip.readUInt32LE(end), 0x06054b50);
  assert.equal(zip.readUInt32LE(end + 4), 0);
  assert.equal(zip.readUInt16LE(end + 8), entries.length);
  assert.equal(zip.readUInt16LE(end + 10), entries.length);
  assert.equal(zip.readUInt16LE(end + 20), 0);
  const directory = zip.readUInt32LE(end + 16);
  assert.equal(directory + zip.readUInt32LE(end + 12), end);
  let central = directory;
  let local = 0;
  for (const name of entries) {
    const source = read(name);
    const fileName = Buffer.from(name, "utf8");
    assert.equal(zip.readUInt32LE(central), 0x02014b50);
    assert.equal(zip.readUInt32LE(central + 42), local);
    assert.equal(zip.readUInt16LE(central + 40) & 0o170000, 0o100000, "只允许普通文件");
    assert.equal(zip.readUInt16LE(central + 28), fileName.length);
    assert.equal(zip.readUInt32LE(central + 30), 0, "无扩展字段或注释");
    assert.deepEqual(zip.subarray(central + 46, central + 46 + fileName.length), fileName);

    assert.equal(zip.readUInt32LE(local), 0x04034b50);
    assert.equal(zip.readUInt16LE(local + 6), 0x0800, "UTF-8 标志");
    assert.equal(zip.readUInt16LE(local + 8), 8, "deflate");
    assert.equal(zip.readUInt32LE(local + 10), 0x00210000, "固定 DOS 时间 1980-01-01");
    assert.equal(zip.readUInt32LE(local + 14), crc32(source));
    assert.equal(zip.readUInt32LE(local + 22), source.length);
    assert.deepEqual(zip.subarray(local + 4, local + 30), zip.subarray(central + 6, central + 32));
    const start = local + 30 + fileName.length;
    assert.deepEqual(zip.subarray(local + 30, start), fileName);
    const stop = start + zip.readUInt32LE(local + 18);
    const content = inflateRawSync(zip.subarray(start, stop), { maxOutputLength: source.length });
    assert.deepEqual(content, source, name + " 解压后须与源码逐字节一致");
    local = stop;
    central += 46 + fileName.length;
  }
  assert.equal(local, directory);
  assert.equal(central, end);
}

test("仓库随附安装包仅含清单与前斜杠路径的页面，两个条目都是最新普通文件", () => {
  checkPackage(readFileSync(plugin + ".nonoka-plugin"));
});

test("在独立目录连续 --pack 两次，排除源码和构建脚本，安装包字节稳定", (t) => {
  const tmp = join(root, ".tmp");
  mkdirSync(tmp, { recursive: true });
  const dir = mkdtempSync(join(tmp, "hq-asr-pack-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const copy = join(dir, "hq-asr-workbench");
  mkdirSync(join(copy, "ui"), { recursive: true });
  mkdirSync(join(copy, "src"));
  writeFileSync(join(copy, "src/unused.js"), "// 不应打包");
  for (const name of [...entries, "build.mjs", "README.md"]) writeFileSync(join(copy, name), read(name));
  function build() {
    execFileSync(process.execPath, [join(copy, "build.mjs"), "--pack"], { cwd: dir });
    const zip = readFileSync(copy + ".nonoka-plugin");
    checkPackage(zip);
    return zip;
  }
  const first = build();
  // 移走上次输出，确保第二次确实生成了新文件。
  rmSync(copy + ".nonoka-plugin");
  assert.deepEqual(build(), first);
});
