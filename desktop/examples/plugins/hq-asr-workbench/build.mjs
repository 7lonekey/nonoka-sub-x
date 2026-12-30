// node build.mjs 校验源文件，追加 --pack 生成可安装的插件包。页面已内联，无编译依赖。
import { isUtf8 } from "node:buffer";
import { lstatSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { Script } from "node:vm";
import { crc32, deflateRawSync } from "node:zlib";

const root = dirname(fileURLToPath(import.meta.url));
const output = "hq-asr-workbench.nonoka-plugin";
const permissions = [
  "media.list", "engine.run", "engine.artifacts", "document.read",
  "document.write", "subtitle.export", "state.persist",
];

function check(ok, message) {
  if (!ok) throw new Error(message);
}

function checkPath(name) {
  // 包内始终使用 /。盘符、反斜杠、绝对路径、空段和父目录都不进入 ZIP。
  check(typeof name === "string" && name.split("/").every((part) =>
    /^[a-zA-Z0-9._-]+$/.test(part) && part !== "." && part !== ".."), "包内路径必须是安全相对路径");
}

function source(name, limit) {
  checkPath(name);
  let path = root;
  for (const part of name.split("/")) {
    path = join(path, part);
    check(!lstatSync(path).isSymbolicLink(), name + " 不允许符号链接");
  }
  const stat = lstatSync(path);
  check(stat.isFile() && stat.size <= limit, name + " 必须是宿主大小限制内的普通文件");
  const data = readFileSync(path);
  check(isUtf8(data), name + " 必须使用 UTF-8");
  const text = data.toString("utf8");
  const privatePath = /(?:[a-z]:[\\/]+|[\\/](?:home|users|root)[\\/]+|~[\\/]|%userprofile%|\$home\b|file:[\\/])/i;
  check(!privatePath.test(text), name + " 含有本机路径");
  check(!/(?:https?|wss?|ftp):\/\//i.test(text), name + " 含有外部地址");
  return { name, data, text };
}

function validateManifest(manifest) {
  check(manifest.id === "dev.nonoka.hq-asr-workbench" && manifest.name === "高精度转写工作台",
    "插件 ID 或名称不正确");
  check(manifest.version === "1.0.0" && manifest.apiVersion === 1, "版本应为 1.0.0，apiVersion 应为 1");
  const granted = manifest.permissions;
  check(Array.isArray(granted) && granted.length === permissions.length && permissions.every((p) => granted.includes(p)),
    "权限必须恰好为工作台使用的七项 API v1 权限");
  const tools = manifest.contributes?.tools;
  check(Array.isArray(tools) && tools.length === 1, "只能贡献一个工具入口");
  const [tool] = tools;
  check(typeof tool.id === "string" && /^[a-z0-9](?:[a-z0-9.-]{0,126}[a-z0-9])?$/.test(tool.id), "工具 ID 不合法");
  check(tool.title === manifest.name && Number.isInteger(tool.order), "工具标题或排序不合法");
  checkPath(tool.page);
  check(tool.page === "ui/index.html", "工具入口必须为 ui/index.html");
  for (const value of [manifest.description, manifest.publisher, manifest.license, tool.icon]) {
    check(value === undefined || typeof value === "string", "说明、发布者、许可证与图标应为字符串");
  }
}

function validatePage(html) {
  check(/^<!doctype html>\s*<html\b[^>]*>\s*<head>/.test(html)
    && html.match(/<head\b/gi)?.length === 1, "宿主注入 CSP 和 window.nonoka 需要裸 <head> 标签");
  check(html.includes("<title>高精度转写工作台</title>") && html.includes("window.nonoka.post"),
    "缺少中文标题或宿主通信代码");
  check(!/<!--\s*INLINE:|<(?:link|base|iframe|object|embed)\b|\b(?:src|srcset|href|poster|action|http-equiv)\s*=/i.test(html),
    "页面不能引用外部资源或留下内联占位符");
  check(!/@import\b|\burl\s*\(|\bimport\s*(?:\(|["'{*])|\b(?:fetch|XMLHttpRequest|WebSocket|EventSource|sendBeacon|Worker)\s*\(/i.test(html),
    "禁止样式外链、模块加载和网络请求");
  const script = html.match(/<script>([\s\S]*?)<\/script>/);
  check(script?.[1].trim() && html.match(/<script\b/gi)?.length === 1
    && /<style>\s*[^<]+<\/style>/.test(html) && html.match(/<style\b/gi)?.length === 1,
    "页面必须内联一份脚本和一份样式表");
  new Script(script[1], { filename: "ui/index.html" }); // 仅检查语法，不执行页面
}

// 固定条目顺序和 DOS 时间。直接写两个 ZIP 记录，避免 Windows 工具写入反斜杠。
function pack(entries) {
  const local = [];
  const central = [];
  let offset = 0;
  for (const entry of entries) {
    const name = Buffer.from(entry.name, "utf8");
    const body = deflateRawSync(entry.data);
    const head = Buffer.alloc(30);
    head.writeUInt32LE(0x04034b50, 0);
    head.writeUInt16LE(20, 4);
    head.writeUInt16LE(0x0800, 6);  // UTF-8
    head.writeUInt16LE(8, 8);       // deflate
    head.writeUInt16LE(0x21, 12);   // 1980-01-01 00:00:00
    head.writeUInt32LE(crc32(entry.data), 14);
    head.writeUInt32LE(body.length, 18);
    head.writeUInt32LE(entry.data.length, 22);
    head.writeUInt16LE(name.length, 26);
    local.push(head, name, body);

    const dir = Buffer.alloc(46);
    dir.writeUInt32LE(0x02014b50, 0);
    dir.writeUInt16LE(0x0314, 4);
    head.copy(dir, 6, 4, 30);       // 两个头从解压版本到扩展字段长度的布局相同
    dir.writeUInt32LE((0o100644 << 16) >>> 0, 38);
    dir.writeUInt32LE(offset, 42);
    central.push(dir, name);
    offset += head.length + name.length + body.length;
  }
  const directory = Buffer.concat(central);
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(entries.length, 8);
  end.writeUInt16LE(entries.length, 10);
  end.writeUInt32LE(directory.length, 12);
  end.writeUInt32LE(offset, 16);
  return Buffer.concat([...local, directory, end]);
}

try {
  const manifest = source("nonoka-plugin.json", 1 << 20);
  validateManifest(JSON.parse(manifest.text));
  const page = source("ui/index.html", 4 << 20);
  validatePage(page.text);
  console.log("校验通过  nonoka-plugin.json  ui/index.html");
  if (process.argv.includes("--pack")) {
    const zip = pack([manifest, page]);
    const target = join(dirname(root), output);
    check(!lstatSync(target, { throwIfNoEntry: false })?.isSymbolicLink(), "安装包目标不能是符号链接");
    writeFileSync(target, zip);
    console.log(`已生成 ../${output}  ${zip.length} B`);
  }
} catch (error) {
  console.error("构建失败  " + (error.code || error.message));
  process.exitCode = 1;
}
