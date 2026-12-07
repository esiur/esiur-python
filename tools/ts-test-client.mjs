// Runs a real esiur-ts client against a server (the interop tests start a Python EpServer and run
// this against it). The esiur-ts SOURCE is bundled with esbuild, as in ts-test-server.mjs.
//
// It prints one JSON object per line: {"phase":"attached", ...} once it has attached, subscribed and
// exercised the server, then waits for a line on stdin and prints {"phase":"final", ...} after the
// server has changed things on its own.
// Usage: node tools/ts-test-client.mjs <port> [path-to-esiur-ts] [options-json]
// options: {authenticationMode, encryptionMode, identity, password, serverPassword} (numbers are the
// AuthenticationMode / EncryptionMode values); without them the connection is anonymous. With
// {model: true} it also uses the tensor property of sys/model and reports it under "model". With
// {large: true} it uses the tensors of sys/node, which reach it as heads, and reports them under
// "large"; {tensorChunkSize, maximumTensorSize} are the connection options of those names, and
// with {bound: true} it reports the weights of sys/node as the attach left them under "bound".
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const port = Number(process.argv[2]);
const root = resolve(process.argv[3] ?? "../esiur-ts").replaceAll("\\", "/");
const options = JSON.parse(process.argv[4] ?? "{}");
const { build } = await import(pathToFileURL(resolve(root, "node_modules/esbuild/lib/main.js")).href);

const entry = /* ts */ `
import { EpConnection } from "${root}/src/protocol/EpConnection.ts";
import { Warehouse } from "${root}/src/resource/Warehouse.ts";
import { PasswordAuthenticationProvider, IdentityPassword, PasswordHash } from "${root}/src/security/providers/index.ts";
import { AesEncryptionProvider } from "${root}/src/security/cryptography/AesEncryptionProvider.ts";
import { stringToBytes } from "${root}/src/data/DC.ts";
import { t } from "${root}/src/data/descriptors.ts";
import { Tensor } from "${root}/src/data/Tensor.ts";

const options = ${JSON.stringify(options)};
// This client hosts the server account (so it can check the server) and proves its own identity.
class Accounts extends PasswordAuthenticationProvider {
  hosted = new Map([["server", PasswordAuthenticationProvider.createCredential(stringToBytes(options.serverPassword ?? "srv-secret"))]]);
  secrets = new Map([[options.identity ?? "alice", stringToBytes(options.password ?? "wonderland")]]);
  getHostedAccountCredential(identity) { return this.hosted.get(identity) ?? new PasswordHash(); }
  getSelfIdentityAndCredential() { const id = options.identity ?? "alice"; return new IdentityPassword(id, this.secrets.get(id)); }
  getSelfCredential(identity) { return this.secrets.get(identity) ?? null; }
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const message = (e) => String((e && e.message) ?? e);
const print = (value) => console.log(JSON.stringify(value));

const warehouse = new Warehouse();
warehouse.registerEncryptionProvider(new AesEncryptionProvider());
const connectOptions = options.authenticationMode ? {
  authenticationMode: options.authenticationMode,
  encryptionMode: options.encryptionMode ?? 0,
  identity: options.authenticationMode === 2 ? undefined : (options.identity ?? "alice"),
  authenticationProvider: new Accounts(),
} : {};
if (options.tensorChunkSize != null) connectOptions.tensorChunkSize = options.tensorChunkSize;
if (options.maximumTensorSize != null) connectOptions.maximumTensorSize = options.maximumTensorSize;
let connection;
try {
  connection = await EpConnection.connect("ws://127.0.0.1:${port}", warehouse, connectOptions);
} catch (e) {
  print({ phase: "error", message: message(e) });
  process.exit(0);
}
const greeter = await connection.get("sys/greeter");
const other = await connection.get("sys/other");
const names = (members) => members.map((m) => m.name).sort();

const out = { phase: "attached" };
out.encrypted = connection.session.encryptionActive;
out.keyLength = connection.authenticationSessionKey?.length ?? 0;
out.localIdentity = connection.localAuthenticationIdentity;
out.remoteIdentity = connection.remoteAuthenticationIdentity;
out.typeName = greeter.template.className;
out.properties = names(greeter.template.properties);
out.functions = names(greeter.template.functions);
out.events = names(greeter.template.events);
out.visits0 = greeter.visits;
out.label0 = greeter.label;
out.serial0 = greeter.serial;
out.partnerId = greeter.partner?.ResourceInstanceId;
out.otherId = other.ResourceInstanceId;
out.greeterId = greeter.ResourceInstanceId;
out.cycle = other.partner?.ResourceInstanceId === greeter.ResourceInstanceId;

out.greet = await greeter.greet("TS");
out.add = await greeter.add(2, 40);
out.range = Array.from(await greeter.range(4));
out.slow = await greeter.slow("quiet");
try { await greeter.fail(); out.fail = "no error"; } catch (e) { out.fail = message(e); }
try { await greeter.add(1); out.badCall = "no error"; } catch (e) { out.badCall = message(e); }
out.echoId = (await greeter.echo(other)).ResourceInstanceId;

greeter.label = "written by ts";
await sleep(200);
out.serialWrite = "pending";

const pings = [];
const ticks = [];
await greeter.onAsync("ping", (v) => pings.push(v));
greeter.on("tick", (v) => ticks.push(v));
await sleep(100);
await greeter.fire_ping("from ts");
await greeter.fire_tick("tick from ts");
await sleep(200);
out.visitsAfterGreets = greeter.visits;
out.pings = [...pings];
out.ticks = [...ticks];

// Tensors: a whole value, a region the server publishes, and tensors as argument and result.
const tensorOf = (v) => v instanceof Tensor ? { shape: [...v.shape], values: Array.from(v.data, Number), type: v.toString() } : null;
let model = null;
if (options.model) {
  model = await connection.get("sys/model");
  const declared = model.template.properties.find((p) => p.name === "weights");
  const before = model.weights;
  out.model = { declared: declared.valueType.toString(), weights0: tensorOf(before) };
  await model.fill_row(1, 7.5);
  await sleep(200);
  out.model.afterRegion = tensorOf(model.weights);
  out.model.replaced = model.weights !== before;
  out.model.scaled = tensorOf(await model.scale(new Tensor(t.f32, [1, 4], new Float32Array([1, 2, 3, 4]))));
  try {
    await model.scale(new Tensor(t.f32, [2, 3], new Float32Array(6)));
    out.model.badShape = "no error";
  } catch (e) { out.model.badShape = message(e); }
  out.model.levels = Array.from(model.levels);
}

// Tensors beyond one packet and region writes: sys/node has \`weights\` (Float32[64,256], sent as a
// head, region writable) and \`plain\` (Float32[2,3], not region writable).
const failure = (e) => ({ type: e?.type ?? null, code: e?.code ?? null, message: message(e) });
const refused = async (work) => { try { await work(); return "no error"; } catch (e) { return failure(e); } };
const row = (value, columns = 256) => new Tensor(t.f32, [1, columns], new Float32Array(columns).fill(value));
let node = null;
if (options.large) {
  node = await connection.get("sys/node");
  const large = (out.large = {});
  const head = node.getTensorHead("weights");
  large.head = head ? { text: head.toString(), shape: [...head.shape] } : null;
  large.unloaded = node.weights ?? null;
  large.plain = tensorOf(node.plain);
  large.plainHead = node.getTensorHead("plain")?.toString() ?? null;
  large.region = tensorOf(await node.getRegion("weights", [3, 10], [2, 4]));
  large.stillUnloaded = node.weights ?? null;

  const progress = [];
  const loaded = await node.loadTensor("weights", { onProgress: (done, total) => progress.push([done, total]) });
  large.progress = progress;
  large.loaded = tensorOf(loaded);
  large.loadedIsProperty = node.weights === loaded;
  large.headAfterLoad = node.getTensorHead("weights")?.toString() ?? null;

  const age0 = node.getAge("weights");
  large.age0 = age0;
  large.revision = Number(await node.setRegion("weights", [1, 0], row(9)));
  await sleep(200);
  large.age1 = node.getAge("weights");
  large.afterWrite = Array.from(node.weights.data.subarray(0, 3 * 256), Number);
  large.conditional = Number(await node.setRegion("weights", [2, 0], row(4), { baseAge: large.age1 }));
  await sleep(200);
  large.age2 = node.getAge("weights");
  large.conflict = await refused(() => node.setRegion("weights", [3, 0], row(5), { baseAge: age0 }));
  large.notWritable = await refused(() => node.setRegion("plain", [0, 0], row(1, 3)));
  large.outside = await refused(() => node.setRegion("weights", [64, 0], row(1)));
  large.wrongElement = await refused(() => node.setRegion("weights", [0, 0], new Tensor(t.f64, [1, 256], new Float64Array(256))));
  await sleep(200);
  large.afterRefusals = tensorOf(node.weights);
}
if (options.bound) {
  const bound = await connection.get("sys/node");
  out.bound = { head: bound.getTensorHead("weights")?.toString() ?? null, weights: tensorOf(bound.weights) };
}
print(out);

await new Promise((resolve) => {
  process.stdin.once("data", resolve);
  process.stdin.resume();
});
await sleep(300);
print({
  phase: "final",
  visits: greeter.visits,
  label: greeter.label,
  partnerId: greeter.partner?.ResourceInstanceId ?? null,
  pings: [...pings],
  ticks: [...ticks],
  model: model ? tensorOf(model.weights) : null,
  // After the node changed 40 rows (sent as a head, read by this client) and began to refuse.
  large: node ? {
    weights: tensorOf(node.weights),
    age: node.getAge("weights"),
    refusedByNode: await refused(() => node.setRegion("weights", [0, 0], row(1))),
  } : null,
});
connection.close();
process.exit(0);
`;

const dir = mkdtempSync(join(tmpdir(), "esiur-client-"));
const file = join(dir, "client.mjs");
try {
  const result = await build({
    stdin: { contents: entry, resolveDir: root, loader: "ts", sourcefile: "client.ts" },
    bundle: true, write: false, platform: "node", format: "esm", target: "es2022",
    external: ["bufferutil", "utf-8-validate"],
    banner: { js: "import { createRequire as __cr } from 'node:module'; const require = __cr(import.meta.url);" },
    tsconfigRaw: { compilerOptions: { target: "ES2022", useDefineForClassFields: true } },
    logLevel: "error",
  });
  writeFileSync(file, result.outputFiles[0].text);
  process.on("exit", () => rmSync(dir, { recursive: true, force: true }));
  await import(pathToFileURL(file).href);
} catch (error) {
  rmSync(dir, { recursive: true, force: true });
  console.error(error);
  process.exit(1);
}
