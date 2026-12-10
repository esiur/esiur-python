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
// The line on stdin may be JSON: with {lease: {id, shape, missing}} the client holds lease `id` of
// the server, a Float32 tensor of `shape` whose element i is i (docs/tensor-arguments.md), reads
// a region of it, loads it, releases it, and loads lease `missing`, which the server does not
// own; it reports them under "lease" in the final phase. With {calls: true} it calls sys/calls with
// tensors above the limits, served by leases, and reports the outcomes under "calls". With
// {quantized: true} it reads the FP8 tensors and the Esiur.QuantizedTensor of sys/quantizer, calls its
// negate with FP8 records and with per-channel Int8 values it leases, and has records that break a rule
// refused on both sides (docs/tensor-quantized.md, "Live exchange"); it reports them under "quantized".
// With {ragged: true} it reads the ragged tensors of sys/tokenizer, one inline and one as a head, reads
// and writes rows, calls with ragged values inline and leased, and has a ragged value as a region
// refused (docs/tensor-ragged.md); it reports them under "ragged".
// With {deadlines: true} it calls sys/waiter with deadlines, its own and ones that only the node
// watches (docs/call-deadline.md), and reports the outcomes under "deadlines". With {cancel: true}
// it cancels calls of sys/waiter (docs/call-deadline.md, "Cancel") and reports them under "cancel".
// With {serving: true} it calls the batched model of sys/serving and reads sys/serving/status
// (docs/serving.md), and reports them under "serving".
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
import { TensorHead } from "${root}/src/data/TensorHead.ts";
import { LeaseRef } from "${root}/src/data/LeaseRef.ts";
import { TruIdentifier } from "${root}/src/data/TruIdentifier.ts";
import { QuantizedTensor } from "${root}/src/resource/QuantizedTensor.ts";
import { TensorLease } from "${root}/src/protocol/index.ts";
import { composeCallRequest } from "${root}/src/data/Leases.ts";
import { u16, u32 } from "${root}/src/data/widths.ts";
import { EpPacketRequest } from "${root}/src/net/packets/EpPacketRequest.ts";
import { RaggedTensor } from "${root}/src/data/RaggedTensor.ts";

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
if (options.calls || options.quantized || options.ragged) connectOptions.inlineTensorLimit = 1024;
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
// The indexed form of the arguments (docs/tensor-arguments.md, "Call requests"): a Map of argument
// index to value goes out as TypedMap<UInt8, Dynamic>, in any order.
const addIndex = greeter.typeDef.getFunctionByName("add").index;
out.indexed = await connection.invokeWith(greeter.ResourceInstanceId, addIndex, new Map([[1, 40], [0, 2]]), {});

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
  // BFloat16 both ways: 1, -2, a NaN with payload, the smallest subnormal, -0, the largest finite.
  const bf16 = await model.twice(new Tensor(t.bf16, [2, 3], new Uint16Array([0x3f80, 0xc000, 0x7fc5, 0x0001, 0x8000, 0x7f7f])));
  out.model.twice = { type: bf16.toString(), element: bf16.element, bits: Array.from(bf16.data) };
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
// Tensors above the limits as arguments and results (docs/tensor-arguments.md, layer 3), against
// sys/calls of the server: an 8 MiB argument in the list and the map form, a 16 MiB result, an
// argument echoed back, a TensorLease parameter, a lease passed back, handles, a return to owner, and
// the node's refusals of heads. This client leases every tensor above 1024 bytes.
const floatsOf = (rows, columns) => new Tensor(t.f32, [rows, columns], Float32Array.from({ length: rows * columns }, (_, i) => i));
const total = (tensor) => { let sum = 0; for (const value of tensor.data) sum += value; return sum; };
if (options.deadlines) {
  const waiter = await connection.get("sys/waiter");
  const id = waiter.ResourceInstanceId;
  const index = waiter.typeDef.getFunctionByName("wait").index;
  const wait = (ms, deadline) => connection.invokeWith(id, index, [ms], { deadline });
  // A call with no timer here.
  const ask = (ms, deadline) => connection.sendComposedRequest(
    EpPacketRequest.InvokeFunction,
    composeCallRequest([u32(id), u16(index)], [ms], { senderParity: 0, deadline }).value,
  ).reply;
  const result = (out.deadlines = {});
  result.before = await wait(10, 60000);
  result.asked = await ask(10, 60000);
  result.caller = await refused(() => wait(5000, 300));
  result.node = await refused(() => ask(5000, 300));
  result.passed = await refused(() => ask(5000, 0));
  result.state = Array.from(await waiter.state());
}
// With {cancel: true} it cancels a call of sys/waiter that runs, with the signal of its options, and
// sends TerminateExecution for one itself (docs/call-deadline.md, "Cancel"); it reports the outcomes
// under "cancel".
if (options.cancel) {
  const waiter = await connection.get("sys/waiter");
  const id = waiter.ResourceInstanceId;
  const index = waiter.typeDef.getFunctionByName("wait").index;
  const result = (out.cancel = {});
  const [started] = await waiter.state();
  const waitStarted = async (count) => {
    for (let i = 0; i < 500 && (await waiter.state())[0] < count; i++) await sleep(10);
  };
  const controller = new AbortController();
  const call = connection.invokeWith(id, index, [5000], { signal: controller.signal });
  await waitStarted(started + 1);
  const since = performance.now();
  controller.abort();
  result.caller = await refused(() => call);
  result.callerMs = performance.now() - since;
  // One with no cancel of its own, and the request sent here.
  const { reply, callbackId } = connection.sendComposedRequest(
    EpPacketRequest.InvokeFunction,
    composeCallRequest([u32(id), u16(index)], [5000], { senderParity: 0 }).value,
  );
  await waitStarted(started + 2);
  result.terminated = await refused(() => connection.sendRequest(EpPacketRequest.TerminateExecution, callbackId));
  result.node = await refused(() => reply);
  result.again = await refused(() => connection.sendRequest(EpPacketRequest.TerminateExecution, callbackId));
  result.unknown = await refused(() => connection.sendRequest(EpPacketRequest.TerminateExecution, 99999));
  await sleep(100);
  result.state = Array.from(await waiter.state());
}
// With {serving: true} it calls the batched model of sys/serving (tools/serving_node.py; docs/serving.md):
// it holds the model, fills the queue of 2, is refused Busy (52), lets the two waiting calls run as
// one batch, reads sys/serving/status, has an error raised in a function keep its code, and stops the
// batcher; it reports the outcomes under "serving".
if (options.serving) {
  const serving = await connection.get("sys/serving");
  const status = await connection.get("sys/serving/status");
  const id = serving.ResourceInstanceId;
  const index = (name) => serving.typeDef.getFunctionByName(name).index;
  const call = (name, args = []) => connection.invokeWith(id, index(name), args, {});
  const rowsOf = (count, value) => new Tensor(t.f32, [count, 4], new Float32Array(count * 4).fill(value));
  const state = async () => Array.from(await call("state"), Number);
  const until = async (test) => { for (let i = 0; i < 500 && !test(await state()); i++) await sleep(10); };
  const result = (out.serving = {});
  result.statusType = status.template.className;
  result.statusProperties = status.template.properties.map((p) => [p.name, p.valueType.toString(), p.readOnly]);
  result.queueLimit = status.queueLimit;
  await call("hold");
  const first = call("infer", [rowsOf(1, 1)]);
  await until(([, running]) => running >= 1);
  const second = call("infer", [rowsOf(2, 2)]);
  const third = call("infer", [rowsOf(1, 3)]);
  await until(([waiting]) => waiting >= 2);
  result.busy = await refused(() => call("infer", [rowsOf(1, 4)]));
  await call("release");
  result.results = [tensorOf(await first), tensorOf(await second), tensorOf(await third)];
  result.batches = Array.from(await call("batches"), Number);
  result.fail = await refused(() => call("fail", [52, "Try elsewhere."]));
  for (let i = 0; i < 300 && Number(status.completed) < 3; i++) await sleep(10);
  result.status = {
    queueDepth: Number(status.queueDepth), queueLimit: Number(status.queueLimit), running: Number(status.running),
    completed: Number(status.completed), failed: Number(status.failed), refused: Number(status.refused),
    cancelled: Number(status.cancelled), batchSize: Number(status.batchSize), latencyP50: Number(status.latencyP50),
  };
  await call("stop");
  result.stopping = await refused(() => call("infer", [rowsOf(1, 5)]));
}
if (options.calls) {
  const calls = await connection.get("sys/calls");
  const index = (name) => calls.typeDef.getFunctionByName(name).index;
  const id = calls.ResourceInstanceId;
  const result = (out.calls = {});
  const big = floatsOf(2048, 1024);
  const small = floatsOf(2, 2);
  result.sum = await calls.sum(big);
  result.three = await connection.invokeWith(id, index("three"), new Map([[0, small], [1, big], [2, small]]), {});
  result.argumentsOwnedAfter = connection.leases.ownedCount;
  const made = await calls.make(4096, 1024);
  result.made = { type: made.toString(), sum: total(made) };
  const echoed = await calls.echo(big);
  result.echoed = { type: echoed.toString(), same: echoed !== big && echoed.data.every((v, i) => v === i) };
  result.corner = await calls.corner(floatsOf(64, 64));
  const own = floatsOf(64, 64);
  result.passBackIsOwn = (await calls.pass_back(own)) === own;
  const handle = await calls.invokeLeased(index("make"), [64, 64]);
  result.handle = { id: handle.leaseId, head: handle.head.toString() };
  result.handle.region = tensorOf(await handle.getRegion([63, 60], [1, 4]));
  result.handle.returned = await calls.sum(handle);
  result.handle.endedAfterReturn = handle.isEnded;
  handle.release();
  result.shaped = await refused(() => connection.invoke(id, index("shaped"), floatsOf(64, 64)));
  result.bounded = await refused(() => connection.invoke(id, index("bounded"), floatsOf(32, 32)));
  await sleep(200);
  result.heldAfter = connection.leases.heldCount;
  result.ownedAfter = connection.leases.ownedCount;
}
// FP8 tensors and Esiur.QuantizedTensor (docs/tensor-quantized.md, "Live exchange"), against
// sys/quantizer of the server.
if (options.quantized) {
  const quantizer = await connection.get("sys/quantizer");
  const id = quantizer.ResourceInstanceId;
  const index = (name) => quantizer.typeDef.getFunctionByName(name).index;
  const bytesOf = (tensor) => Array.from(tensor.data, Number);
  const describe = (record) => record instanceof QuantizedTensor ? {
    blocks: record.Blocks ?? null,
    packing: record.Packing,
    width: record.Width,
    zeroPoint: record.ZeroPoint ?? null,
    scale: tensorOf(record.Scale),
    values: record.Values instanceof Tensor ? { type: record.Values.toString(), bytes: bytesOf(record.Values) } : null,
  } : { notARecord: String(record) };
  const result = (out.quantized = {});
  result.activations = { type: quantizer.activations.toString(), bytes: bytesOf(quantizer.activations) };
  result.gradients = { type: quantizer.gradients.toString(), bytes: bytesOf(quantizer.gradients) };
  result.weights = describe(quantizer.weights);
  // 1, NaN, -0, the largest finite value and the smallest subnormal.
  const fp8 = (element, values) => new QuantizedTensor({
    Scale: new Tensor(TruIdentifier.Float32, [], new Float32Array([0.5])),
    Values: new Tensor(element, [values.length], new Uint8Array(values)),
  });
  result.e4m3 = describe(await quantizer.negate(fp8(TruIdentifier.Float8E4M3, [0x38, 0x7f, 0x80, 0x7e, 0x01])));
  result.e5m2 = describe(await quantizer.negate(fp8(TruIdentifier.Float8E5M2, [0x3c, 0x7e, 0x80, 0x7b, 0x01])));
  // Per-channel Int8 values of [64, 64], 4 KiB: leased as an argument and as a result.
  const values = Int8Array.from({ length: 64 * 64 }, (_, i) => (i % 251) - 125);
  const perChannel = new QuantizedTensor({
    Blocks: [1, 0],
    Scale: new Tensor(TruIdentifier.Float32, [64], Float32Array.from({ length: 64 }, (_, row) => 1 / (row + 1))),
    Values: new Tensor(TruIdentifier.Int8, [64, 64], values),
  });
  const leasedBack = await quantizer.negate(perChannel);
  result.perChannel = {
    blocks: leasedBack.Blocks,
    type: leasedBack.Values.toString(),
    same: Array.from(leasedBack.Values.data).every((v, i) => v === values[i]),
    scale: Array.from(leasedBack.Scale.data).every((v, row) => v === Math.fround(Math.fround(1 / (row + 1)) * 2)),
  };
  const handled = await connection.invokeWith(id, index("negate"), [perChannel], { leased: true });
  result.handle = { isLease: handled.Values instanceof TensorLease, head: handled.Values?.head?.toString() ?? null };
  const whole = await QuantizedTensor.fromLeased(handled);
  result.handle.loaded = Array.from(whole.Values.data).every((v, i) => v === values[i]);
  handled.Values.release();
  // A record that breaks rule 2: refused here on send, by the node on receipt, and here on receipt.
  const broken = () => new QuantizedTensor({
    Scale: new Tensor(TruIdentifier.Float32, [], new Float32Array([1])),
    Values: new Tensor(TruIdentifier.Int8, [3], new Int8Array([1, 2, 3])),
    Width: 3,
  });
  try { quantizer.negate(broken()); result.onSend = "no error"; } catch (e) { result.onSend = message(e); }
  const unchecked = broken();
  unchecked.validate = () => {};
  result.argument = await refused(() => quantizer.negate(unchecked));
  result.reply = await refused(() => quantizer.broken());
  await sleep(200);
  result.heldAfter = connection.leases.heldCount;
  result.ownedAfter = connection.leases.ownedCount;
}
// Ragged tensors (docs/tensor-ragged.md), against sys/tokenizer of the server.
if (options.ragged) {
  const tokenizer = await connection.get("sys/tokenizer");
  const id = tokenizer.ResourceInstanceId;
  const offsetsOf = (value) => value.offsets.map((o) => Array.from(o));
  const raggedOf = (value) => value instanceof RaggedTensor
    ? { type: value.toString(), offsets: offsetsOf(value), values: Array.from(value.values.data, Number) }
    : { notRagged: String(value) };
  const rowsOf = (value) => {
    const offsets = value.offsets[0];
    return Array.from({ length: offsets.length - 1 }, (_, r) => Array.from(value.values.data.slice(offsets[r], offsets[r + 1]), Number));
  };
  const result = (out.ragged = {});
  result.tokens = raggedOf(tokenizer.tokens);
  const head = tokenizer.getTensorHead("long");
  result.head = head ? { type: head.toString(), values: head.describeWithValues().split(" with values ")[1], offsets: head.ragged.offsets.map((o) => Array.from(o)) } : null;
  result.rows = raggedOf(await tokenizer.getRows("long", 1, 2));
  const loaded = await tokenizer.loadTensor("long");
  result.loaded = { type: loaded.toString(), same: Array.from(loaded.values.data).every((v, i) => v === i) };
  const before = tokenizer.getAge("tokens");
  await tokenizer.setToken(4, 50);
  for (let i = 0; i < 100 && tokenizer.getAge("tokens") === before; i++) await sleep(20);
  result.region = rowsOf(tokenizer.tokens);
  await tokenizer.setRows("tokens", 1, [[30, 40, 50], [60]]);
  const written = tokenizer.getAge("tokens");
  for (let i = 0; i < 100 && rowsOf(tokenizer.tokens)[2][0] !== 60; i++) await sleep(20);
  result.setRows = rowsOf(tokenizer.tokens);
  result.writtenAge = written;
  const ids = new RaggedTensor(t.i32, [3, "~"], [[0, 3, 3, 5]], new Tensor(t.i32, [5], new Int32Array([101, 7592, 102, 101, 102])));
  result.embed = raggedOf(await tokenizer.embed(ids));
  // 8000 bytes: above the node's limit as a result, and above this client's as an argument.
  const made = await tokenizer.make(4, 500);
  result.made = { type: made.toString(), offsets: offsetsOf(made), counts: Array.from(made.values.data).every((v, i) => v === i) };
  const handle = await connection.invokeWith(id, tokenizer.typeDef.getFunctionByName("make").index, [4, 500], { leased: true });
  result.handle = { head: handle.head?.toString() ?? null, region: Array.from((await handle.getRegion([1500], [3])).data, Number) };
  handle.release();
  result.total = await tokenizer.total(made);
  const index = tokenizer.typeDef.getPropertyByName("tokens").index;
  result.regionValue = await refused(() => connection.sendSetPropertyRegion(id, index, null, [0],
    new RaggedTensor(t.i32, [1, "~"], [[0, 1]], new Tensor(t.i32, [1], new Int32Array([1])))));
  await sleep(200);
  result.heldAfter = connection.leases.heldCount;
  result.ownedAfter = connection.leases.ownedCount;
}
if (options.bound) {
  const bound = await connection.get("sys/node");
  out.bound = { head: bound.getTensorHead("weights")?.toString() ?? null, weights: tensorOf(bound.weights) };
}
print(out);

const line = await new Promise((resolve) => {
  process.stdin.once("data", resolve);
  process.stdin.resume();
});
let instruction = {};
try { instruction = JSON.parse(String(line)); } catch { /* "go" */ }
await sleep(300);

// The server owns the lease; this client holds it.
let lease = null;
if (instruction.lease) {
  const { id, shape, missing } = instruction.lease;
  const handle = connection.leases.createHandle(new LeaseRef(id, new TensorHead(t.f32, shape)), "result");
  lease = {};
  lease.region = tensorOf(await handle.getRegion([1, 2], [2, 2]));
  const progress = [];
  const loaded = await handle.load({ onProgress: (done, total) => progress.push([done, total]) });
  lease.progress = progress;
  lease.loaded = { type: loaded.toString(), counts: Array.from(loaded.data).every((v, i) => v === i) };
  handle.release();
  lease.released = handle.isReleased;
  const unknown = connection.leases.createHandle(new LeaseRef(missing, new TensorHead(t.f32, [1])), "result");
  lease.missing = await refused(() => unknown.load());
}
print({
  phase: "final",
  visits: greeter.visits,
  label: greeter.label,
  partnerId: greeter.partner?.ResourceInstanceId ?? null,
  pings: [...pings],
  ticks: [...ticks],
  model: model ? tensorOf(model.weights) : null,
  lease,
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
