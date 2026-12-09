// Starts a real esiur-ts EpServer (WebSocket) for the interop tests: it bundles the esiur-ts SOURCE
// with esbuild, serves two resources (sys/greeter, sys/other) that refer to each other and one with a
// tensor property (sys/model) and one with tensors above the node's inlineTensorLimit (sys/large), prints {"port": ..., "greeterId": ..., "otherId": ...} on one
// line, and runs until stdin closes. sys/leaser makes this node the owner of a lease on its
// connections (docs/tensor-arguments.md), for a Python holder to read. sys/calls takes tensors above
// the limits as arguments and returns them as results, served by leases. sys/quantizer has FP8 tensor
// properties and an Esiur.QuantizedTensor property, and a function that takes and returns the record
// (docs/tensor-quantized.md, "Live exchange"). sys/tokenizer has ragged tensor properties, one of
// them above the inlineTensorLimit, and functions that take and return ragged tensors
// (docs/tensor-ragged.md). sys/waiter has a function that takes its time, for calls with a deadline
// (docs/call-deadline.md).
// Usage: node tools/ts-test-server.mjs [path-to-esiur-ts]
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const root = resolve(process.argv[2] ?? "../esiur-ts").replaceAll("\\", "/");
const { build } = await import(pathToFileURL(resolve(root, "node_modules/esbuild/lib/main.js")).href);

const entry = /* ts */ `
import { EpServer } from "${root}/src/protocol/EpServer.ts";
import { Warehouse } from "${root}/src/resource/Warehouse.ts";
import { MemoryStore } from "${root}/src/stores/MemoryStore.ts";
import { Resource } from "${root}/src/resource/Resource.ts";
import { Export, AutoDelivered, RegionWritable, event, type EventSource } from "${root}/src/resource/decorators.ts";
import { t } from "${root}/src/data/descriptors.ts";
import { Tensor, toBFloat16Bits, fromBFloat16Bits } from "${root}/src/data/Tensor.ts";
import { Ruling } from "${root}/src/security/permissions/Ruling.ts";
import { PasswordAuthenticationProvider, IdentityPassword, PasswordHash } from "${root}/src/security/providers/index.ts";
import { AesEncryptionProvider } from "${root}/src/security/cryptography/AesEncryptionProvider.ts";
import { stringToBytes } from "${root}/src/data/DC.ts";
import { TensorLease } from "${root}/src/protocol/index.ts";
import type { InvocationContext } from "${root}/src/protocol/CallDeadline.ts";
import { QuantizedTensor } from "${root}/src/resource/QuantizedTensor.ts";
import { TruIdentifier } from "${root}/src/data/TruIdentifier.ts";
import { RaggedTensor } from "${root}/src/data/RaggedTensor.ts";
import { RAGGED } from "${root}/src/data/Tru.ts";

// Writing a property is denied unless a permissions manager allows it; this one allows everything.
class AllowAll {
  managerCategory = "permissions" as const;
  settings = undefined;
  applicable() { return Ruling.Allowed; }
  initialize() { return true; }
}

// Password accounts: clients log in as alice/wonderland; this node proves itself as server/srv-secret.
class Accounts extends PasswordAuthenticationProvider {
  hosted = new Map([["alice", PasswordAuthenticationProvider.createCredential(stringToBytes("wonderland"))]]);
  secrets = new Map([["server", stringToBytes("srv-secret")]]);
  getHostedAccountCredential(identity) { return this.hosted.get(identity) ?? new PasswordHash(); }
  getSelfIdentityAndCredential() { return new IdentityPassword("server", this.secrets.get("server")); }
  getSelfCredential(identity) { return this.secrets.get(identity) ?? null; }
}

class Greeter extends Resource {
  @Export(t.i32) accessor visits = 0;
  @Export(t.string) accessor label = "hello";
  @Export(t.resource) accessor partner: Resource | null = null;
  @Export(t.string) ping: EventSource<string> = event<string>();
  @Export(t.string) @AutoDelivered() tick: EventSource<string> = event<string>();

  @Export(t.string, [t.string]) greet(name: string): string {
    this.visits++;
    return "Hi " + name;
  }
  @Export(t.void, [t.string]) firePing(message: string): void {
    this.ping.emit(message);
  }
  @Export(t.void, [t.string]) fireTick(message: string): void {
    this.tick.emit(message);
  }
  @Export(t.list(t.i32), [t.i32]) range(count: number): number[] {
    return Array.from({ length: count }, (_, i) => i);
  }
  @Export(t.resource, [t.resource]) echo(resource: Resource): Resource {
    return resource;
  }
  @Export(t.i32, [t.i32, t.i32]) add(a: number, b: number): number {
    return a + b;
  }
  @Export(t.void) fail(): void {
    throw new Error("boom");
  }
}

// A tensor property that is replaced whole (reset) and changed in part (fillRow).
class Model extends Resource {
  @Export(t.tensor(t.f32, [2, 3])) accessor weights = Model.initial();
  @Export(t.list(t.f32)) accessor levels = [1.5, 2.5];

  static initial(): Tensor {
    return new Tensor(t.f32, [2, 3], new Float32Array([0.5, 0.25, 1, 2, 3, 4]));
  }
  @Export(t.void) reset(): void {
    this.weights = Model.initial();
  }
  @Export(t.void, [t.i32, t.f32]) fillRow(row: number, value: number): void {
    (this.weights.data as Float32Array).fill(value, row * 3, row * 3 + 3);
    this.instance!.modifiedRegion("weights", [row, 0], [1, 3]);
  }
  @Export(t.tensor(t.f32), [t.tensor(t.f32)]) double(input: Tensor): Tensor {
    return new Tensor(t.f32, input.shape, Float32Array.from(input.data as Float32Array, (v) => v * 2));
  }
  @Export(t.tensor(t.i16, [null]), [t.i32]) count(length: number): Tensor {
    return new Tensor(t.i16, [length], Int16Array.from({ length }, (_, i) => i));
  }
  // BFloat16 elements (bit patterns) doubled through float; a NaN is passed back as its bits.
  @Export(t.tensor(t.bf16), [t.tensor(t.bf16)]) twice(input: Tensor): Tensor {
    const isNaN = (bits: number) => (bits & 0x7f80) === 0x7f80 && (bits & 0x7f) !== 0;
    const doubled = Uint16Array.from(input.data as Uint16Array, (bits) =>
      isNaN(bits) ? bits : toBFloat16Bits(2 * fromBFloat16Bits(bits)));
    return new Tensor(t.bf16, input.shape, doubled);
  }
}

// Tensors of 65536 bytes, above the inlineTensorLimit of this node: they reach a client as heads.
// weights accepts region writes (unless refusal is set), fixed does not.
class Large extends Resource {
  @Export(t.tensor(t.f32, [64, 256])) @RegionWritable() accessor weights = Large.initial();
  @Export(t.tensor(t.f32, [64, 256])) accessor fixed = Large.initial();
  @Export(t.string) accessor refusal = "";
  @Export(t.i32) accessor writes = 0;

  static initial(): Tensor {
    return new Tensor(t.f32, [64, 256], Float32Array.from({ length: 64 * 256 }, (_, i) => i));
  }
  onRegionWriting(name: string): void {
    if (this.refusal) throw new Error(this.refusal);
    this.writes++;
  }
  @Export(t.void) reset(): void {
    this.refusal = "";
    this.weights = Large.initial();
  }
  @Export(t.void, [t.i32, t.i32, t.f32]) fillRows(row: number, count: number, value: number): void {
    (this.weights.data as Float32Array).fill(value, row * 256, (row + count) * 256);
    this.instance!.modifiedRegion("weights", [row, 0], [count, 256]);
  }
}

// lend(rows, columns) registers a result lease of a Float32[rows, columns] tensor whose element i is
// i on every open connection of this node (a fresh connection's first is lease 1, the next 3) and
// returns how many connections it was registered on. owned() is the leases this node owns.
class Leaser extends Resource {
  @Export(t.i32, [t.i32, t.i32]) lend(rows: number, columns: number): number {
    const tensor = new Tensor(t.f32, [rows, columns], Float32Array.from({ length: rows * columns }, (_, i) => i));
    let count = 0;
    for (const connection of server.connections) {
      try {
        connection.leases.registerOwnedLease(tensor, { idle: true });
        count++;
      } catch {
        /* a connection that is closing */
      }
    }
    return count;
  }
  @Export(t.i32) owned(): number {
    let count = 0;
    for (const connection of server.connections) count += connection.leases.ownedCount;
    return count;
  }
}

// Tensors above the limits as arguments and results (docs/tensor-arguments.md, layer 3). Element i of
// a made tensor is i. corner and passBack take the handle of a leased argument; bounded declares
// its argument at most 1024 bytes; ownedLeases() and heldLeases() count this node's leases.
const counting = (rows: number, columns: number): Tensor =>
  new Tensor(t.f32, [rows, columns], Float32Array.from({ length: rows * columns }, (_, i) => i));
const total = (tensor: Tensor): number => {
  let sum = 0;
  for (const value of tensor.data as Float32Array) sum += value;
  return sum;
};
class Calls extends Resource {
  @Export(t.f64, [t.tensor(t.f32)]) sum(x: Tensor): number {
    return total(x);
  }
  @Export(t.tensor(t.f32), [t.i32, t.i32]) make(rows: number, columns: number): Tensor {
    return counting(rows, columns);
  }
  @Export(t.tensor(t.f32), [t.tensor(t.f32)]) echo(x: Tensor): Tensor {
    return x;
  }
  @Export(t.f64, [t.tensor(t.f32), t.tensor(t.f32), t.tensor(t.f32)]) three(a: Tensor, b: Tensor, c: Tensor): number {
    return total(a) + 1000 * total(b) + 1_000_000 * total(c);
  }
  @Export(t.f64, [t.tensor(t.f32)], { arguments: [{ lease: true }] }) async corner(x: TensorLease): Promise<number> {
    const region = await x.getRegion([1, 1], [1, 2]);
    const values = region.data as Float32Array;
    return values[0] + values[1];
  }
  @Export(t.tensor(t.f32), [t.tensor(t.f32)], { arguments: [{ lease: true }] }) passBack(x: TensorLease): TensorLease {
    return x;
  }
  @Export(t.f64, [t.tensor(t.f32, [null, 4])]) shaped(x: Tensor): number {
    return total(x);
  }
  @Export(t.f64, [t.tensor(t.f32)], { arguments: [{ maximumBytes: 1024 }] }) bounded(x: Tensor): number {
    return total(x);
  }
  @Export(t.i32) ownedLeases(): number {
    let count = 0;
    for (const connection of server.connections) count += connection.leases.ownedCount;
    return count;
  }
  @Export(t.i32) heldLeases(): number {
    let count = 0;
    for (const connection of server.connections) count += connection.leases.heldCount;
    return count;
  }
}

// wait(ms) gives ms back after that long, for calls with a deadline (docs/call-deadline.md); state()
// is how many calls of it have started, and how many were told to stop.
class Waiter extends Resource {
  started = 0;
  stopped = 0;
  @Export(t.i32, [t.i32], { context: true }) wait(ms: number, call: InvocationContext): Promise<number> {
    this.started++;
    call.signal.addEventListener("abort", () => this.stopped++);
    return new Promise((resolve) => setTimeout(resolve, ms, ms));
  }
  @Export(t.list(t.i32)) state(): number[] {
    return [this.started, this.stopped];
  }
}

// FP8 tensors and the well-known Esiur.QuantizedTensor (docs/tensor-quantized.md, "Live exchange").
// negate gives every FP8 value with its sign changed, which is exact, and the scale doubled; other
// values come back as they came. broken gives a record that breaks rule 2 without checking it, so
// the caller refuses it on receipt.
const fp8Bits = (element: TruIdentifier, shape: number[], bytes: number[]): Tensor =>
  new Tensor(element, shape, new Uint8Array(bytes));
class Quantizer extends Resource {
  received = 0;
  @Export(t.tensor(t.f8e4m3)) accessor activations: unknown = fp8Bits(TruIdentifier.Float8E4M3, [2, 2], [0x38, 0xc0, 0x30, 0x7e]);
  @Export(t.tensor(t.f8e5m2)) accessor gradients: unknown = fp8Bits(TruIdentifier.Float8E5M2, [3], [0x3c, 0x7c, 0x7e]);
  @Export(t.nullable(t.quantizedTensor)) accessor weights: unknown = new QuantizedTensor({
    Scale: new Tensor(TruIdentifier.Float32, [], new Float32Array([0.5])),
    Values: fp8Bits(TruIdentifier.Float8E4M3, [5], [0x38, 0x7f, 0x80, 0x7e, 0x01]),
  });

  @Export(t.quantizedTensor, [t.quantizedTensor]) negate(record: QuantizedTensor): QuantizedTensor {
    this.received++;
    const values = record.Values as Tensor;
    const scale = record.Scale as Tensor;
    const fp8 = values.element === TruIdentifier.Float8E4M3 || values.element === TruIdentifier.Float8E5M2;
    return new QuantizedTensor({
      Axis: record.Axis,
      BlockSize: record.BlockSize,
      Packing: record.Packing,
      Scale: new Tensor(TruIdentifier.Float32, scale.shape, (scale.data as Float32Array).map((v) => v * 2)),
      Values: fp8 ? new Tensor(values.element, values.shape, (values.data as Uint8Array).map((b) => b ^ 0x80)) : values,
      Width: record.Width,
      ZeroPoint: record.ZeroPoint,
    });
  }
  @Export(t.quantizedTensor) broken(): QuantizedTensor {
    const record = new QuantizedTensor({
      Scale: new Tensor(TruIdentifier.Float32, [], new Float32Array([1])),
      Values: new Tensor(TruIdentifier.Int8, [3], new Int8Array([1, 2, 3])),
      Width: 3,
    });
    (record as { validate: () => void }).validate = () => {};
    return record;
  }
  @Export(t.i32) receivedCount(): number {
    return this.received;
  }
}

// Ragged tensors (docs/tensor-ragged.md). tokens is inline and region writable; long has 8000 bytes
// of values, above the inlineTensorLimit, so it reaches a client as a ragged head. embed gives each
// token's id four times as Float32; total sums a ragged argument; make builds a ragged value of
// rows rows of length elements, element i being i, which is leased when above the limits; echo gives
// back what it was given.
const tokenBatch = () =>
  new RaggedTensor(t.i32, [3, RAGGED], [[0, 2, 5, 6]], new Tensor(t.i32, [6], new Int32Array([1, 2, 3, 4, 5, 6])));
const longBatch = () =>
  new RaggedTensor(t.f32, [3, RAGGED], [[0, 1000, 1000, 2000]], new Tensor(t.f32, [2000], Float32Array.from({ length: 2000 }, (_, i) => i)));
class Tokenizer extends Resource {
  @Export(t.ragged(t.i32, [null, RAGGED])) @RegionWritable() accessor tokens: unknown = tokenBatch();
  @Export(t.ragged(t.f32, [null, RAGGED])) @RegionWritable() accessor long: unknown = longBatch();

  @Export(t.void) reset(): void {
    this.tokens = tokenBatch();
    this.long = longBatch();
  }
  @Export(t.void, [t.i32, t.i32]) setToken(index: number, value: number): void {
    ((this.tokens as RaggedTensor).values.data as Int32Array)[index] = value;
    this.instance!.modifiedRegion("tokens", [index], [1]);
  }
  @Export(t.ragged(t.f32, [null, RAGGED, 4]), [t.ragged(t.i32, [null, RAGGED])]) embed(ids: RaggedTensor): RaggedTensor {
    const ints = ids.values.data as Int32Array;
    const values = Float32Array.from({ length: ints.length * 4 }, (_, i) => ints[i >> 2]);
    return new RaggedTensor(t.f32, [ids.rowCount, RAGGED, 4], ids.offsets, new Tensor(t.f32, [ints.length, 4], values));
  }
  @Export(t.f64, [t.ragged(t.f32, [null, RAGGED])]) total(x: RaggedTensor): number {
    let sum = 0;
    for (const value of x.values.data as Float32Array) sum += value;
    return sum;
  }
  @Export(t.ragged(t.f32, [null, RAGGED]), [t.i32, t.i32]) make(rows: number, length: number): RaggedTensor {
    const offsets = Array.from({ length: rows + 1 }, (_, i) => i * length);
    return new RaggedTensor(t.f32, [rows, RAGGED], [offsets], new Tensor(t.f32, [rows * length], Float32Array.from({ length: rows * length }, (_, i) => i)));
  }
  @Export(t.ragged(t.i32, [null, RAGGED]), [t.ragged(t.i32, [null, RAGGED])]) echo(x: RaggedTensor): RaggedTensor {
    return x;
  }
  @Export(t.string, [t.ragged(t.i32)]) describe(x: RaggedTensor): string {
    return x.toString() + " " + x.offsets.map((o) => Array.from(o).join(",")).join(";");
  }
}

const warehouse = new Warehouse();
warehouse.registerManager(new AllowAll() as never, true);
warehouse.registerAuthenticationProvider(new Accounts());
warehouse.registerEncryptionProvider(new AesEncryptionProvider());
await warehouse.put("sys", new MemoryStore());
const greeter = await warehouse.put("sys/greeter", new Greeter());
const other = await warehouse.put("sys/other", new Greeter());
await warehouse.put("sys/model", new Model());
await warehouse.put("sys/large", new Large());
await warehouse.put("sys/leaser", new Leaser());
await warehouse.put("sys/calls", new Calls());
await warehouse.put("sys/waiter", new Waiter());
await warehouse.put("sys/quantizer", new Quantizer());
await warehouse.put("sys/tokenizer", new Tokenizer());
await warehouse.open();
// Two resources that refer to each other.
greeter.partner = other;
other.partner = greeter;
// 4096 bytes: the 24-byte tensors of sys/model stay inline, those of sys/large become heads.
const server = await EpServer.listen({ port: 0, host: "127.0.0.1", warehouse, inlineTensorLimit: 4096 });
console.log(JSON.stringify({ port: server.port, greeterId: greeter.instance!.id, otherId: other.instance!.id }));

process.stdin.resume();
process.stdin.on("end", async () => {
  await server.close();
  process.exit(0);
});
`;

const dir = mkdtempSync(join(tmpdir(), "esiur-server-"));
const file = join(dir, "server.mjs");
try {
  const result = await build({
    stdin: { contents: entry, resolveDir: root, loader: "ts", sourcefile: "server.ts" },
    bundle: true, write: false, platform: "node", format: "esm", target: "es2022",
    // ws is CommonJS and optionally requires native add-ons; the bundle needs a `require`.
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
  throw error;
}
