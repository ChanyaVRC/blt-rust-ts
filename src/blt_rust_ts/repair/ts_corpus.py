"""Curated standalone strict TypeScript (ES2022) code-repair clusters for Train & Eval.

Design guarantees:
- Train clusters (16) and Held-out Eval clusters (8) are strictly disjoint by domain,
  cluster_id, file_path, and exported symbol names (0 overlap).
- Every clean reference compiles cleanly under `tsc --noEmit --strict --target ES2022`
  and passes its hidden Node.js runtime assertion harness.
- Mutations cover all 7 categories:
    `ts_type_mismatch`, `ts_null_narrowing`, `ts_return_type`, `ts_property_typo`,
    `ts_readonly_violation`, `ts_generic_arg_mismatch`, `ts_multi_bug`.
"""

from __future__ import annotations

from blt_rust_ts.repair.rust_corpus import CodeCluster, MutationSpec

TS_TRAIN_CLUSTERS: tuple[CodeCluster, ...] = (
    CodeCluster(
        cluster_id="ts_train_price_total",
        split="train",
        language="typescript",
        file_path="src/priceTotal.ts",
        clean_code="""\
export interface LineItem {
  readonly sku: string;
  readonly price: number;
  readonly qty: number;
}

export function calcSubtotal(items: readonly LineItem[]): number {
  let sum = 0;
  for (const item of items) {
    sum += item.price * item.qty;
  }
  return sum;
}
""",
        required_declarations=("export interface LineItem", "export function calcSubtotal("),
        test_snippet="""\
const res = calcSubtotal([{ sku: "a", price: 12, qty: 2 }, { sku: "b", price: 5, qty: 3 }]);
if (res !== 39) throw new Error(`expected 39, got ${res}`);
""",
        mutations=(
            MutationSpec("ts_type_mismatch", (("let sum = 0;", 'let sum: string = "0";'),)),
            MutationSpec("ts_return_type", (("): number {", "): string {"),)),
            MutationSpec("ts_property_typo", (("item.price * item.qty", "item.price * item.quantity"),)),
            MutationSpec("ts_readonly_violation", (("sum += item.price * item.qty;", "item.qty += 1;\n    sum += item.price * item.qty;"),)),
            MutationSpec("ts_multi_bug", (("): number {", "): string {"), ("item.price * item.qty", "item.price * item.quantity"))),
        ),
        train_renames=(
            ("cart_sum", {"LineItem": "CartRow", "calcSubtotal": "sumCartRows", "price": "unitCost", "qty": "count"}),
            ("order_sum", {"LineItem": "OrderLine", "calcSubtotal": "computeOrderTotal", "price": "rate", "qty": "units"}),
        ),
    ),
    CodeCluster(
        cluster_id="ts_train_user_greeting",
        split="train",
        language="typescript",
        file_path="src/userGreeting.ts",
        clean_code="""\
export interface Profile {
  readonly id: number;
  readonly nickname?: string;
}

export function formatGreeting(profile: Profile): string {
  const name = profile.nickname ? profile.nickname.trim() : "guest";
  return `hi ${name}`;
}
""",
        required_declarations=("export interface Profile", "export function formatGreeting("),
        test_snippet="""\
if (formatGreeting({ id: 1, nickname: " ada " }) !== "hi ada") throw new Error("bad nick");
if (formatGreeting({ id: 2 }) !== "hi guest") throw new Error("bad fallback");
""",
        mutations=(
            MutationSpec("ts_null_narrowing", (("const name = profile.nickname ? profile.nickname.trim() : \"guest\";", "const name = profile.nickname.trim();"),)),
            MutationSpec("ts_property_typo", (("profile.nickname ?", "profile.nickName ?"),)),
            MutationSpec("ts_return_type", (("): string {", "): number {"),)),
            MutationSpec("ts_readonly_violation", (("const name =", "profile.id = 0;\n  const name ="),)),
            MutationSpec("ts_multi_bug", (("const name = profile.nickname ? profile.nickname.trim() : \"guest\";", "const name = profile.nickname.trim();"), ("): string {", "): number {"))),
        ),
        train_renames=(
            ("member_label", {"Profile": "MemberInfo", "formatGreeting": "renderWelcome", "nickname": "displayName"}),
            ("acct_badge", {"Profile": "AccountCard", "formatGreeting": "makeBanner", "nickname": "handle"}),
        ),
    ),
    CodeCluster(
        cluster_id="ts_train_pick_field",
        split="train",
        language="typescript",
        file_path="src/pickField.ts",
        clean_code="""\
export function getProp<T, K extends keyof T>(obj: T, key: K): T[K] {
  return obj[key];
}

export function readPort(cfg: { port: number; host: string }): number {
  return getProp(cfg, "port");
}
""",
        required_declarations=("export function getProp<", "export function readPort("),
        test_snippet="""\
if (readPort({ port: 8080, host: "localhost" }) !== 8080) throw new Error("bad port");
""",
        mutations=(
            MutationSpec("ts_generic_arg_mismatch", (("K extends keyof T", "K"),)),
            MutationSpec("ts_generic_arg_mismatch", (('getProp(cfg, "port")', 'getProp(cfg, "host")'),)),
            MutationSpec("ts_property_typo", (('getProp(cfg, "port")', 'getProp(cfg, "ports")'),)),
            MutationSpec("ts_return_type", (("readPort(cfg: { port: number; host: string }): number {", "readPort(cfg: { port: number; host: string }): string {"),)),
            MutationSpec("ts_multi_bug", (("K extends keyof T", "K"), ('getProp(cfg, "port")', 'getProp(cfg, "ports")'))),
        ),
        train_renames=(
            ("field_fetch", {"getProp": "pluckKey", "readPort": "extractTimeout", "port": "timeoutMs"}),
            ("attr_fetch", {"getProp": "selectField", "readPort": "extractLimit", "port": "maxItems"}),
        ),
    ),
    CodeCluster(
        cluster_id="ts_train_readonly_append",
        split="train",
        language="typescript",
        file_path="src/readonlyAppend.ts",
        clean_code="""\
export function appendTag(tags: readonly string[], tag: string): string[] {
  const clean = tag.trim();
  if (clean.length === 0 || tags.includes(clean)) {
    return [...tags];
  }
  return [...tags, clean];
}
""",
        required_declarations=("export function appendTag(",),
        test_snippet="""\
const out = appendTag(["a"], " b ");
if (out.join(",") !== "a,b") throw new Error("bad append");
if (appendTag(["a"], "a").join(",") !== "a") throw new Error("bad dedup");
""",
        mutations=(
            MutationSpec("ts_readonly_violation", (("return [...tags, clean];", "tags.push(clean);\n  return [...tags];"),)),
            MutationSpec("ts_type_mismatch", (("clean.length === 0", 'clean.length === "0"'),)),
            MutationSpec("ts_property_typo", (("clean.length", "clean.lenght"),)),
            MutationSpec("ts_return_type", (("): string[] {", "): string {"),)),
            MutationSpec("ts_multi_bug", (("return [...tags, clean];", "tags.push(clean);\n  return [...tags];"), ("clean.length", "clean.lenght"))),
        ),
        train_renames=(
            ("label_add", {"appendTag": "addLabel", "tags": "labels", "tag": "label"}),
            ("scope_add", {"appendTag": "includeScope", "tags": "scopes", "tag": "scope"}),
        ),
    ),
    CodeCluster(
        cluster_id="ts_train_first_defined",
        split="train",
        language="typescript",
        file_path="src/firstDefined.ts",
        clean_code="""\
export function firstNonNull<T>(values: readonly (T | null | undefined)[]): T | undefined {
  for (const v of values) {
    if (v !== null && v !== undefined) {
      return v;
    }
  }
  return undefined;
}
""",
        required_declarations=("export function firstNonNull<",),
        test_snippet="""\
if (firstNonNull([null, undefined, 7, 9]) !== 7) throw new Error("bad first");
if (firstNonNull([null]) !== undefined) throw new Error("bad empty");
""",
        mutations=(
            MutationSpec("ts_null_narrowing", (("): T | undefined {", "): T {"),)),
            MutationSpec("ts_return_type", (("): T | undefined {", "): string | undefined {"),)),
            MutationSpec("ts_generic_arg_mismatch", (("if (v !== null && v !== undefined) {\n      return v;\n    }", "if (v !== null && v !== undefined) {\n      return String(v);\n    }"),)),
            MutationSpec("ts_readonly_violation", (("for (const v of values) {", "values.pop();\n  for (const v of values) {"),)),
            MutationSpec("ts_multi_bug", (("): T | undefined {", "): T {"), ("for (const v of values) {", "values.pop();\n  for (const v of values) {"))),
        ),
        train_renames=(
            ("coalesce_arr", {"firstNonNull": "coalesceFirst", "values": "candidates"}),
            ("find_present", {"firstNonNull": "pickPresent", "values": "entries"}),
        ),
    ),
    CodeCluster(
        cluster_id="ts_train_parse_int_opt",
        split="train",
        language="typescript",
        file_path="src/parseIntOpt.ts",
        clean_code="""\
export function parsePositive(raw: string | null): number {
  if (raw === null) {
    return 0;
  }
  const n = Number.parseInt(raw.trim(), 10);
  return Number.isNaN(n) || n < 0 ? 0 : n;
}
""",
        required_declarations=("export function parsePositive(",),
        test_snippet="""\
if (parsePositive(" 42 ") !== 42) throw new Error("bad 42");
if (parsePositive(null) !== 0) throw new Error("bad null");
if (parsePositive("-3") !== 0) throw new Error("bad neg");
""",
        mutations=(
            MutationSpec("ts_null_narrowing", (("  if (raw === null) {\n    return 0;\n  }\n", ""),)),
            MutationSpec("ts_type_mismatch", (("return Number.isNaN(n) || n < 0 ? 0 : n;", 'return Number.isNaN(n) || n < 0 ? "0" : n;'),)),
            MutationSpec("ts_return_type", (("): number {", "): boolean {"),)),
            MutationSpec("ts_property_typo", (("raw.trim()", "raw.trm()"),)),
            MutationSpec("ts_multi_bug", (("  if (raw === null) {\n    return 0;\n  }\n", ""), ("): number {", "): boolean {"))),
        ),
        train_renames=(
            ("safe_count", {"parsePositive": "readCount", "raw": "input"}),
            ("nonneg_num", {"parsePositive": "decodeNonNeg", "raw": "text"}),
        ),
    ),
    CodeCluster(
        cluster_id="ts_train_record_sum",
        split="train",
        language="typescript",
        file_path="src/recordSum.ts",
        clean_code="""\
export function sumMetricMap(metrics: Readonly<Record<string, number>>): number {
  let total = 0;
  for (const key of Object.keys(metrics)) {
    total += metrics[key];
  }
  return total;
}
""",
        required_declarations=("export function sumMetricMap(",),
        test_snippet="""\
if (sumMetricMap({ cpu: 4, mem: 6 }) !== 10) throw new Error("bad sum");
if (sumMetricMap({}) !== 0) throw new Error("bad empty");
""",
        mutations=(
            MutationSpec("ts_readonly_violation", (("total += metrics[key];", "metrics[key] = 0;\n    total += metrics[key];"),)),
            MutationSpec("ts_type_mismatch", (("let total = 0;", "let total: boolean = false;"),)),
            MutationSpec("ts_return_type", (("): number {", "): string {"),)),
            MutationSpec("ts_generic_arg_mismatch", (("Record<string, number>", "Record<string, string>"),)),
            MutationSpec("ts_multi_bug", (("Record<string, number>", "Record<string, string>"), ("): number {", "): string {"))),
        ),
        train_renames=(
            ("gauge_total", {"sumMetricMap": "totalGauges", "metrics": "gauges"}),
            ("score_total", {"sumMetricMap": "aggregateScores", "metrics": "scores"}),
        ),
    ),
    CodeCluster(
        cluster_id="ts_train_map_values",
        split="train",
        language="typescript",
        file_path="src/mapValues.ts",
        clean_code="""\
export function mapArray<T, U>(items: readonly T[], fn: (item: T) => U): U[] {
  const out: U[] = [];
  for (const x of items) {
    out.push(fn(x));
  }
  return out;
}
""",
        required_declarations=("export function mapArray<",),
        test_snippet="""\
const out = mapArray([1, 2, 3], (n) => n * 2);
if (out.join(",") !== "2,4,6") throw new Error("bad map");
""",
        mutations=(
            MutationSpec("ts_generic_arg_mismatch", (("const out: U[] = [];", "const out: T[] = [];"),)),
            MutationSpec("ts_return_type", (("): U[] {", "): T[] {"),)),
            MutationSpec("ts_readonly_violation", (("for (const x of items) {", "items.reverse();\n  for (const x of items) {"),)),
            MutationSpec("ts_property_typo", (("out.push(fn(x));", "out.pus(fn(x));"),)),
            MutationSpec("ts_multi_bug", (("const out: U[] = [];", "const out: T[] = [];"), ("out.push(fn(x));", "out.pus(fn(x));"))),
        ),
        train_renames=(
            ("transform_list", {"mapArray": "projectList", "items": "list", "out": "mapped"}),
            ("convert_seq", {"mapArray": "convertItems", "items": "seq", "out": "res"}),
        ),
    ),
    CodeCluster(
        cluster_id="ts_train_route_match",
        split="train",
        language="typescript",
        file_path="src/routeMatch.ts",
        clean_code="""\
export interface RouteSpec {
  readonly method: "GET" | "POST";
  readonly path: string;
}

export function isGetPath(route: RouteSpec, target: string): boolean {
  return route.method === "GET" && route.path === target;
}
""",
        required_declarations=("export interface RouteSpec", "export function isGetPath("),
        test_snippet="""\
if (!isGetPath({ method: "GET", path: "/ok" }, "/ok")) throw new Error("should match");
if (isGetPath({ method: "POST", path: "/ok" }, "/ok")) throw new Error("post mismatch");
""",
        mutations=(
            MutationSpec("ts_type_mismatch", (('route.method === "GET"', 'route.method === "PATCH"'),)),
            MutationSpec("ts_property_typo", (("route.path === target", "route.pathname === target"),)),
            MutationSpec("ts_return_type", (("): boolean {", "): string {"),)),
            MutationSpec("ts_readonly_violation", (("return route.method", 'route.path = target;\n  return route.method'),)),
            MutationSpec("ts_multi_bug", (("route.path === target", "route.pathname === target"), ("): boolean {", "): string {"))),
        ),
        train_renames=(
            ("endpoint_chk", {"RouteSpec": "EndpointDef", "isGetPath": "matchesGetEndpoint", "route": "ep"}),
            ("handler_chk", {"RouteSpec": "HandlerRule", "isGetPath": "isReadRule", "route": "rule"}),
        ),
    ),
    CodeCluster(
        cluster_id="ts_train_clamp_num",
        split="train",
        language="typescript",
        file_path="src/clampNum.ts",
        clean_code="""\
export function clampNumber(value: number, min: number, max: number): number {
  if (value < min) {
    return min;
  }
  if (value > max) {
    return max;
  }
  return value;
}
""",
        required_declarations=("export function clampNumber(",),
        test_snippet="""\
if (clampNumber(-2, 0, 10) !== 0) throw new Error("bad lo");
if (clampNumber(20, 0, 10) !== 10) throw new Error("bad hi");
if (clampNumber(5, 0, 10) !== 5) throw new Error("bad mid");
""",
        mutations=(
            MutationSpec("ts_return_type", (("  return value;\n}", "}"),)),
            MutationSpec("ts_type_mismatch", (("max: number", "max: string"),)),
            MutationSpec("ts_return_type", (("): number {", "): string {"),)),
            MutationSpec("ts_multi_bug", (("max: number", "max: string"), ("): number {", "): string {"))),
        ),
        train_renames=(
            ("bound_val", {"clampNumber": "boundValue", "value": "num", "min": "lo", "max": "hi"}),
            ("limit_val", {"clampNumber": "limitRange", "value": "x", "min": "low", "max": "high"}),
        ),
    ),
    CodeCluster(
        cluster_id="ts_train_cache_entry",
        split="train",
        language="typescript",
        file_path="src/cacheEntry.ts",
        clean_code="""\
export interface CacheItem<T> {
  readonly value: T;
  readonly expiresAt: number;
}

export function readFresh<T>(entry: CacheItem<T> | undefined, nowMs: number): T | null {
  if (!entry || entry.expiresAt <= nowMs) {
    return null;
  }
  return entry.value;
}
""",
        required_declarations=("export interface CacheItem<", "export function readFresh<"),
        test_snippet="""\
if (readFresh({ value: "ok", expiresAt: 100 }, 50) !== "ok") throw new Error("bad fresh");
if (readFresh({ value: "ok", expiresAt: 100 }, 150) !== null) throw new Error("bad expired");
if (readFresh(undefined, 50) !== null) throw new Error("bad undef");
""",
        mutations=(
            MutationSpec("ts_null_narrowing", (("if (!entry || entry.expiresAt <= nowMs) {", "if (entry.expiresAt <= nowMs) {"),)),
            MutationSpec("ts_property_typo", (("entry.expiresAt", "entry.expireAt"),)),
            MutationSpec("ts_generic_arg_mismatch", (("): T | null {", "): string | null {"),)),
            MutationSpec("ts_readonly_violation", (("return entry.value;", "entry.expiresAt = nowMs;\n  return entry.value;"),)),
            MutationSpec("ts_multi_bug", (("if (!entry || entry.expiresAt <= nowMs) {", "if (entry.expiresAt <= nowMs) {"), ("entry.expiresAt", "entry.expireAt"))),
        ),
        train_renames=(
            ("ttl_slot", {"CacheItem": "TtlSlot", "readFresh": "getActiveSlot", "expiresAt": "deadlineMs"}),
            ("memo_box", {"CacheItem": "MemoEntry", "readFresh": "unwrapValid", "expiresAt": "validUntil"}),
        ),
    ),
    CodeCluster(
        cluster_id="ts_train_slug_join",
        split="train",
        language="typescript",
        file_path="src/slugJoin.ts",
        clean_code="""\
export function buildSlug(parts: readonly string[]): string {
  const cleaned: string[] = [];
  for (const part of parts) {
    const trimmed = part.trim().toLowerCase();
    if (trimmed.length > 0) {
      cleaned.push(trimmed);
    }
  }
  return cleaned.join("-");
}
""",
        required_declarations=("export function buildSlug(",),
        test_snippet="""\
if (buildSlug([" Hello ", "", "World"]) !== "hello-world") throw new Error("bad slug");
""",
        mutations=(
            MutationSpec("ts_type_mismatch", (("const cleaned: string[] = [];", "const cleaned: number[] = [];"),)),
            MutationSpec("ts_property_typo", (("part.trim().toLowerCase()", "part.trim().toLowercase()"),)),
            MutationSpec("ts_readonly_violation", (("for (const part of parts) {", "parts.sort();\n  for (const part of parts) {"),)),
            MutationSpec("ts_return_type", (("): string {", "): string[] {"),)),
            MutationSpec("ts_multi_bug", (("const cleaned: string[] = [];", "const cleaned: number[] = [];"), ("part.trim().toLowerCase()", "part.trim().toLowercase()"))),
        ),
        train_renames=(
            ("path_key", {"buildSlug": "makePathSlug", "parts": "segments", "cleaned": "tokens"}),
            ("url_slug", {"buildSlug": "joinSlugParts", "parts": "words", "cleaned": "norm"}),
        ),
    ),
    CodeCluster(
        cluster_id="ts_train_env_flag",
        split="train",
        language="typescript",
        file_path="src/envFlag.ts",
        clean_code="""\
export function isFlagEnabled(env: Readonly<Record<string, string | undefined>>, name: string): boolean {
  const raw = env[name];
  if (raw === undefined) {
    return false;
  }
  return raw.toLowerCase() === "true" || raw === "1";
}
""",
        required_declarations=("export function isFlagEnabled(",),
        test_snippet="""\
if (!isFlagEnabled({ DEBUG: "TRUE" }, "DEBUG")) throw new Error("bad true");
if (isFlagEnabled({}, "DEBUG")) throw new Error("bad missing");
""",
        mutations=(
            MutationSpec("ts_null_narrowing", (("  if (raw === undefined) {\n    return false;\n  }\n", ""),)),
            MutationSpec("ts_type_mismatch", (('raw === "1"', "raw === 1"),)),
            MutationSpec("ts_readonly_violation", (("const raw = env[name];", 'env[name] = "0";\n  const raw = env[name];'),)),
            MutationSpec("ts_return_type", (("): boolean {", "): string {"),)),
            MutationSpec("ts_multi_bug", (("  if (raw === undefined) {\n    return false;\n  }\n", ""), ('raw === "1"', "raw === 1"))),
        ),
        train_renames=(
            ("feat_toggle", {"isFlagEnabled": "checkToggle", "env": "flags", "name": "key"}),
            ("opt_switch", {"isFlagEnabled": "isOptionOn", "env": "config", "name": "flag"}),
        ),
    ),
    CodeCluster(
        cluster_id="ts_train_tuple_pair",
        split="train",
        language="typescript",
        file_path="src/tuplePair.ts",
        clean_code="""\
export function zipLengths(a: readonly string[], b: readonly string[]): [number, number] {
  return [a.length, b.length];
}
""",
        required_declarations=("export function zipLengths(",),
        test_snippet="""\
const [x, y] = zipLengths(["a", "b"], ["c"]);
if (x !== 2 || y !== 1) throw new Error("bad lengths");
""",
        mutations=(
            MutationSpec("ts_return_type", (("): [number, number] {", "): [number, string] {"),)),
            MutationSpec("ts_property_typo", (("b.length", "b.lenght"),)),
            MutationSpec("ts_readonly_violation", (("return [a.length, b.length];", 'a.push("x");\n  return [a.length, b.length];'),)),
            MutationSpec("ts_type_mismatch", (("return [a.length, b.length];", "return [a.length, b.length, 0];"),)),
        ),
        train_renames=(
            ("pair_sizes", {"zipLengths": "measurePairSizes"}),
            ("dual_counts", {"zipLengths": "countBothArrays"}),
        ),
    ),
    CodeCluster(
        cluster_id="ts_train_min_by",
        split="train",
        language="typescript",
        file_path="src/minBy.ts",
        clean_code="""\
export function minByScore<T extends { readonly score: number }>(items: readonly T[]): T | null {
  if (items.length === 0) {
    return null;
  }
  let best = items[0];
  for (const item of items) {
    if (item.score < best.score) {
      best = item;
    }
  }
  return best;
}
""",
        required_declarations=("export function minByScore<",),
        test_snippet="""\
const b = minByScore([{ id: 1, score: 9 }, { id: 2, score: 3 }]);
if (!b || b.id !== 2) throw new Error("bad min");
if (minByScore([]) !== null) throw new Error("bad empty");
""",
        mutations=(
            MutationSpec("ts_generic_arg_mismatch", (("T extends { readonly score: number }", "T"),)),
            MutationSpec("ts_property_typo", (("item.score < best.score", "item.scores < best.score"),)),
            MutationSpec("ts_return_type", (("): T | null {", "): T {"),)),
            MutationSpec("ts_readonly_violation", (("let best = items[0];", "items[0].score = 0;\n  let best = items[0];"),)),
            MutationSpec("ts_multi_bug", (("T extends { readonly score: number }", "T"), ("): T | null {", "): T {"))),
        ),
        train_renames=(
            ("low_cost", {"minByScore": "lowestCostItem", "score": "cost", "best": "cheapest"}),
            ("min_rank", {"minByScore": "pickLowestRank", "score": "rank", "best": "winner"}),
        ),
    ),
    CodeCluster(
        cluster_id="ts_train_result_union",
        split="train",
        language="typescript",
        file_path="src/resultUnion.ts",
        clean_code="""\
export type ParseOutcome =
  | { readonly ok: true; readonly value: number }
  | { readonly ok: false; readonly error: string };

export function unwrapOrDefault(res: ParseOutcome, fallback: number): number {
  if (res.ok) {
    return res.value;
  }
  return fallback;
}
""",
        required_declarations=("export type ParseOutcome", "export function unwrapOrDefault("),
        test_snippet="""\
if (unwrapOrDefault({ ok: true, value: 9 }, 0) !== 9) throw new Error("bad ok");
if (unwrapOrDefault({ ok: false, error: "e" }, 5) !== 5) throw new Error("bad err");
""",
        mutations=(
            MutationSpec("ts_null_narrowing", (("if (res.ok) {\n    return res.value;\n  }\n  return fallback;", "return res.value;"),)),
            MutationSpec("ts_property_typo", (("return res.value;", "return res.val;"),)),
            MutationSpec("ts_type_mismatch", (("fallback: number", "fallback: string"),)),
            MutationSpec("ts_readonly_violation", (("return res.value;", "res.value = fallback;\n    return res.value;"),)),
            MutationSpec("ts_multi_bug", (("fallback: number", "fallback: string"), ("return res.value;", "return res.val;"))),
        ),
        train_renames=(
            ("decode_res", {"ParseOutcome": "DecodeResult", "unwrapOrDefault": "valueOrFallback"}),
            ("check_res", {"ParseOutcome": "CheckStatus", "unwrapOrDefault": "extractOrDefault"}),
        ),
    ),
)


# Completely unseen domains, file paths, and exported symbols for Held-out Eval (32 TS tasks).
TS_EVAL_CLUSTERS: tuple[CodeCluster, ...] = (
    CodeCluster(
        cluster_id="ts_eval_query_param",
        split="eval",
        language="typescript",
        file_path="src/queryParam.ts",
        clean_code="""\
export function getQueryInt(params: Readonly<Record<string, string | undefined>>, key: string, fallback: number): number {
  const raw = params[key];
  if (!raw) {
    return fallback;
  }
  const parsed = Number.parseInt(raw, 10);
  return Number.isNaN(parsed) ? fallback : parsed;
}
""",
        required_declarations=("export function getQueryInt(",),
        test_snippet="""\
if (getQueryInt({ page: "3" }, "page", 1) !== 3) throw new Error("bad page");
if (getQueryInt({}, "page", 1) !== 1) throw new Error("bad fallback");
""",
        mutations=(
            MutationSpec("ts_null_narrowing", (("  if (!raw) {\n    return fallback;\n  }\n", ""),)),
            MutationSpec("ts_type_mismatch", (("fallback: number", "fallback: string"),)),
            MutationSpec("ts_readonly_violation", (("const raw = params[key];", 'params[key] = "1";\n  const raw = params[key];'),)),
            MutationSpec("ts_multi_bug", (("  if (!raw) {\n    return fallback;\n  }\n", ""), ("fallback: number", "fallback: string"))),
        ),
    ),
    CodeCluster(
        cluster_id="ts_eval_pagination",
        split="eval",
        language="typescript",
        file_path="src/pagination.ts",
        clean_code="""\
export interface PageSlice {
  readonly offset: number;
  readonly limit: number;
  readonly total: number;
}

export function hasNextPage(page: PageSlice): boolean {
  return page.offset + page.limit < page.total;
}
""",
        required_declarations=("export interface PageSlice", "export function hasNextPage("),
        test_snippet="""\
if (!hasNextPage({ offset: 0, limit: 10, total: 25 })) throw new Error("expected true");
if (hasNextPage({ offset: 20, limit: 10, total: 25 })) throw new Error("expected false");
""",
        mutations=(
            MutationSpec("ts_property_typo", (("page.offset + page.limit", "page.offset + page.limits"),)),
            MutationSpec("ts_return_type", (("): boolean {", "): number {"),)),
            MutationSpec("ts_readonly_violation", (("return page.offset", "page.offset = 0;\n  return page.offset"),)),
            MutationSpec("ts_multi_bug", (("page.offset + page.limit", "page.offset + page.limits"), ("): boolean {", "): number {"))),
        ),
    ),
    CodeCluster(
        cluster_id="ts_eval_retry_budget",
        split="eval",
        language="typescript",
        file_path="src/retryBudget.ts",
        clean_code="""\
export interface BudgetState {
  readonly remaining: number;
  readonly label: string;
}

export function consumeBudget(state: BudgetState): BudgetState {
  const next = state.remaining > 0 ? state.remaining - 1 : 0;
  return { remaining: next, label: state.label };
}
""",
        required_declarations=("export interface BudgetState", "export function consumeBudget("),
        test_snippet="""\
const s = consumeBudget({ remaining: 2, label: "api" });
if (s.remaining !== 1 || s.label !== "api") throw new Error("bad consume");
""",
        mutations=(
            MutationSpec("ts_readonly_violation", (("const next = state.remaining > 0 ? state.remaining - 1 : 0;\n  return { remaining: next, label: state.label };", "state.remaining -= 1;\n  return state;"),)),
            MutationSpec("ts_property_typo", (("state.label", "state.labels"),)),
            MutationSpec("ts_type_mismatch", (("return { remaining: next, label: state.label };", "return { remaining: String(next), label: state.label };"),)),
            MutationSpec("ts_return_type", (("): BudgetState {", "): number {"),)),
        ),
    ),
    CodeCluster(
        cluster_id="ts_eval_group_key",
        split="eval",
        language="typescript",
        file_path="src/groupKey.ts",
        clean_code="""\
export function extractIds<T extends { readonly id: string }>(rows: readonly T[]): string[] {
  const ids: string[] = [];
  for (const row of rows) {
    ids.push(row.id);
  }
  return ids;
}
""",
        required_declarations=("export function extractIds<",),
        test_snippet="""\
const out = extractIds([{ id: "u1", ok: true }, { id: "u2", ok: false }]);
if (out.join(",") !== "u1,u2") throw new Error("bad ids");
""",
        mutations=(
            MutationSpec("ts_generic_arg_mismatch", (("T extends { readonly id: string }", "T"),)),
            MutationSpec("ts_type_mismatch", (("const ids: string[] = [];", "const ids: number[] = [];"),)),
            MutationSpec("ts_readonly_violation", (("for (const row of rows) {", "rows.pop();\n  for (const row of rows) {"),)),
            MutationSpec("ts_multi_bug", (("T extends { readonly id: string }", "T"), ("const ids: string[] = [];", "const ids: number[] = [];"))),
        ),
    ),
    CodeCluster(
        cluster_id="ts_eval_header_lookup",
        split="eval",
        language="typescript",
        file_path="src/headerLookup.ts",
        clean_code="""\
export function readBearerToken(authHeader: string | undefined): string | null {
  if (authHeader === undefined) {
    return null;
  }
  const prefix = "Bearer ";
  if (!authHeader.startsWith(prefix)) {
    return null;
  }
  return authHeader.slice(prefix.length).trim();
}
""",
        required_declarations=("export function readBearerToken(",),
        test_snippet="""\
if (readBearerToken("Bearer tok123") !== "tok123") throw new Error("bad token");
if (readBearerToken(undefined) !== null) throw new Error("bad undef");
if (readBearerToken("Basic abc") !== null) throw new Error("bad scheme");
""",
        mutations=(
            MutationSpec("ts_null_narrowing", (("  if (authHeader === undefined) {\n    return null;\n  }\n", ""),)),
            MutationSpec("ts_property_typo", (("authHeader.startsWith(prefix)", "authHeader.startWith(prefix)"),)),
            MutationSpec("ts_return_type", (("): string | null {", "): string {"),)),
            MutationSpec("ts_multi_bug", (("  if (authHeader === undefined) {\n    return null;\n  }\n", ""), ("authHeader.startsWith(prefix)", "authHeader.startWith(prefix)"))),
        ),
    ),
    CodeCluster(
        cluster_id="ts_eval_metric_window",
        split="eval",
        language="typescript",
        file_path="src/metricWindow.ts",
        clean_code="""\
export function averageSamples(samples: readonly number[]): number {
  if (samples.length === 0) {
    return 0;
  }
  let sum = 0;
  for (const s of samples) {
    sum += s;
  }
  return sum / samples.length;
}
""",
        required_declarations=("export function averageSamples(",),
        test_snippet="""\
if (averageSamples([2, 4, 6]) !== 4) throw new Error("bad avg");
if (averageSamples([]) !== 0) throw new Error("bad empty");
""",
        mutations=(
            MutationSpec("ts_type_mismatch", (("let sum = 0;", 'let sum = "";'),)),
            MutationSpec("ts_property_typo", (("samples.length === 0", "samples.lenght === 0"),)),
            MutationSpec("ts_readonly_violation", (("for (const s of samples) {", "samples.push(0);\n  for (const s of samples) {"),)),
            MutationSpec("ts_return_type", (("  return sum / samples.length;\n}", "}"),)),
        ),
    ),
    CodeCluster(
        cluster_id="ts_eval_generic_box",
        split="eval",
        language="typescript",
        file_path="src/genericBox.ts",
        clean_code="""\
export interface Envelope<T> {
  readonly payload: T;
  readonly version: number;
}

export function mapEnvelope<A, B>(env: Envelope<A>, fn: (v: A) => B): Envelope<B> {
  return { payload: fn(env.payload), version: env.version };
}
""",
        required_declarations=("export interface Envelope<", "export function mapEnvelope<"),
        test_snippet="""\
const e = mapEnvelope({ payload: 5, version: 2 }, (n) => `v${n}`);
if (e.payload !== "v5" || e.version !== 2) throw new Error("bad env");
""",
        mutations=(
            MutationSpec("ts_generic_arg_mismatch", (("): Envelope<B> {", "): Envelope<A> {"),)),
            MutationSpec("ts_generic_arg_mismatch", (("fn: (v: A) => B", "fn: (v: B) => A"),)),
            MutationSpec("ts_property_typo", (("env.payload", "env.payLoad"),)),
            MutationSpec("ts_readonly_violation", (("return { payload:", "env.version += 1;\n  return { payload:"),)),
        ),
    ),
    CodeCluster(
        cluster_id="ts_eval_nullable_span",
        split="eval",
        language="typescript",
        file_path="src/nullableSpan.ts",
        clean_code="""\
export interface SpanRange {
  readonly start: number;
  readonly end: number | null;
}

export function spanLength(span: SpanRange): number {
  if (span.end === null) {
    return 0;
  }
  return Math.max(0, span.end - span.start);
}
""",
        required_declarations=("export interface SpanRange", "export function spanLength("),
        test_snippet="""\
if (spanLength({ start: 3, end: 10 }) !== 7) throw new Error("bad span");
if (spanLength({ start: 3, end: null }) !== 0) throw new Error("bad null end");
""",
        mutations=(
            MutationSpec("ts_null_narrowing", (("  if (span.end === null) {\n    return 0;\n  }\n", ""),)),
            MutationSpec("ts_generic_arg_mismatch", (("export function spanLength(span: SpanRange): number {", "export function spanLength<T extends { readonly start: string }>(span: T): number {"),)),
            MutationSpec("ts_return_type", (("): number {", "): string {"),)),
            MutationSpec("ts_multi_bug", (("  if (span.end === null) {\n    return 0;\n  }\n", ""), ("): number {", "): string {"))),
        ),
    ),
)
