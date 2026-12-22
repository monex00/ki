// Lives public/living.js's rule on states and coin tosses written by test_ki.py.
//   node tests/twin.mjs folder
import {readFileSync, writeFileSync} from "fs";
import {pathToFileURL} from "url";
const dir = process.argv[2], {Rule, Body, fields} = await import(pathToFileURL(process.argv[3]));
const read = n => { const b = readFileSync(`${dir}/${n}`); return b.buffer.slice(b.byteOffset, b.byteOffset + b.length); };
const meta = JSON.parse(readFileSync(`${dir}/meta.json`)), n = meta.gh * meta.gw;
const b = new Body(meta, new Rule(meta, new Float32Array(read("rule"))), new Float32Array(read("state"))), tosses = new Uint8Array(read("tosses"));
for (let t = 0; t * n < tosses.length; t++) b.step(tosses.subarray(t * n, (t + 1) * n));
writeFileSync(`${dir}/out`, new Uint8Array(b.s.buffer));
writeFileSync(`${dir}/fields`, new Uint8Array(fields(b, new Float32Array(n * 2), new Uint8Array(n), 1, 45).buffer));
