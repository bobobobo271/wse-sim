// Lossless, single-file publication of a four-PE timeline. Node.js 20+.
// node designs/wse_parallel/tools/pack_timeline.mjs INPUT_HTML OUTPUT_HTML
import fs from 'node:fs';
import {gzipSync, gunzipSync} from 'node:zlib';
import assert from 'node:assert/strict';

// The viewer embeds this exact decoder. Arithmetic stays in safe integers,
// including the long synthetic PE event IDs (well beyond 32 bits).
function decodeColumns(raw, count) {
  let pos = 0;
  function next() {
    let n = 0, scale = 1, b;
    do {
      if (pos >= raw.length) throw new Error('数据不完整');
      b = raw[pos++];
      n += (b & 127) * scale;
      scale *= 128;
    } while (b >= 128);
    return n % 2 ? -(n + 1) / 2 : n / 2;
  }
  const rows = new Array(count);
  for (let col = 0; col < 9; col++) {
    let prior = 0;
    for (let i = 0; i < count; i++) {
      if (!col) rows[i] = new Array(9);
      const row = rows[i];
      const v = next();
      switch (col) {
        case 2: case 3: row[col] = row[1] + v; break;
        case 5: {
          const id = prior += v;
          row[col] = id < 0 ? -id + 2 ** 48 : id;
          break;
        }
        case 8: {
          const deps = new Array(v);
          for (let j = 0; j < v; j++) deps[j] = row[5] + next();
          row[col] = deps;
          break;
        }
        default: row[col] = prior += v;
      }
    }
  }
  if (pos !== raw.length) throw new Error('事件数不匹配');
  return rows;
}

function compress(raw, count) {
  const cols = Array.from({length:9}, () => []);
  const prev = new Array(9).fill(0);
  function put(k, n) {
    let v = n < 0 ? -2*n-1 : 2*n;
    assert(Number.isSafeInteger(v));
    while (v >= 128) {
      cols[k].push(128 + (v & 127));
      v = Math.floor(v / 128);
    }
    cols[k].push(v);
  }
  let off = 0, num = 0;
  while (off < raw.length) {
    const end = raw.indexOf(10,off);
    assert(end > off);
    const row = JSON.parse(raw.toString('utf8',off,end));
    assert.equal(row.length,9);
    const [path,start,finish,ready,op,id,bytes,work,deps] = row;
    // Fold the PE ID range near the base event counter for better locality.
    assert(id >= 0 && id !== 2 ** 48);
    for (const k of [0,1,4,5,6,7]) {
      const value = k === 5 && id > 2 ** 48 ? 2 ** 48 - id : row[k];
      put(k,value-prev[k]);
      prev[k]=value;
    }
    put(2,finish-start);
    put(3,ready-start);
    put(8,deps.length);
    for (const dep of deps) put(8,dep-id);
    off=end+1;
    num++;
  }
  assert.equal(num,count);
  return gzipSync(Buffer.concat(cols.map(c=>Buffer.from(c))),{level:7});
}

function verify(raw, packed, count) {
  const rows=decodeColumns(gunzipSync(packed),count);
  let off=0;
  for (const row of rows) {
    const end=raw.indexOf(10,off);
    assert.equal(JSON.stringify(row),raw.toString('utf8',off,end));
    off=end+1;
  }
  assert.equal(off,raw.length);
}

const [source,dest]=process.argv.slice(2);
const html=fs.readFileSync(source,'utf8');
const expected=JSON.parse(html.match(/<script id="meta"[^>]*>(.*?)<\/script>/s)[1]).layer_events;
let seen=0;
const result=html.replace(/(<script id="blob-(\d+)"[^>]*>)([^<]+)<\/script>/g,
  (_,tag,layer,base64)=>{
    assert.equal(Number(layer),seen++);
    const raw=gunzipSync(Buffer.from(base64,'base64'));
    const packed=compress(raw,expected[layer]);
    verify(raw,packed,expected[layer]);
    console.log('verified',layer,expected[layer],packed.length);
    return tag+packed.toString('base64')+'</script>';
  });
assert.equal(seen,5);
const start=result.indexOf('    const reader = deflated.pipeThrough');
const end=result.indexOf('    if (events.length',start);
assert(start>0 && end>start);
const viewer=result.slice(0,start)+decodeColumns.toString()+'\n'+
  '    const raw = new Uint8Array(await new Response(deflated).arrayBuffer());\n'+
  '    if (ticket !== requested) return;\n'+
  '    const events = decodeColumns(raw, meta.layer_events[layer]);\n'+result.slice(end);
console.log('HTML bytes',Buffer.byteLength(viewer));
fs.writeFileSync(dest,viewer);
