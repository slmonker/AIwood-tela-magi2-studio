import assert from 'node:assert/strict'
import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { dirname, extname, isAbsolute, join } from 'node:path'
import { Readable } from 'node:stream'
import test from 'node:test'
import { receiveDrop } from '../ui/drop.mjs'

const image = Buffer.from([0x89, 0, 10, 13, 10, 0xff])
const video = Buffer.from([10, 0x80, 10, 10, 0, 42, 13])
const pic = { kind: 'image', drop: { size: image.length, ext: 'png' } }
const clip = { kind: 'video', drop: { size: video.length, ext: 'mp4' } }
const refs = (...items) => ({ action: 'check', mode: 'r2v', refs: items })
const frame = { action: 'check', mode: 'i2v', frame: '', frameDrop: pic.drop }
const encode = (body, ...parts) => Buffer.concat([Buffer.from(JSON.stringify(body) + '\n'), ...parts])

function request(bytes, chunks = [bytes], length = bytes.length) {
  // Preserve each supplied chunk boundary even when the consumer awaits a file write.
  const req = Readable.from(chunks, { objectMode: true, highWaterMark: 1 })
  req.headers = { 'content-length': String(length) }
  return req
}

async function fixture(t) {
  const root = await mkdtemp(join(tmpdir(), 'magi2-drop-'))
  t.after(() => rm(root, { recursive: true, force: true }))
  const cache = join(root, 'cache')
  const original = join(root, '参考 素材.mp4')
  const marker = join(cache, 'preserve.bin')
  await mkdir(cache)
  await writeFile(original, video)
  await writeFile(marker, image)
  async function checkClean() {
    assert.deepEqual(await readdir(cache), ['preserve.bin'])
    assert.deepEqual(await readFile(marker), image)
    assert.deepEqual(await readFile(original), video)
  }
  async function checkFile(path, ext, expected) {
    assert.ok(isAbsolute(path))
    assert.equal(dirname(dirname(path)), cache)
    assert.equal(extname(path), '.' + ext)
    assert.deepEqual(await readFile(path), expected)
  }
  return { root, original, checkClean, checkFile }
}

test('R2V preserves the original path and decodes fragmented UTF-8 and binary data', async t => {
  const { root, original, checkClean, checkFile } = await fixture(t)
  const local = { kind: 'video', path: original }
  const body = { ...refs(pic, local, pic), prompt: '@图片1 和 @视频1' }
  const second = Buffer.from(image).reverse()
  const bytes = encode(body, image, second)
  const chunks = Array.from(bytes, (_, i) => bytes.subarray(i, i + 1))
  const result = await receiveDrop(request(bytes, chunks), root)
  const [a, , b] = result.body.refs
  assert.deepEqual(result.body, { ...body, refs: [
    { kind: 'image', path: a.path }, local, { kind: 'image', path: b.path },
  ] })
  assert.notEqual(a.path, b.path)
  await checkFile(a.path, 'png', image)
  await checkFile(b.path, 'png', second)
  await result.cleanup()
  await result.cleanup()
  await checkClean()
})

test('R2V accepts four images and one video in a single chunk', async t => {
  const { root, checkClean, checkFile } = await fixture(t)
  const body = { ...refs(pic, clip, pic, pic, pic), action: 'render' }
  const result = await receiveDrop(request(encode(body, image, video, image, image, image)), root)
  assert.equal(result.body.action, 'render')
  assert.equal(new Set(result.body.refs.map(r => r.path)).size, 5)
  for (const [i, ref] of result.body.refs.entries()) {
    assert.deepEqual(ref, { kind: body.refs[i].kind, path: ref.path })
    await checkFile(ref.path, i === 1 ? 'mp4' : 'png', i === 1 ? video : image)
  }
  await result.cleanup()
  await checkClean()
})

test('I2V isolates concurrent frame uploads and repeated cleanup', async t => {
  const { root, checkClean, checkFile } = await fixture(t)
  const bytes = encode(frame, image)
  const [a, b] = await Promise.all([receiveDrop(request(bytes), root), receiveDrop(request(bytes), root)])
  assert.deepEqual(a.body, { action: 'check', mode: 'i2v', frame: '' })
  assert.notEqual(dirname(a.framePath), dirname(b.framePath))
  await checkFile(a.framePath, 'png', image)
  await a.cleanup()
  await a.cleanup()
  await checkFile(b.framePath, 'png', image)
  await b.cleanup()
  await checkClean()
})

test('Legacy R2V applies reference limits to the combined list of local and uploaded files', async t => {
  const { root, original, checkClean } = await fixture(t)
  const tooManyImages = encode(refs(pic, pic, pic, pic, pic), image, image, image, image, image)
  const twoVideos = encode(refs({ kind: 'video', path: original }, clip), video)
  for (const bytes of [tooManyImages, twoVideos]) {
    await assert.rejects(receiveDrop(request(bytes), root))
    await checkClean()
  }
})

test('invalid upload metadata cannot create temporary files or overwrite a local path', async t => {
  const { root, original, checkClean } = await fixture(t)
  const ambiguous = refs({ ...clip, path: original })
  await assert.rejects(receiveDrop(request(encode(ambiguous, video)), root))
  await checkClean()
  for (const ext of ['mp4', 'exe', '../escape.png', '..\\escape.png', 'png:stream', 'png\0.exe']) {
    const body = refs({ kind: 'image', drop: { ...pic.drop, ext } })
    await assert.rejects(receiveDrop(request(encode(body, image)), root), ext)
    await checkClean()
  }
  for (const size of [0, -1, 0.5, null, '6', Number.MAX_SAFE_INTEGER + 1]) {
    const body = { ...frame, frameDrop: { ...pic.drop, size } }
    await assert.rejects(receiveDrop(request(encode(body, image)), root), String(size))
    await checkClean()
  }
  for (const [item, mib] of [[pic, 25], [clip, 512]]) {
    const size = mib * 1024 * 1024 + 1
    const header = encode(refs({ kind: item.kind, drop: { ...item.drop, size } }))
    await assert.rejects(receiveDrop(request(header, [header], header.length + size), root), new RegExp(mib + ' MiB'))
    await checkClean()
  }
})

test('preflight can reject a valid upload before any file is created', async t => {
  const { root, checkClean } = await fixture(t)
  const bytes = encode(refs(pic), image)
  const denied = new Error('synthetic preflight rejection')
  await assert.rejects(receiveDrop(request(bytes), root, async body => {
    assert.deepEqual(body, refs(pic))
    await checkClean()
    throw denied
  }), err => err === denied)
  await checkClean()
})

test('malformed headers and truncated or trailing bytes leave no partial files', async t => {
  const { root, checkClean } = await fixture(t)
  const header = encode(refs(pic, clip))
  const full = Buffer.concat([header, image, video])
  const short = full.subarray(0, -1)
  const extra = Buffer.concat([full, Buffer.from([10])])
  for (const req of [
    request(Buffer.from('{invalid}\n')),
    request(header.subarray(0, -1)),
    request(short),
    request(short, [header, image, video.subarray(0, -1)], full.length),
    request(extra),
    request(extra, [full, extra.subarray(-1)], full.length),
    request(full, [full], '12x'),
  ]) {
    await assert.rejects(receiveDrop(req, root))
    await checkClean()
  }
})

test('first and last frames arrive in separate files, in order, without stale ownership',async t=>{
  const {root,checkFile,checkClean}=await fixture(t)
  const last=Buffer.from(image).reverse()
  const body={...frame,engine:'upstream',lastFrameDrop:pic.drop}
  const bytes=encode(body,image,last)
  const drop=await receiveDrop(request(bytes, [bytes.subarray(0,-2),bytes.subarray(-2)]),root)
  await checkFile(drop.framePath,'png',image)
  await checkFile(drop.lastFramePath,'png',last)
  assert.notEqual(drop.framePath,drop.lastFramePath)
  await drop.cleanup()
  for(const bad of [{...body,lastFrame:'x.jpg'},{...body,frameDrop:undefined},{...body,mode:'r2v'}])
    await assert.rejects(receiveDrop(request(encode(bad,image,last)),root))
  await checkClean()
})
test('50 visual references round-trip with a video and an audio file',async t=>{
  const {root,checkFile,checkClean}=await fixture(t)
  const body={...refs(...Array(50).fill(pic),clip),engine:'upstream',audio:true,audioRefDrop:{ext:'wav',size:video.length}}
  const inputs=Array.from({length:50},(_,i)=>Buffer.alloc(image.length,i))
  const drop=await receiveDrop(request(encode(body,...inputs,video,video)),root)
  assert.equal(drop.body.refs.length,51)
  for(const [i,input] of inputs.entries())await checkFile(drop.body.refs[i].path,'png',input)
  await checkFile(drop.body.refs[50].path,'mp4',video)
  await checkFile(drop.body.audioRef,'wav',video)
  await drop.cleanup()
  const bad={...body,refs:Array(51).fill(pic)}
  await assert.rejects(receiveDrop(request(encode(bad,...inputs,image,video)),root),/50 张/)
  await checkClean()
})
