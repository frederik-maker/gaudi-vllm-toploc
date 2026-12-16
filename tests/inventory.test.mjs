import assert from 'node:assert/strict'
import { test } from 'node:test'
import { checkDeclaration, inventoryV2, parseDevices } from '../integration/gaudi-inventory.mjs'

const pci = async () => ['0x1da3', '0x1020']
const line = '0, Gaudi2, 96000, 0000:01:00.0'

test('eight separate devices yield one grouped remark, no host IDs', async () => {
  const rows = Array.from({length: 8}, (_, i) => i + ', Gaudi2, 96000, 0000:0' + i + ':00.0')
  const devices = await parseDevices(rows.reverse().join('\n'), pci)
  assert.deepEqual(devices.map(d => d.index), [0,1,2,3,4,5,6,7])
  assert.equal(inventoryV2(devices),
    'flop.gpu-inventory.v2:{"gpus":[{"name":"Gaudi2","count":8,"memory_mib":96000,"pci_device_id":"0x1020"}]}')
})

test('mixed hardware, duplicate index or bus, unsafe paths and partial rows are rejected', async () => {
  for (const extra of [line, '1, Gaudi2, 96000, 0000:01:00.0', '0, Gaudi2, 96000, 0000:02:00.0',
    '1, Gaudi2, 8000, 0000:02:00.0', '1, Gaudi2, 96000, ../temp', '1, Gaudi2']) {
    await assert.rejects(parseDevices(line + '\n' + extra, pci))
  }
  await assert.rejects(parseDevices('', pci))
  await assert.rejects(parseDevices(Array(9).fill(line).join('\n'), pci))
  for (const ids of [['0x10de','0x1020'],['0x1da3','0x1000']]) {
    await assert.rejects(parseDevices(line, async () => ids))
  }
})

test('inventory comparison requires an explicit fingerprint and matching finalized hash', async () => {
  const devices = await parseDevices(line, pci)
  const finalized = '0x' + 'a1'.repeat(32)
  const registry = {createType(type, [remark, fingerprint]) {
    assert.equal(type, '(Bytes,Option<H256>)')
    assert.equal(remark, '0x' + Buffer.from(inventoryV2(devices)).toString('hex'))
    assert.equal(fingerprint, null)
    return {toU8a: () => new Uint8Array([1])}
  }}
  const args = {devices, registry, finalized, fingerprint: null, blake2AsHex: () => finalized}
  assert.doesNotThrow(() => checkDeclaration(args))
  assert.throws(() => checkDeclaration({...args, fingerprint: undefined}))
  assert.throws(() => checkDeclaration({...args, finalized: '0x' + '01'.repeat(32)}))
})

// Optional independent SCALE implementation. Install these in a scratch folder
// alongside a copy of this test and integration/ for an offline release check.
test('SCALE + BLAKE2b vectors with Polkadot JS', {
  skip: process.env.POLKADOT_TEST !== '1'
}, async () => {
  const { TypeRegistry } = await import('@polkadot/types')
  const { blake2AsHex } = await import('@polkadot/util-crypto')
  const registry = new TypeRegistry()
  const devices = await parseDevices(line, pci)
  for (const [fingerprint, finalized] of [
    [null, '0x090a0a19b4f23d1785701c8e1819b4591f19d24b968f1d4af9b17620133dfcc4'],
    ['0x' + '12'.repeat(32), '0x9802bc52ef5538d9b9d019ea81b588c29ec8cdddd50fc63697505d777958503a']
  ]) {
    checkDeclaration({devices, registry, blake2AsHex, finalized, fingerprint})
  }
})
